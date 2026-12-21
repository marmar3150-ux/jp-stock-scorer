"""日本株 テクニカル定量スコアリング＆自動答え合わせ 日次実行CLI."""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from src.evaluation.forward_checker import evaluate_signal_against_future
from src.features.pipeline import build_stock_features
from src.features.sector_flow import (
    compute_market_regime_series,
    compute_sector_theme_flows,
)
from src.fetcher.event_scanner import scan_event_catalysts
from src.fetcher.supply_demand import JPXSupplyDemandFetcher
from src.fetcher.yahoo_client import YahooFinanceClient
from src.reporting.dashboard_builder import build_dashboard_payload, render_dashboard_html
from src.reporting.notifier import build_push_summary_text, send_webhook_if_configured
from src.runtime import (
    DATA_DIR,
    OUTPUTS_DIR,
    load_all_configs,
    resolve_best_theme_for_stock,
)
from src.scoring.portfolio_advisor import (
    evaluate_portfolio_for_notification,
    load_portfolio_config,
)
from src.scoring.rakuten_order import build_rakuten_order_recipe
from src.scoring.scorer import score_stock_bar
from src.storage.repository import StockRepository


def _detect_run_mode(requested_mode: str) -> str:
    if requested_mode in ("eod", "intraday"):
        return requested_mode.upper()
    now_jst = datetime.now(ZoneInfo("Asia/Tokyo"))
    # 土日または平日 15:45 JST 以降は確定日足(EOD)として記録
    if now_jst.weekday() >= 5:
        return "EOD"
    if (now_jst.hour, now_jst.minute) >= (15, 45) or now_jst.hour < 9:
        return "EOD"
    return "INTRADAY"


def run_daily(refresh_data: bool = False, mode: str = "auto", notify: bool = True) -> dict[str, Any]:
    run_mode = _detect_run_mode(mode)
    params, params_text, stocks_list, themes_map = load_all_configs()
    db_path = DATA_DIR / "stock_system.db"
    repo = StockRepository(db_path)
    config_hash = repo.register_config_snapshot(params_text)
    repo.sync_universe(stocks_list, themes_map)

    client = YahooFinanceClient(DATA_DIR / "raw_cache", range_str="2y", timeout=10)
    all_codes = [s["code"] for s in stocks_list]
    print(f"[1/5] 株価データ取得中 ({len(all_codes)}銘柄, mode={run_mode}, cache={not refresh_data})...")
    price_map, errors = client.fetch_many(all_codes, max_workers=5, use_cache=not refresh_data)
    if errors:
        print(f"  警告: {len(errors)}件取得失敗 -> {errors}")

    for code, df in price_map.items():
        repo.upsert_daily_prices(code, df)

    print("[2/5] 特徴量・セクター資金流入・地合い計算中...")
    bench_raw = price_map.get("1306.T") if "1306.T" in price_map else price_map.get("^N225")
    bench_feat = build_stock_features(bench_raw, params=params) if bench_raw is not None else None

    feature_dfs: dict[str, pd.DataFrame] = {}
    for code, df in price_map.items():
        feature_dfs[code] = build_stock_features(df, params=params, benchmark_df=bench_feat)

    sector_etfs = [s for s in stocks_list if s["asset_type"] == "SECTOR_ETF"]
    flow_rows, flow_lookup = compute_sector_theme_flows(
        feature_dfs=feature_dfs,
        themes_map=themes_map,
        sector_etfs=sector_etfs,
        params=params,
    )
    repo.upsert_sector_flows(flow_rows)
    regime_series = compute_market_regime_series(feature_dfs=feature_dfs, params=params)

    latest_jp_date = (
        str(bench_raw.iloc[-1]["date"])
        if bench_raw is not None and not bench_raw.empty
        else datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d")
    )
    latest_regime = regime_series.get(
        latest_jp_date,
        {"regime_bonus": 0.0, "regime_label": "中立", "reasons": []},
    )

    # 3. 過去未決着シグナル (PENDING) の自動答え合わせ
    print("[3/5] 過去未決着シグナル (PENDING) の自動答え合わせ中...")
    pending_list = repo.get_pending_signals()
    resolved_now = 0
    updated_pending = 0
    for sig in pending_list:
        code = sig["code"]
        fdf = feature_dfs.get(code)
        if fdf is None or fdf.empty:
            continue
        matches = fdf.index[fdf["date"].astype(str) == str(sig["signal_date"])].tolist()
        if not matches:
            continue
        sig_idx = int(matches[0])
        ev = evaluate_signal_against_future(
            df=fdf,
            signal_idx=sig_idx,
            signal_close=float(sig["signal_close"]),
            tp_price=float(sig["tp_price"]),
            sl_price=float(sig["sl_price"]),
            horizon=sig["horizon"],
            params=params,
        )
        repo.update_evaluation(int(sig["signal_id"]), ev)
        updated_pending += 1
        if ev["status"] != "PENDING":
            resolved_now += 1
    print(f"  答え合わせ更新: {updated_pending}件中 {resolved_now}件が新規決着")

    # 4. 最新日の全対象銘柄 (JP_EQUITY + 全お気に入り45銘柄) をスコアリング
    print("[4/5] 本日分スコアリング・楽天アルゴ注文レシピ生成中...")
    themes_by_code = repo.get_stock_themes_map()
    flow_dates_set = {k[0] for k in flow_lookup.keys()}
    targets = [
        s
        for s in stocks_list
        if s["code"] in feature_dfs and (s["asset_type"] == "JP_EQUITY" or s.get("is_watchlist", False))
    ]

    records_to_save: list[tuple[dict[str, Any], dict[str, Any]]] = []
    csv_rows: list[dict[str, Any]] = []
    short_sa: list[dict[str, Any]] = []
    mid_sa: list[dict[str, Any]] = []
    latest_signals_map: dict[str, dict[str, Any]] = {}

    for st in targets:
        code = st["code"]
        fdf = feature_dfs[code]
        min_req = 1 if st.get("is_watchlist", False) else 30
        if len(fdf) < min_req:
            continue
        t = len(fdf) - 1
        row = fdf.iloc[t]
        prev_row = fdf.iloc[t - 1] if t >= 1 else None
        dt = str(row["date"])
        flow_date = dt if dt in flow_dates_set else latest_jp_date

        sec_score, sec_label = resolve_best_theme_for_stock(
            code=code,
            sector_name=st["sector_name"],
            themes_map_by_code=themes_by_code,
            flow_lookup=flow_lookup,
            date_str=flow_date,
            sector_etfs=sector_etfs,
        )
        reg_info = regime_series.get(dt) or latest_regime

        for horizon in ("SHORT", "MID"):
            sc = score_stock_bar(
                row=row,
                prev_row=prev_row,
                horizon=horizon,
                params=params,
                sector_flow_score=sec_score,
                sector_theme_label=sec_label,
                regime_info=reg_info,
                asset_type=st["asset_type"],
                currency=st["currency"],
            )
            if len(fdf) < 30:
                sc["indicator_details"]["penalties"].append(
                    f"データ本数不足({len(fdf)}本)のため参考判定"
                )
            recipe = build_rakuten_order_recipe(
                row=row,
                score_res=sc,
                params=params,
                asset_type=st["asset_type"],
                currency=st["currency"],
            )
            ev = evaluate_signal_against_future(
                df=fdf,
                signal_idx=t,
                signal_close=sc["signal_close"],
                tp_price=sc["tp_price"],
                sl_price=sc["sl_price"],
                horizon=horizon,
                params=params,
            )
            sig_dict = {
                "signal_date": dt,
                "code": code,
                "horizon": horizon,
                "config_hash": config_hash,
                "base_score": sc["base_score"],
                "base_rank": sc["base_rank"],
                "option_bonus": sc["option_bonus"],
                "sector_bonus": sc["sector_bonus"],
                "regime_bonus": sc["regime_bonus"],
                "adjusted_score": sc["adjusted_score"],
                "adjusted_rank": sc["adjusted_rank"],
                "style_tag": sc["style_tag"],
                "signal_close": sc["signal_close"],
                "tp_price": sc["tp_price"],
                "tp_reason": sc["tp_reason"],
                "sl_price": sc["sl_price"],
                "sl_reason": sc["sl_reason"],
                "risk_reward_ratio": sc["risk_reward_ratio"],
                "rakuten_order_type": recipe["order_type"],
                "rakuten_order": recipe,
                "indicator_details": sc["indicator_details"],
                "is_backtest": 0,
            }
            records_to_save.append((sig_dict, ev))

            flat = {
                "signal_date": dt,
                "code": code,
                "stock_name": st["name"],
                "is_watchlist": bool(st.get("is_watchlist", False)),
                "market": st["market"],
                "sector_name": st["sector_name"],
                "themes": ",".join(themes_by_code.get(code, [])),
                "horizon": horizon,
                "base_score": sc["base_score"],
                "base_rank": sc["base_rank"],
                "option_bonus": sc["option_bonus"],
                "adjusted_score": sc["adjusted_score"],
                "adjusted_rank": sc["adjusted_rank"],
                "style_tag": sc["style_tag"],
                "style_label": sc["style_label"],
                "signal_close": sc["signal_close"],
                "tp_price": sc["tp_price"],
                "sl_price": sc["sl_price"],
                "risk_reward_ratio": sc["risk_reward_ratio"],
                "rakuten_order_type": recipe["order_type"],
                "entry_action": recipe["entry_action"],
                "gap_skip_limit": recipe["gap_skip_limit"],
                "rank_summary": sc["indicator_details"].get("rank_summary", ""),
            }
            csv_rows.append(flat)
            if sc["adjusted_rank"] in ("S", "A"):
                if horizon == "SHORT":
                    short_sa.append(flat)
                else:
                    mid_sa.append(flat)

            sig_entry = latest_signals_map.setdefault(
                code,
                {
                    "code": code,
                    "name": st["name"],
                    "currency": st["currency"],
                    "is_watchlist": bool(st.get("is_watchlist", False)),
                    "themes": themes_by_code.get(code, []),
                    "close": float(row["close"]),
                    "short": None,
                    "mid": None,
                },
            )
            sig_entry["short" if horizon == "SHORT" else "mid"] = {
                **sc,
                "rakuten_order_type": recipe["order_type"],
            }

    saved_cnt = repo.upsert_signals_with_evaluations(records_to_save)
    print(f"  DB保存完了: {saved_cnt}件 ({len(targets)}銘柄 × 短期/中期)")

    try:
        jpx_fetcher = JPXSupplyDemandFetcher(DATA_DIR / "raw_cache" / "jpx")
        jp_target_codes = {s["code"] for s in targets if s.get("currency") == "JPY"}
        jpx_stats = jpx_fetcher.sync_to_repository(
            repo=repo,
            target_codes=jp_target_codes,
            as_of_date=latest_jp_date,
            force_refresh=refresh_data,
        )
        print(
            f"  Phase 2a (JPX需給・決算): 信用残={jpx_stats['margin_count']}件 "
            f"(日々公表={jpx_stats['mtdaily_count']}件) / "
            f"機関空売={jpx_stats['short_stocks']}銘柄 / "
            f"決算予定={jpx_stats['earnings_count']}件 (スコア非反映・参考記録)"
        )
    except Exception as exc:
        print(f"  [WARN] Phase 2a (JPX需給・決算) 同期スキップ: {exc}")

    stocks_meta = {s["code"]: s for s in stocks_list}
    try:
        event_flash = scan_event_catalysts(
            feature_dfs=feature_dfs,
            stocks_meta=stocks_meta,
            outputs_dir=OUTPUTS_DIR,
        )
    except Exception as exc:
        print(f"  [WARN] イベントカタリストスキャン失敗: {exc}")
        event_flash = []

    # 5. CSV・HTMLダッシュボード・プッシュ通知出力
    print("[5/5] CSV・HTMLダッシュボード・プッシュ通知テキスト出力中...")
    (OUTPUTS_DIR / "history").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(csv_rows).sort_values(["horizon", "base_score"], ascending=[True, False]).to_csv(
        OUTPUTS_DIR / "signals_latest.csv", index=False, encoding="utf-8-sig"
    )

    latest_flows = repo.get_latest_sector_flows(target_date=latest_jp_date)
    pd.DataFrame(latest_flows).to_csv(
        OUTPUTS_DIR / "sector_flows_latest.csv", index=False, encoding="utf-8-sig"
    )

    themes_only = [f for f in latest_flows if f["group_type"] == "THEME"]
    emerging_only = [f for f in themes_only if f["is_emerging"]]
    short_sa.sort(key=lambda x: x["adjusted_score"], reverse=True)
    mid_sa.sort(key=lambda x: x["adjusted_score"], reverse=True)

    usd_jpy_rate = 155.0
    fx_df = feature_dfs.get("JPY=X")
    if fx_df is not None and not fx_df.empty:
        fx_val = fx_df.iloc[-1].get("close")
        if pd.notna(fx_val) and float(fx_val) > 50.0:
            usd_jpy_rate = float(fx_val)

    portfolio_report: dict[str, Any] | None = None
    pf_cfg = load_portfolio_config(
        env_var="PORTFOLIO_JSON",
        local_path=DATA_DIR / "portfolio_local.json",
    )
    if pf_cfg is not None:
        try:
            portfolio_report = evaluate_portfolio_for_notification(
                pf_cfg=pf_cfg,
                latest_signals_map=latest_signals_map,
                feature_dfs=feature_dfs,
                regime_info=latest_regime,
                as_of_date=latest_jp_date,
                usd_jpy_rate=usd_jpy_rate,
            )
            print("  仮想ポートフォリオ判定完了（非公開通知文へ反映）")
        except Exception:
            print("  [WARN] 仮想ポートフォリオ判定中にエラーが発生したためスキップします")
            portfolio_report = None

    dash_url = (
        os.environ.get("DASHBOARD_URL", "").strip()
        or "https://marmar3150-ux.github.io/jp-stock-scorer/"
    )
    public_push_text = build_push_summary_text(
        as_of_date=latest_jp_date,
        regime_info=latest_regime,
        emerging_themes=emerging_only,
        top_themes=themes_only,
        top_signals_short=short_sa,
        top_signals_mid=mid_sa,
        dashboard_url=dash_url,
        event_flash=event_flash,
    )
    if portfolio_report is not None:
        push_text = build_push_summary_text(
            as_of_date=latest_jp_date,
            regime_info=latest_regime,
            emerging_themes=emerging_only,
            top_themes=themes_only,
            top_signals_short=short_sa,
            top_signals_mid=mid_sa,
            dashboard_url=dash_url,
            event_flash=event_flash,
            portfolio_report=portfolio_report,
        )
    else:
        push_text = public_push_text

    # CI上では非公開ポートフォリオ情報をディスク上のプレビューファイルにも残さない
    preview_text = (
        public_push_text
        if (os.environ.get("GITHUB_ACTIONS") == "true" and portfolio_report is not None)
        else push_text
    )
    (OUTPUTS_DIR / "push_notification_preview.txt").write_text(preview_text, encoding="utf-8")
    if notify:
        send_webhook_if_configured(push_text)

    payload = build_dashboard_payload(repo=repo, config_hash=config_hash, run_mode=run_mode, chart_bars=45)
    html_standalone = render_dashboard_html(payload, standalone=True)
    (OUTPUTS_DIR / "latest_dashboard.html").write_text(html_standalone, encoding="utf-8")
    (OUTPUTS_DIR / "history" / f"dashboard_{latest_jp_date}.html").write_text(
        html_standalone, encoding="utf-8"
    )

    print(f"完了! 最新レポート: {OUTPUTS_DIR / 'latest_dashboard.html'}")
    return {
        "as_of_date": latest_jp_date,
        "scored_targets": len(targets),
        "short_sa_count": len(short_sa),
        "mid_sa_count": len(mid_sa),
        "event_flash_count": len(event_flash),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="日本株 日次スコアリング＆精度検証実行")
    parser.add_argument("--refresh", action="store_true", help="Yahooから最新データを再取得")
    parser.add_argument("--mode", choices=["auto", "eod", "intraday"], default="auto")
    parser.add_argument("--no-notify", action="store_true", help="Webhook通知を送信しない")
    args = parser.parse_args()
    run_daily(refresh_data=args.refresh, mode=args.mode, notify=not args.no_notify)
