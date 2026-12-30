"""2年分過去データによるゼロ・ルックアヘッド バックテスト ＆ SQLite初期化CLI."""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from src.evaluation.forward_checker import evaluate_signal_against_future
from src.evaluation.metrics import build_verification_tables
from src.features.pipeline import build_stock_features
from src.features.sector_flow import (
    compute_market_regime_series,
    compute_sector_theme_flows,
)
from src.fetcher.yahoo_client import YahooFinanceClient
from src.runtime import (
    DATA_DIR,
    OUTPUTS_DIR,
    load_all_configs,
    resolve_best_theme_for_stock,
)
from src.scoring.rakuten_order import build_rakuten_order_recipe
from src.scoring.scorer import score_stock_bar
from src.storage.repository import StockRepository


def run_backtest(refresh_data: bool = False) -> dict[str, Any]:
    params, params_text, stocks_list, themes_map = load_all_configs()
    db_path = DATA_DIR / "stock_system.db"
    repo = StockRepository(db_path)
    config_hash = repo.register_config_snapshot(params_text)
    repo.sync_universe(stocks_list, themes_map)

    client = YahooFinanceClient(DATA_DIR / "raw_cache", range_str="2y", timeout=10)
    all_codes = [s["code"] for s in stocks_list]
    print(f"[1/4] 株価データ取得中 ({len(all_codes)}銘柄, cache={not refresh_data})...")
    price_map, errors = client.fetch_many(all_codes, max_workers=5, use_cache=not refresh_data)
    if errors:
        print(f"  警告: {len(errors)}件取得失敗 -> {errors}")

    for code, df in price_map.items():
        repo.upsert_daily_prices(code, df)

    print("[2/4] 因果的テクニカル特徴量・セクター資金流入・地合いレジーム計算中...")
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

    print("[3/4] ウォークフォワード・バックテスト実行中 (対象: JP_EQUITY)...")
    repo.clear_backtest_signals(config_hash)
    themes_by_code = repo.get_stock_themes_map()
    min_bars = int(params.get("liquidity", {}).get("min_history_bars", 90))
    ev_cfg = params.get("evaluation", {})
    cooldown_s = int(ev_cfg.get("short", {}).get("cooldown_bars", 5))
    cooldown_m = int(ev_cfg.get("mid", {}).get("cooldown_bars", 10))
    min_score_log = float(ev_cfg.get("backtest_min_score_to_log", 0.0))

    jp_equities = [s for s in stocks_list if s["asset_type"] == "JP_EQUITY" and s["code"] in feature_dfs]
    records_to_save: list[tuple[dict[str, Any], dict[str, Any]]] = []

    for st in jp_equities:
        code = st["code"]
        fdf = feature_dfs[code]
        n = len(fdf)
        if n <= min_bars + 5:
            continue

        # 最新日は run_daily.py 側で実運用シグナルとして残すため、バックテストは n-2 までを走査
        rows = list(fdf.itertuples(index=False))
        arrays = (
            fdf["date"].to_numpy(),
            fdf["open"].to_numpy(dtype=float),
            fdf["high"].to_numpy(dtype=float),
            fdf["low"].to_numpy(dtype=float),
            fdf["close"].to_numpy(dtype=float),
        )
        last_sig_idx: dict[tuple[str, str], int] = {}
        for t in range(min_bars, n - 1):
            row = rows[t]
            prev_row = rows[t - 1]
            dt = str(row.date)

            # 最低流動性チェック（1日単位ではなく5日平均で極端な低流動性日を除外するかスコア内で記録）
            sec_score, sec_label = resolve_best_theme_for_stock(
                code=code,
                sector_name=st["sector_name"],
                themes_map_by_code=themes_by_code,
                flow_lookup=flow_lookup,
                date_str=dt,
                sector_etfs=sector_etfs,
            )
            reg_info = regime_series.get(dt)

            for horizon, cd in (("SHORT", cooldown_s), ("MID", cooldown_m)):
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
                if sc["base_score"] < min_score_log:
                    continue

                # 実践ランク(adjusted_rank)基準で連続重複シグナルを抑制
                rk_key = (horizon, sc["adjusted_rank"])
                if t - last_sig_idx.get(rk_key, -999) < cd:
                    continue
                last_sig_idx[rk_key] = t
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
                    arrays=arrays,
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
                    "is_backtest": 1,
                }
                records_to_save.append((sig_dict, ev))

    saved_cnt = repo.upsert_signals_with_evaluations(records_to_save)
    print(f"[4/4] SQLite保存完了: {saved_cnt} 件の検証ログを蓄積しました。")

    all_evals = repo.get_all_evaluated_signals(config_hash=config_hash)
    summary_short = build_verification_tables(all_evals, horizon="SHORT")
    summary_mid = build_verification_tables(all_evals, horizon="MID")

    for h_name, summ in (("SHORT", summary_short), ("MID", summary_mid)):
        print(f"\n=== バックテスト結果サマリー ({h_name}) ===")
        for rk in ("S", "A", "B", "C"):
            st = summ["by_rank"][rk]
            print(
                f"  Rank {rk}: 確定={st['resolved']:4d}件 (見送り={st['skipped_gap']:3d}) | "
                f"勝率={st['win_rate']:5.1f}% | TP到達={st['tp_rate']:5.1f}% | "
                f"平均損益={st['avg_return_pct']:+5.2f}% | PF={st['profit_factor']:4.2f} | "
                f"平均R={st['avg_r']:+5.2f} | MFE={st['avg_mfe_pct']:+5.2f}% / MAE={st['avg_mae_pct']:+5.2f}%"
            )
        print("  --- スタイル別 (全ランク) ---")
        for sty in ("DIP_BUY", "REVERSAL", "BREAKOUT"):
            st = summ["by_style"][sty]
            print(
                f"  {sty:8s}: 確定={st['resolved']:4d}件 | 勝率={st['win_rate']:5.1f}% | "
                f"平均損益={st['avg_return_pct']:+5.2f}% | PF={st['profit_factor']:4.2f}"
            )
        print("  --- オプション補正(旬テーマ+地合い)別 [S/A/B対象] ---")
        for opt_k in ("TAILWIND", "NEUTRAL", "HEADWIND"):
            st = summ["by_option"][opt_k]
            print(
                f"  {opt_k:8s}: 確定={st['resolved']:4d}件 | 勝率={st['win_rate']:5.1f}% | "
                f"平均損益={st['avg_return_pct']:+5.2f}% | PF={st['profit_factor']:4.2f}"
            )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_evals).to_csv(OUTPUTS_DIR / "backtest_summary.csv", index=False, encoding="utf-8-sig")

    return {"short": summary_short, "mid": summary_mid, "total_saved": saved_cnt}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="日本株 因果バックテスト実行")
    parser.add_argument("--refresh", action="store_true", help="キャッシュを使わずYahooから再取得")
    args = parser.parse_args()
    run_backtest(refresh_data=args.refresh)
