"""インタラクティブ・モバイル最適化HTMLダッシュボードデータ＆スタンドアロンHTML生成モジュール."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.evaluation.metrics import RESOLVED_STATUSES, build_verification_tables
from src.features.pipeline import build_stock_features
from src.features.sector_flow import compute_market_regime_series
from src.runtime import OUTPUTS_DIR, load_all_configs
from src.storage.repository import StockRepository


def _clean_num(val: Any, digits: int = 2) -> float | None:
    try:
        f = float(val)
        if np.isfinite(f):
            return round(f, digits)
        return None
    except (TypeError, ValueError):
        return None


def build_dashboard_payload(
    repo: StockRepository,
    config_hash: str,
    run_mode: str = "EOD",
    chart_bars: int = 45,
) -> dict[str, Any]:
    """SQLiteからダッシュボード描画用の完全なJSONペイロードを構築する."""
    params, _, stocks_list, themes_map = load_all_configs()
    stock_meta_by_code = {s["code"]: s for s in stocks_list}
    themes_by_code = repo.get_stock_themes_map()

    all_codes = [s["code"] for s in stocks_list]
    price_map = repo.load_all_prices_dict(all_codes)

    bench_raw = price_map.get("1306.T") if "1306.T" in price_map else price_map.get("^N225")
    bench_feat = build_stock_features(bench_raw, params=params) if bench_raw is not None else None

    feature_dfs: dict[str, pd.DataFrame] = {}
    for code, df in price_map.items():
        feature_dfs[code] = build_stock_features(df, params=params, benchmark_df=bench_feat)

    regime_series = compute_market_regime_series(feature_dfs=feature_dfs, params=params)
    latest_jp_date = (
        str(bench_raw.iloc[-1]["date"])
        if bench_raw is not None and not bench_raw.empty
        else datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d")
    )
    regime_info = regime_series.get(
        latest_jp_date,
        {"regime_bonus": 0.0, "regime_label": "中立", "reasons": []},
    )

    # 1. マクロ指標サマリー
    macro_items: list[dict[str, Any]] = []
    for s in stocks_list:
        if s["asset_type"] != "MACRO_INDEX":
            continue
        fdf = feature_dfs.get(s["code"])
        if fdf is None or fdf.empty:
            continue
        last = fdf.iloc[-1]
        ma25 = _clean_num(last.get("ma25"), 2)
        close = _clean_num(last.get("close"), 2)
        above_ma25 = (close is not None and ma25 is not None and close >= ma25)
        macro_items.append(
            {
                "code": s["code"],
                "name": s["name"],
                "date": str(last["date"]),
                "close": close,
                "ret_1d": _clean_num(last.get("ret_1d"), 2),
                "ret_5d": _clean_num(last.get("ret_5d"), 2),
                "ret_20d": _clean_num(last.get("ret_20d"), 2),
                "above_ma25": above_ma25,
                "currency": s.get("currency", "JPY"),
            }
        )

    # 2. セクター・テーマ資金流入
    flows_raw = repo.get_latest_sector_flows(target_date=latest_jp_date)
    if not flows_raw:
        flows_raw = repo.get_latest_sector_flows()

    themes_flow: list[dict[str, Any]] = []
    sector_etf_flow: list[dict[str, Any]] = []
    for row in flows_raw:
        item = {
            "date": row["date"],
            "group_type": row["group_type"],
            "group_name": row["group_name"],
            "flow_score": round(float(row["flow_score"]), 1),
            "flow_delta_5d": round(float(row["flow_delta_5d"]), 1),
            "is_emerging": bool(row["is_emerging"]),
            "turnover_ratio_5_25": round(float(row["turnover_ratio_5_25"]), 2),
            "rel_return_5d": round(float(row["rel_return_5d"]), 2),
            "rel_return_20d": round(float(row["rel_return_20d"]), 2),
            "above_ma25_ratio": round(float(row["above_ma25_ratio"]) * 100.0, 0),
            "stock_count": int(row["stock_count"]),
        }
        if row["group_type"] == "THEME":
            constituents = [
                {"code": c, "name": stock_meta_by_code[c]["name"]}
                for c in themes_map.get(row["group_name"], [])
                if c in stock_meta_by_code
            ]
            item["constituents"] = constituents[:8]
            themes_flow.append(item)
        else:
            sector_etf_flow.append(item)

    emerging_themes = [t for t in themes_flow if t["is_emerging"]]

    # 3. 最新シグナル (SHORT & MID を銘柄ごとに統合) + Phase 2a 参考需給・決算データ
    latest_sigs = repo.get_latest_daily_signals(config_hash=config_hash)
    sd_map = repo.get_latest_supply_demand_map()
    earn_map = repo.get_next_earnings_map(latest_jp_date)
    stocks_payload_map: dict[str, dict[str, Any]] = {}

    for sig in latest_sigs:
        code = sig["code"]
        meta = stock_meta_by_code.get(code, {})
        entry = stocks_payload_map.get(code)
        if entry is None:
            fdf = feature_dfs.get(code)
            bars_list: list[dict[str, Any]] = []
            ret_1d = None
            ret_5d = None
            avg_vol_20 = None
            as_of_bar_date = sig["signal_date"]
            if fdf is not None and not fdf.empty:
                tail = fdf.tail(chart_bars)
                as_of_bar_date = str(fdf.iloc[-1]["date"])
                ret_1d = _clean_num(fdf.iloc[-1].get("ret_1d"), 2)
                ret_5d = _clean_num(fdf.iloc[-1].get("ret_5d"), 2)
                avg_vol_20 = _clean_num(fdf["volume"].tail(20).mean(), 2)
                for r in tail.itertuples(index=False):
                    bars_list.append(
                        {
                            "d": str(r.date),
                            "o": _clean_num(r.open, 2),
                            "h": _clean_num(r.high, 2),
                            "l": _clean_num(r.low, 2),
                            "c": _clean_num(r.close, 2),
                            "v": _clean_num(r.volume, 0),
                            "ma5": _clean_num(r.ma5, 2),
                            "ma25": _clean_num(r.ma25, 2),
                            "ma75": _clean_num(r.ma75, 2),
                            "bbu": _clean_num(r.bb_upper2, 2),
                            "bbl": _clean_num(r.bb_lower2, 2),
                            "sh1": _clean_num(r.dow_s_sh1, 2),
                            "sl1": _clean_num(r.dow_s_sl1, 2),
                        }
                    )

            sd_row = sd_map.get(code)
            earn_row = earn_map.get(code)
            supply_demand_obj: dict[str, Any] | None = None
            if sd_row or earn_row:
                m_buy = _clean_num(sd_row.get("margin_buy"), 0) if sd_row else None
                m_sell = _clean_num(sd_row.get("margin_sell"), 0) if sd_row else None
                buy_vol_days = (
                    round(m_buy / avg_vol_20, 2)
                    if (m_buy is not None and avg_vol_20 is not None and avg_vol_20 > 0)
                    else None
                )
                next_dt = earn_row.get("next_earnings_date") if earn_row else None
                days_left: int | None = None
                if next_dt:
                    try:
                        d1 = datetime.strptime(latest_jp_date[:10], "%Y-%m-%d")
                        d2 = datetime.strptime(str(next_dt)[:10], "%Y-%m-%d")
                        days_left = (d2 - d1).days
                    except ValueError:
                        days_left = None
                supply_demand_obj = {
                    "margin_buy": m_buy,
                    "margin_sell": m_sell,
                    "credit_ratio": _clean_num(sd_row.get("credit_ratio"), 2) if sd_row else None,
                    "buy_vol_days": buy_vol_days,
                    "margin_flag": (sd_row.get("margin_flag") or "") if sd_row else "",
                    "margin_date": (sd_row.get("margin_date") or "") if sd_row else "",
                    "inst_short_ratio": _clean_num(sd_row.get("inst_short_ratio"), 2) if sd_row else None,
                    "inst_short_count": int(sd_row.get("inst_short_count") or 0) if sd_row else 0,
                    "short_date": (sd_row.get("short_date") or "") if sd_row else "",
                    "next_earnings_date": next_dt,
                    "earnings_days_left": days_left,
                    "earnings_period": (earn_row.get("earnings_period") or "") if earn_row else "",
                }

            entry = {
                "code": code,
                "name": sig["stock_name"],
                "asset_type": sig["asset_type"],
                "market": sig["market"],
                "sector_name": sig["sector_name"],
                "is_watchlist": bool(sig["is_watchlist"]),
                "currency": sig["currency"],
                "themes": themes_by_code.get(code, []),
                "as_of_date": as_of_bar_date,
                "ret_1d": ret_1d,
                "ret_5d": ret_5d,
                "close": round(float(sig["signal_close"]), 2),
                "bars": bars_list,
                "supply_demand": supply_demand_obj,
                "short": None,
                "mid": None,
            }
            stocks_payload_map[code] = entry

        details = json.loads(sig["indicator_details_json"])
        rakuten = json.loads(sig["rakuten_order_json"])
        horizon_key = "short" if sig["horizon"] == "SHORT" else "mid"
        entry[horizon_key] = {
            "base_score": round(float(sig["base_score"]), 1),
            "base_rank": sig["base_rank"],
            "option_bonus": round(float(sig["option_bonus"]), 1),
            "sector_bonus": round(float(sig["sector_bonus"]), 1),
            "regime_bonus": round(float(sig["regime_bonus"]), 1),
            "adjusted_score": round(float(sig["adjusted_score"]), 1),
            "adjusted_rank": sig["adjusted_rank"],
            "style_tag": sig["style_tag"],
            "style_label": details.get("style_label", sig["style_tag"]),
            "tp_price": round(float(sig["tp_price"]), 2),
            "tp_reason": sig["tp_reason"],
            "sl_price": round(float(sig["sl_price"]), 2),
            "sl_reason": sig["sl_reason"],
            "risk_reward_ratio": round(float(sig["risk_reward_ratio"]), 2),
            "risk_pct": round((float(sig["sl_price"]) / float(sig["signal_close"]) - 1.0) * 100.0, 2),
            "reward_pct": round((float(sig["tp_price"]) / float(sig["signal_close"]) - 1.0) * 100.0, 2),
            "rakuten_order_type": sig["rakuten_order_type"],
            "rakuten_order": rakuten,
            "details": details,
        }

    signals_list = list(stocks_payload_map.values())
    signals_list.sort(
        key=lambda x: (
            (x["short"]["adjusted_score"] if x["short"] else 0.0),
            1 if x["is_watchlist"] else 0,
        ),
        reverse=True,
    )

    # 4. 検証データ（バックテスト＋フォワード答え合わせ）
    all_evals = repo.get_all_evaluated_signals(config_hash=config_hash)
    verif_short = build_verification_tables(all_evals, horizon="SHORT")
    verif_mid = build_verification_tables(all_evals, horizon="MID")

    resolved_rows = [
        r for r in all_evals
        if r.get("status") in RESOLVED_STATUSES and r.get("base_rank") in ("S", "A", "B")
    ]
    resolved_rows.sort(key=lambda r: (str(r.get("exit_date") or ""), float(r.get("base_score") or 0)), reverse=True)
    recent_resolved = [
        {
            "signal_date": r["signal_date"],
            "code": r["code"],
            "name": r["stock_name"],
            "is_watchlist": bool(r["is_watchlist"]),
            "horizon": r["horizon"],
            "base_rank": r["base_rank"],
            "base_score": round(float(r["base_score"]), 1),
            "option_bonus": round(float(r["option_bonus"]), 1),
            "style_tag": r["style_tag"],
            "entry_open": _clean_num(r.get("actual_entry_open"), 2),
            "exit_date": r.get("exit_date"),
            "exit_price": _clean_num(r.get("exit_price"), 2),
            "holding_days": r.get("holding_days"),
            "return_pct": _clean_num(r.get("return_pct"), 2),
            "r_multiple": _clean_num(r.get("r_multiple"), 2),
            "mfe_pct": _clean_num(r.get("mfe_pct"), 2),
            "mae_pct": _clean_num(r.get("mae_pct"), 2),
            "status": r["status"],
        }
        for r in resolved_rows[:60]
    ]

    pending_rows = [
        r for r in all_evals
        if r.get("status") == "PENDING" and (r.get("base_rank") in ("S", "A") or r.get("is_watchlist"))
    ]
    pending_rows.sort(key=lambda r: (str(r.get("signal_date")), float(r.get("base_score") or 0)), reverse=True)
    pending_sample = [
        {
            "signal_date": r["signal_date"],
            "code": r["code"],
            "name": r["stock_name"],
            "is_watchlist": bool(r["is_watchlist"]),
            "horizon": r["horizon"],
            "base_rank": r["base_rank"],
            "base_score": round(float(r["base_score"]), 1),
            "style_tag": r["style_tag"],
            "signal_close": _clean_num(r.get("signal_close"), 2),
            "tp_price": _clean_num(r.get("tp_price"), 2),
            "sl_price": _clean_num(r.get("sl_price"), 2),
            "holding_days": r.get("holding_days", 0),
            "return_pct": _clean_num(r.get("return_pct"), 2),
        }
        for r in pending_rows[:40]
    ]

    event_flash: list[dict[str, Any]] = []
    ef_path = OUTPUTS_DIR / "event_flash_latest.json"
    if ef_path.exists():
        try:
            loaded_ef = json.loads(ef_path.read_text(encoding="utf-8"))
            if isinstance(loaded_ef, list):
                event_flash = loaded_ef
        except Exception:
            event_flash = []

    now_jst = datetime.now(ZoneInfo("Asia/Tokyo")).strftime("%Y-%m-%d %H:%M JST")
    return {
        "meta": {
            "as_of_date": latest_jp_date,
            "generated_at_jst": now_jst,
            "run_mode": run_mode,
            "regime": regime_info,
            "total_scored": len(signals_list),
            "watchlist_count": sum(1 for x in signals_list if x["is_watchlist"]),
            "jp_equity_count": sum(1 for s in stocks_list if s["asset_type"] == "JP_EQUITY"),
            "config_hash": config_hash,
        },
        "macro": macro_items,
        "event_flash": event_flash,
        "emerging_themes": emerging_themes,
        "themes": themes_flow,
        "sector_etfs": sector_etf_flow,
        "signals": signals_list,
        "verification": {
            "short": verif_short,
            "mid": verif_mid,
            "recent_resolved": recent_resolved,
            "pending_signals": pending_sample,
        },
    }


def render_dashboard_html(payload: dict[str, Any], standalone: bool = True) -> str:
    """モバイル対応の単一ファイル完結型HTMLダッシュボードを生成する.

    Args:
        payload: build_dashboard_payload() の戻り値
        standalone: True の場合、ブラウザ直開き用に :root ライト/ダークCSS変数フォールバックを含める。
                    False の場合 (Antigravity Artifact用)、ホスト提供トークンのみを使用し :root 宣言を省く。
    """
    payload_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    standalone_css = ""
    if standalone:
        standalone_css = """
  <style>
    :root {
      --background: #f8fafc;
      --content: #ffffff;
      --card: #ffffff;
      --card-border: #e2e8f0;
      --border: #e2e8f0;
      --foreground: #0f172a;
      --muted-foreground: #64748b;
      --primary: #2563eb;
      --primary-foreground: #ffffff;
      --secondary: #f1f5f9;
      --secondary-foreground: #1e293b;
      --accent: #eff6ff;
      --success: #16a34a;
      --warning: #d97706;
      --error: #dc2626;
      --chart-1: #2563eb;
      --chart-2: #ea580c;
      --chart-3: #9333ea;
    }
    @media (prefers-color-scheme: dark) {
      :root {
        --background: #0b1120;
        --content: #111827;
        --card: #111827;
        --card-border: #1e293b;
        --border: #1e293b;
        --foreground: #f1f5f9;
        --muted-foreground: #94a3b8;
        --primary: #3b82f6;
        --primary-foreground: #ffffff;
        --secondary: #1e293b;
        --secondary-foreground: #e2e8f0;
        --accent: #172554;
        --success: #22c55e;
        --warning: #f59e0b;
        --error: #ef4444;
        --chart-1: #60a5fa;
        --chart-2: #fb923c;
        --chart-3: #c084fc;
      }
    }
  </style>"""

    tailwind_tag = (
        '<script src="https://cdn.tailwindcss.com"></script>'
        if standalone
        else '<script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>'
    )

    html = f"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>日本株 テクニカル定量スコアリング＆精度検証</title>
  {tailwind_tag}
  {standalone_css}
  <style>
    body {{
      background-color: var(--background);
      color: var(--foreground);
      font-family: -apple-system, BlinkMacSystemFont, "Hiragino Sans", "Yu Gothic UI", "Meiryo", sans-serif;
      -webkit-tap-highlight-color: transparent;
    }}
    .no-scrollbar::-webkit-scrollbar {{ display: none; }}
    .no-scrollbar {{ -ms-overflow-style: none; scrollbar-width: none; }}
    .tabular-nums {{ font-variant-numeric: tabular-nums; }}
  </style>
</head>
<body class="bg-[var(--background)] text-[var(--foreground)] antialiased m-0 p-0 min-h-screen">
  <div id="app" class="max-w-6xl mx-auto px-3 sm:px-5 pb-20 pt-3 space-y-3">
    <!-- Top Header & Regime Banner -->
    <header class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 sm:p-4 shadow-sm space-y-2.5">
      <div class="flex flex-wrap items-center justify-between gap-2">
        <div class="min-w-0">
          <div class="flex items-center gap-2 flex-wrap">
            <h1 class="text-base sm:text-lg font-bold tracking-tight">日本株 テクニカル定量スコアリング</h1>
            <span id="mode-badge" class="text-xs px-2 py-0.5 rounded-md font-medium bg-[var(--secondary)] text-[var(--secondary-foreground)]"></span>
          </div>
          <p id="asof-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5 tabular-nums"></p>
        </div>
        <div id="regime-box" class="flex items-center gap-2 px-3 py-1.5 rounded-lg border border-[var(--border)] bg-[var(--secondary)]"></div>
      </div>

      <!-- Macro Strip -->
      <div id="macro-strip" class="flex gap-2 overflow-x-auto no-scrollbar pb-0.5"></div>
    </header>

    <!-- Global Portfolio Sell/Buy Alert Bar (localStorage-only, hidden if empty) -->
    <div id="pf-global-alert" class="hidden rounded-xl border px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2 shadow-sm"></div>

    <!-- Primary Tab Navigation -->
    <nav class="flex gap-1.5 overflow-x-auto no-scrollbar bg-[var(--card)] border border-[var(--border)] rounded-xl p-1.5 sticky top-1 z-20 shadow-sm">
      <button data-tab="signals" class="tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors">
        シグナル &amp; ★お気に入り
      </button>
      <button data-tab="portfolio" class="tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors">
        💼 仮想PF・推奨売買<span id="pf-tab-badge" class="hidden ml-1 px-1.5 py-0.5 rounded-full text-[10px] bg-red-500 text-white"></span>
      </button>
      <button data-tab="themes" class="tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors">
        旬テーマ・資金流
      </button>
      <button data-tab="verification" class="tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors">
        精度検証・答え合わせ
      </button>
      <button data-tab="ops" class="tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors">
        スマホ運用・設定
      </button>
    </nav>

    <!-- TAB 1: Signals & Watchlist -->
    <section id="tab-signals" class="tab-panel space-y-3">
      <!-- Compact Mobile Controls -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <!-- Horizon Toggle -->
          <div class="inline-flex rounded-lg p-0.5 bg-[var(--secondary)] border border-[var(--border)]">
            <button id="hz-short" class="hz-btn px-3 py-1.5 rounded-md text-xs font-bold transition-colors">短期 (数日〜2週)</button>
            <button id="hz-mid" class="hz-btn px-3 py-1.5 rounded-md text-xs font-bold transition-colors">中期 (数週〜2ヶ月)</button>
          </div>
          <!-- Rank / Bonus Mode Toggle -->
          <div class="flex items-center gap-2">
            <label class="text-xs text-[var(--muted-foreground)] flex items-center gap-1.5 cursor-pointer select-none">
              <input id="sort-adjusted" type="checkbox" checked class="accent-[var(--primary)] w-3.5 h-3.5" />
              <span>逆風キャップ付き実践ランクで表示・並べる</span>
            </label>
          </div>
        </div>

        <!-- Quick Filter Pills -->
        <div class="flex gap-1.5 overflow-x-auto no-scrollbar pb-0.5" id="filter-pills">
          <button data-filter="WATCHLIST" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">★お気に入り</button>
          <button data-filter="ALL" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">全銘柄</button>
          <button data-filter="SA_ONLY" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">S・A推奨のみ</button>
          <button data-filter="PF_BUY" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">🟢 推奨買い</button>
          <button data-filter="PF_SELL" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">🔴 推奨売り/調整</button>
          <button data-filter="DIP_BUY" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">押し目・安値拾い</button>
          <button data-filter="REVERSAL" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">トレンド転換</button>
          <button data-filter="BREAKOUT" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">高値ブレイク</button>
          <button data-filter="TAILWIND" class="f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border border-[var(--border)] shrink-0">旬テーマ追い風</button>
        </div>

        <!-- Search & Active Theme Badge -->
        <div class="flex flex-wrap items-center gap-2">
          <input id="search-input" type="search" placeholder="コード・銘柄名・テーマ検索 (例: 7011, フジクラ, 半導体)"
            class="flex-1 min-w-[200px] px-3 py-1.5 text-xs rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-[var(--foreground)] placeholder-[var(--muted-foreground)] focus:outline-none focus:ring-1 focus:ring-[var(--primary)]" />
          <div id="active-theme-chip" class="hidden items-center gap-1.5 px-2.5 py-1 rounded-lg text-xs bg-[var(--accent)] text-[var(--primary)] border border-[var(--border)]">
            <span id="active-theme-name"></span>
            <button id="clear-theme-btn" class="font-bold px-1">✕</button>
          </div>
          <span id="signals-count" class="text-xs text-[var(--muted-foreground)] tabular-nums"></span>
        </div>
      </div>

      <!-- Signals Card List (Mobile-friendly) -->
      <div id="signals-list" class="grid grid-cols-1 md:grid-cols-2 gap-2.5"></div>
    </section>

    <!-- TAB 1.5: Virtual Portfolio & Algorithmic Buy/Sell Actions (localStorage-only, 100% private) -->
    <section id="tab-portfolio" class="tab-panel hidden space-y-3">
      <!-- Privacy Notice & KPI Summary -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-bold">💼 仮想ポートフォリオ ＆ 資金管理シミュレーション</h2>
            <p class="text-[11px] text-[var(--muted-foreground)]">🔒 データはこのスマホ/PCのブラウザ内（localStorage）だけに保存され、GitHubや他人には一切公開されません。</p>
          </div>
          <div class="flex items-center gap-1.5 flex-wrap">
            <button id="pf-notify-btn" type="button" class="px-2.5 py-1 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-xs font-medium">🔔 ブラウザ通知</button>
            <div class="inline-flex rounded-lg p-0.5 bg-[var(--secondary)] border border-[var(--border)]">
              <button id="pfhz-short" class="pfhz-btn px-2.5 py-1 rounded-md text-xs font-bold">短期基準</button>
              <button id="pfhz-mid" class="pfhz-btn px-2.5 py-1 rounded-md text-xs font-bold">中期基準</button>
            </div>
          </div>
        </div>
        <div id="pf-summary-grid" class="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-2 text-xs tabular-nums"></div>
        <div id="pf-brake-banner" class="hidden p-2.5 rounded-lg border text-xs leading-snug"></div>
      </div>

      <!-- Algorithmic Switching / Replacement Proposals (案1) -->
      <div id="pf-switch-card" class="hidden bg-[var(--card)] border border-indigo-500/40 rounded-xl p-3 space-y-2">
        <div class="flex items-center justify-between gap-2 flex-wrap">
          <h3 class="text-sm font-bold text-indigo-600 dark:text-indigo-400">🔄 銘柄入れ替え提案（案1：枠逼迫時の期待値スイッチング）</h3>
          <span id="pf-switch-count" class="text-xs text-[var(--muted-foreground)] tabular-nums">0件</span>
        </div>
        <p class="text-[11px] text-[var(--muted-foreground)]">条件：余力/Heat逼迫時に、保有3営業日以上＆実践B以下 → 新規実践S（RR 1.8以上・スコア差+20pt以上）へ入替可能</p>
        <div id="pf-switch-actions" class="space-y-2 text-xs"></div>
      </div>

      <!-- Algorithmic Recommended Actions: SELL / SL & BUY -->
      <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <h3 class="text-sm font-bold">🔴 保有銘柄の推奨「売り / SL調整」</h3>
            <span id="pf-sell-count" class="text-xs text-[var(--muted-foreground)] tabular-nums">0件</span>
          </div>
          <div id="pf-sell-actions" class="space-y-2 text-xs"></div>
        </div>

        <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <h3 class="text-sm font-bold">🟢 新規「買い」候補 TOP5（推奨株数・ブレーキ反映）</h3>
            <span class="text-[11px] text-[var(--muted-foreground)]">1R固定リスク計算</span>
          </div>
          <div id="pf-buy-actions" class="space-y-2 text-xs"></div>
        </div>
      </div>

      <!-- Open Positions & Quick Virtual Buy Form -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h3 class="text-sm font-bold">📦 仮想保有ポジション管理 ＆ クイック仮想買い</h3>
          <span class="text-[11px] text-[var(--muted-foreground)]">各銘柄カードの「詳細」画面からも1タップ登録できます</span>
        </div>
        <div class="grid grid-cols-1 sm:grid-cols-12 gap-2 p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-xs items-end">
          <div class="sm:col-span-5">
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">銘柄を選択</label>
            <select id="pf-quick-code" class="w-full px-2 py-1.5 rounded-lg bg-[var(--card)] border border-[var(--border)] text-xs"></select>
          </div>
          <div class="sm:col-span-2">
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">株数</label>
            <input id="pf-quick-shares" type="number" min="1" step="1" value="100" class="w-full px-2 py-1.5 rounded-lg bg-[var(--card)] border border-[var(--border)] text-xs tabular-nums" />
          </div>
          <div class="sm:col-span-3">
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">買付単価（円 / USD）</label>
            <input id="pf-quick-price" type="number" min="0.01" step="any" class="w-full px-2 py-1.5 rounded-lg bg-[var(--card)] border border-[var(--border)] text-xs tabular-nums" />
          </div>
          <div class="sm:col-span-2">
            <button id="pf-quick-buy-btn" type="button" class="w-full px-2.5 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-bold text-xs hover:opacity-90">＋仮想買い記録</button>
          </div>
        </div>
        <div id="pf-quick-note" class="text-[11px] text-[var(--muted-foreground)]"></div>
        <div id="pf-positions-list" class="space-y-2 text-xs"></div>
      </div>

      <!-- Closed Virtual Trades History -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h3 class="text-sm font-bold">📜 仮想決済履歴 ＆ 成績</h3>
          <span id="pf-history-stats" class="text-xs text-[var(--muted-foreground)] tabular-nums"></span>
        </div>
        <div id="pf-history-list" class="overflow-x-auto text-xs"></div>
      </div>

      <!-- Portfolio Rules & Settings -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h3 class="text-sm font-bold">⚙️ 資金管理ルール設定（ブラウザ内保存）</h3>
          <span id="pf-settings-msg" class="text-[11px] text-[var(--success)] font-semibold"></span>
        </div>
        <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs">
          <div>
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">初期総資金（円）</label>
            <input id="pf-set-capital" type="number" min="10000" step="10000" class="w-full px-2 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] tabular-nums" />
          </div>
          <div>
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">1回許容損失（%）</label>
            <input id="pf-set-risk" type="number" min="0.2" max="10" step="0.1" class="w-full px-2 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] tabular-nums" />
          </div>
          <div>
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">1銘柄上限（%）</label>
            <input id="pf-set-maxpos" type="number" min="5" max="100" step="5" class="w-full px-2 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] tabular-nums" />
          </div>
          <div>
            <label class="block text-[11px] text-[var(--muted-foreground)] mb-0.5">総リスク上限 Heat（%）</label>
            <input id="pf-set-maxheat" type="number" min="1" max="30" step="0.5" class="w-full px-2 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] tabular-nums" />
          </div>
        </div>
        <div class="flex flex-wrap items-center justify-between gap-2 text-xs pt-1">
          <label class="flex items-center gap-1.5 cursor-pointer select-none">
            <input id="pf-set-brake" type="checkbox" class="accent-[var(--primary)] w-3.5 h-3.5" />
            <span>残高×地合いブレーキを有効にする（余力不足・弱気地合い・同一テーマ重複時に新規買い自動減点）</span>
          </label>
          <div class="flex flex-wrap items-center gap-1.5">
            <button id="pf-save-settings-btn" type="button" class="px-3 py-1.5 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] font-bold">設定を保存</button>
            <button id="pf-export-btn" type="button" class="px-2.5 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] font-medium">JSON書出</button>
            <button id="pf-import-toggle-btn" type="button" class="px-2.5 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] font-medium">JSON読込</button>
            <button id="pf-reset-btn" type="button" class="px-2.5 py-1.5 rounded-lg border border-red-500/40 text-[var(--error)] font-medium">リセット</button>
          </div>
        </div>
        <div id="pf-import-box" class="hidden space-y-1.5 pt-1">
          <textarea id="pf-import-text" rows="3" placeholder="書き出した仮想ポートフォリオのJSONを貼り付けてください" class="w-full p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-[11px] font-mono"></textarea>
          <div class="flex items-center gap-2">
            <button id="pf-import-apply-btn" type="button" class="px-3 py-1 rounded-lg bg-[var(--primary)] text-[var(--primary-foreground)] text-xs font-bold">読み込んで反映</button>
            <span id="pf-import-msg" class="text-[11px] text-[var(--muted-foreground)]"></span>
          </div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--accent)]/35 border border-[var(--primary)]/25 text-[11px] leading-relaxed text-[var(--muted-foreground)]">
          📩 <strong class="text-[var(--foreground)]">Gmail / Discord で「売り・入替・買い」を自動受信する方法（完全非公開）</strong>：
          上の「<strong>JSON書出</strong>」でコピーした内容を、GitHubリポジトリの <code>Settings → Secrets and variables → Actions</code> に <strong><code>PORTFOLIO_JSON</code></strong> として登録してください。1日3回の定時通知（07:37 / 12:12 / 16:17 JST）に <strong>保有株の売り・SL調整アラート／銘柄入れ替え提案（案1）／推奨買い</strong> がまとめて届きます（暗号化SecretのためGitHub Pagesや他人には一切非公開です）。
        </div>
      </div>
    </section>

    <!-- TAB 2: Hot Themes & Sector Flows -->
    <section id="tab-themes" class="tab-panel hidden space-y-3">
      <div id="event-flash-box" class="hidden bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h2 class="text-sm font-bold flex items-center gap-1.5">⚡ イベント初動・PTS速報レーン（材料→PTS許容→T+2利確）</h2>
          <span class="text-xs text-[var(--muted-foreground)]">国策/機関声明・新テーマ速報対応</span>
        </div>
        <div id="event-flash-list" class="space-y-2"></div>
      </div>

      <div id="emerging-banner" class="hidden bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
        <div class="flex items-center justify-between">
          <h2 class="text-sm font-bold flex items-center gap-1.5">🔥 初動急浮上テーマ（5日間で資金急増）</h2>
          <span class="text-xs text-[var(--muted-foreground)]">タップで銘柄抽出</span>
        </div>
        <div id="emerging-cards" class="grid grid-cols-1 sm:grid-cols-3 gap-2"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h2 class="text-sm font-bold"><span id="themes-title-count">カスタム27テーマ</span> 資金流入ランキング</h2>
          <span class="text-xs text-[var(--muted-foreground)]">5日/25日売買代金比 × 対TOPIX相対強弱 × 25MA上比率</span>
        </div>
        <div id="themes-grid" class="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2"></div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2.5">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h2 class="text-sm font-bold">東証17業種ETF ＆ 半導体ETF 資金動向</h2>
          <span class="text-xs text-[var(--muted-foreground)]">市場全体のセクターローテーション把握</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs text-left border-collapse tabular-nums">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-2 pr-2">業種ETF</th>
                <th class="py-2 px-2 text-right">流入スコア</th>
                <th class="py-2 px-2 text-right">5日変化</th>
                <th class="py-2 px-2 text-right">代金倍率</th>
                <th class="py-2 px-2 text-right">対TOPIX 5日</th>
                <th class="py-2 pl-2 text-right">対TOPIX 20日</th>
              </tr>
            </thead>
            <tbody id="sector-etf-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 3: Verification & Accuracy -->
    <section id="tab-verification" class="tab-panel hidden space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-3">
        <div class="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 class="text-sm font-bold">2年間ゼロ・ルックアヘッド検証成績（日本株実データ）</h2>
            <p class="text-xs text-[var(--muted-foreground)]">判定翌日始値エントリー・同日衝突は保守的に損切り優先・ギャップ飛び過ぎ見送り除外</p>
          </div>
          <div class="inline-flex rounded-lg p-0.5 bg-[var(--secondary)] border border-[var(--border)]">
            <button id="vhz-short" class="vhz-btn px-3 py-1 rounded-md text-xs font-bold">短期 (10日上限)</button>
            <button id="vhz-mid" class="vhz-btn px-3 py-1 rounded-md text-xs font-bold">中期 (30日上限)</button>
          </div>
        </div>

        <!-- Summary Tables Grid -->
        <div class="grid grid-cols-1 lg:grid-cols-2 gap-3">
          <div class="border border-[var(--primary)]/40 rounded-lg p-2.5 space-y-1.5 bg-[var(--accent)]/20">
            <h3 class="text-xs font-bold text-[var(--primary)]">①-A 逆風キャップ付き実践ランク別 (推奨運用)</h3>
            <div class="overflow-x-auto">
              <table class="w-full text-xs tabular-nums">
                <thead>
                  <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                    <th class="py-1.5 text-left">実践ランク</th>
                    <th class="py-1.5 text-right">確定数</th>
                    <th class="py-1.5 text-right">勝率</th>
                    <th class="py-1.5 text-right">平均損益</th>
                    <th class="py-1.5 text-right">PF</th>
                    <th class="py-1.5 text-right">平均R</th>
                    <th class="py-1.5 text-right">MFE/MAE</th>
                  </tr>
                </thead>
                <tbody id="verif-adj-rank-tbody"></tbody>
              </table>
            </div>
          </div>

          <div class="border border-[var(--border)] rounded-lg p-2.5 space-y-1.5">
            <h3 class="text-xs font-bold text-[var(--muted-foreground)]">①-B 純粋テクニカル基本ランク別 (補正前)</h3>
            <div class="overflow-x-auto">
              <table class="w-full text-xs tabular-nums">
                <thead>
                  <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                    <th class="py-1.5 text-left">基本ランク</th>
                    <th class="py-1.5 text-right">確定数</th>
                    <th class="py-1.5 text-right">勝率</th>
                    <th class="py-1.5 text-right">平均損益</th>
                    <th class="py-1.5 text-right">PF</th>
                    <th class="py-1.5 text-right">平均R</th>
                    <th class="py-1.5 text-right">MFE/MAE</th>
                  </tr>
                </thead>
                <tbody id="verif-rank-tbody"></tbody>
              </table>
            </div>
          </div>

          <div class="lg:col-span-2 border border-[var(--border)] rounded-lg p-2.5 space-y-1.5">
            <h3 class="text-xs font-bold text-[var(--muted-foreground)]">② スタイルタグ別（全ランク vs S・A抽出）</h3>
            <div class="overflow-x-auto">
              <table class="w-full text-xs tabular-nums">
                <thead>
                  <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                    <th class="py-1.5 text-left">スタイル</th>
                    <th class="py-1.5 text-right">確定数</th>
                    <th class="py-1.5 text-right">勝率</th>
                    <th class="py-1.5 text-right">平均損益</th>
                    <th class="py-1.5 text-right">PF</th>
                    <th class="py-1.5 text-right">平均R</th>
                  </tr>
                </thead>
                <tbody id="verif-style-tbody"></tbody>
              </table>
            </div>
          </div>
        </div>

        <div class="border border-[var(--border)] rounded-lg p-2.5 space-y-1.5">
          <h3 class="text-xs font-bold text-[var(--muted-foreground)]">③ 旬セクター・地合いオプション補正の効果比較（B以上対象）</h3>
          <div class="overflow-x-auto">
            <table class="w-full text-xs tabular-nums">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-1.5 text-left">外部環境オプション</th>
                  <th class="py-1.5 text-right">確定数</th>
                  <th class="py-1.5 text-right">勝率</th>
                  <th class="py-1.5 text-right">TP到達率</th>
                  <th class="py-1.5 text-right">平均損益</th>
                  <th class="py-1.5 text-right">PF</th>
                  <th class="py-1.5 text-right">平均R</th>
                </tr>
              </thead>
              <tbody id="verif-option-tbody"></tbody>
            </table>
          </div>
        </div>
      </div>

      <!-- Recent Resolved & Pending -->
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-3 space-y-2">
        <div class="flex items-center justify-between flex-wrap gap-2">
          <h3 class="text-sm font-bold">直近の答え合わせ結果（S/A/B）</h3>
          <span class="text-xs text-[var(--muted-foreground)]">フォワード追跡中の未決着: <strong id="pending-count">0</strong>件</span>
        </div>
        <div class="overflow-x-auto">
          <table class="w-full text-xs tabular-nums whitespace-nowrap">
            <thead>
              <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                <th class="py-1.5 pr-2 text-left">判定日</th>
                <th class="py-1.5 px-2 text-left">銘柄</th>
                <th class="py-1.5 px-2 text-center">軸/ランク</th>
                <th class="py-1.5 px-2 text-left">スタイル</th>
                <th class="py-1.5 px-2 text-right">買値→売値</th>
                <th class="py-1.5 px-2 text-right">損益 / R</th>
                <th class="py-1.5 pl-2 text-center">決着</th>
              </tr>
            </thead>
            <tbody id="resolved-tbody"></tbody>
          </table>
        </div>
      </div>
    </section>

    <!-- TAB 4: Smartphone Operations Guide -->
    <section id="tab-ops" class="tab-panel hidden space-y-3">
      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 text-xs sm:text-sm leading-relaxed">
        <h2 class="text-base font-bold">PC起動不要・スマホ自動配信の運用ガイド</h2>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-3">
          <div class="p-3 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5">
            <h3 class="font-bold">1. 1日4回の自動スケジュール (.github/workflows)</h3>
            <ul class="list-disc pl-4 space-y-1 text-xs text-[var(--muted-foreground)]">
              <li><strong>07:37 JST (寄り前)</strong>: 米国SOX・NASDAQ・ドル円を反映した地合い速報</li>
              <li><strong>12:12 JST (前場折り返し)</strong>: 前場引けデータで当日の資金流入テーマ速報</li>
              <li><strong>16:17 JST (大引け確定)</strong>: 確定日足スコアリング＋過去ログ自動答え合わせ＋SQLite蓄積</li>
              <li><strong>20:07 JST (夜間PTS速報)</strong>: 国策・機関声明イベント速報スキャン</li>
            </ul>
          </div>
          <div class="p-3 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5">
            <h3 class="font-bold">2. スマホからの確認＆楽天iSPEED入力</h3>
            <ul class="list-disc pl-4 space-y-1 text-xs text-[var(--muted-foreground)]">
              <li>GitHub Pages URLをスマホ「ホーム画面に追加」でアプリ化</li>
              <li>Gmail（アプリパスワード）・Discord・Slackを設定すれば、配信時にS/A銘柄・旬テーマTOP3・URLを自動通知</li>
              <li>各銘柄の詳細モーダルにある<strong>iSPEED注文レシピ</strong>(IFO / IFDトレイリング / リザーブ)をそのまま入力</li>
            </ul>
          </div>
          <div class="p-3 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5">
            <h3 class="font-bold">3. 監視銘柄・テーマ・配点のカスタマイズ</h3>
            <ul class="list-disc pl-4 space-y-1 text-xs text-[var(--muted-foreground)]">
              <li><code>config/universe.yaml</code>: 監視銘柄（現在45銘柄登録済み）の追加・削除</li>
              <li><code>config/themes.yaml</code>: 新しい旬テーマと代表銘柄をいつでも追記可能</li>
              <li><code>config/scoring_params.yaml</code>: 各指標の配点、ATR損切り/利確倍率、RRガードレールを調整</li>
            </ul>
          </div>
          <div class="p-3 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5">
            <h3 class="font-bold">4. 精度検証とPhase 2a（観測モード）</h3>
            <ul class="list-disc pl-4 space-y-1 text-xs text-[var(--muted-foreground)]">
              <li><code>config_snapshots</code> テーブルに設定ハッシュを自動記録し、チューニング前後の成績比較が可能</li>
              <li><strong>Phase 2a 稼働中</strong>：JPX公式の信用残・日々公表・機関空売り残高・決算予定日を自動蓄積し、スコア非反映の参考マークとして表示（データ蓄積後に勝率検証してから配点検討）</li>
            </ul>
          </div>
        </div>
      </div>

      <div class="bg-[var(--card)] border border-[var(--border)] rounded-xl p-4 space-y-3 text-xs sm:text-sm leading-relaxed">
        <h2 class="text-base font-bold">📖 かんたん用語ミニ辞典（ダッシュボードの見方）</h2>
        <div class="grid grid-cols-1 md:grid-cols-2 gap-2.5 text-xs">
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">RR比（リスクリワード比）</h3>
            <p class="text-[var(--muted-foreground)]">損切り幅を1とした時の利確幅の倍率（<code>利確幅 ÷ 損切り幅</code>）。点数がS水準でも、<strong>RR 1.5未満はA、1.2未満はB</strong>へ自動制限して割に合わない取引を防ぎます。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">TP / SL</h3>
            <p class="text-[var(--muted-foreground)]"><strong>TP</strong>は利確目標ライン（直近戻り高値の手前や+ATR目標）、<strong>SL</strong>は損切り逆指値ライン（ダウ直近押し安値割れ基準）。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">PF（プロフィットファクター）</h3>
            <p class="text-[var(--muted-foreground)]"><code>総利益 ÷ 総損失</code>。1.0でトントン、<strong>1.3以上で優秀、1.5以上</strong>ならスイング手法として非常に強い水準です。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">平均R（アール倍数）</h3>
            <p class="text-[var(--muted-foreground)]">1回の損切り許容幅を <code>1R</code> とした平均リターン。<code>+0.30R</code> なら許容損失1万円あたり平均+3,000円の期待値です。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">MFE / MAE</h3>
            <p class="text-[var(--muted-foreground)]"><strong>MFE</strong>は決済までの最大含み益、<strong>MAE</strong>は最大含み損。利確目標が遠すぎないか・損切り幅が近すぎないかを点検する指標です。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">GU（ギャップアップ）と見送り上限</h3>
            <p class="text-[var(--muted-foreground)]">翌日始値が前日終値より高く寄ること。すでに<strong>TP幅の40%超</strong>高く寄ったら利幅が削れているため買わずに見送ります。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">ATR（値動きの目安幅）</h3>
            <p class="text-[var(--muted-foreground)]">1日の平均的な値幅。ボラティリティが大きい銘柄ほどSL/TP幅を広めに、落ち着いた銘柄ほど狭めに自動調整します。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">BBスクイーズ / +1.6σ</h3>
            <p class="text-[var(--muted-foreground)]">バンド幅が縮んでエネルギーを溜めた状態が<strong>スクイーズ</strong>。<code>+0.8〜+1.9σ</code> が伸び始めの適温帯、<code>+2σ</code> 超は過熱警戒です。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">RSI（14日）</h3>
            <p class="text-[var(--muted-foreground)]">買われすぎ・売られすぎ指標（0〜100）。<code>45〜63</code> 前後が過熱していない適温ゾーン、<code>70</code> 超は高値掴み警戒です。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">楽天 iSPEED 注文3種</h3>
            <p class="text-[var(--muted-foreground)]"><strong>IFO</strong>＝新規買＋利確＋損切同時（押し目陽線向け）／<strong>IFDトレイリング</strong>＝高値追従逆指値（ブレイク向け）／<strong>リザーブ</strong>＝前日高値超え確認後に発注（陰線向け）。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">信用倍率・しこり目安（Phase 2a）</h3>
            <p class="text-[var(--muted-foreground)]"><code>信用買い残 ÷ 信用売り残</code>。<strong>10倍以上</strong>や買い残が<strong>20日平均出来高の5日分以上</strong>あると、戻り売り圧力が重くなりがちです（スコア非反映の参考表示）。</p>
          </div>
          <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-0.5">
            <h3 class="font-bold text-[var(--primary)]">機関空売り・決算接近マーク（Phase 2a）</h3>
            <p class="text-[var(--muted-foreground)]"><strong>機関空売り</strong>は発行済株式0.5%以上の大口空売り合計比率。<strong>決算あと7日以内</strong>は発表翌日の急騰・急落（ギャップ）に注意するための目印です。</p>
          </div>
        </div>
      </div>
    </section>
  </div>

  <!-- Detail Modal / Sheet (Mobile-first) -->
  <div id="detail-modal" class="fixed inset-0 z-50 hidden items-end sm:items-center justify-center bg-black/60 p-0 sm:p-4">
    <div class="bg-[var(--card)] border border-[var(--border)] w-full sm:max-w-2xl max-h-[92vh] overflow-y-auto rounded-t-2xl sm:rounded-2xl p-4 space-y-3 shadow-2xl">
      <div class="flex items-start justify-between gap-2 pb-2 border-b border-[var(--border)]">
        <div class="min-w-0">
          <div class="flex items-center gap-2 flex-wrap">
            <span id="md-code" class="text-xs font-mono px-2 py-0.5 rounded bg-[var(--secondary)]"></span>
            <h2 id="md-name" class="text-base sm:text-lg font-bold truncate"></h2>
            <span id="md-star" class="text-xs font-bold text-[var(--warning)]"></span>
          </div>
          <p id="md-sub" class="text-xs text-[var(--muted-foreground)] mt-0.5"></p>
        </div>
        <button id="md-close" class="px-2.5 py-1 rounded-lg bg-[var(--secondary)] text-xs font-bold shrink-0">閉じる ✕</button>
      </div>

      <!-- Score Summary Header -->
      <div id="md-score-banner" class="grid grid-cols-2 sm:grid-cols-4 gap-2 text-xs"></div>
      <div id="md-summary" class="hidden p-2.5 rounded-xl bg-[var(--accent)]/40 border border-[var(--primary)]/30 text-xs leading-relaxed"></div>

      <!-- Candlestick + TP/SL Canvas -->
      <div class="bg-[var(--secondary)] border border-[var(--border)] rounded-xl p-2 space-y-1.5">
        <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)] px-1 flex-wrap gap-1.5">
          <div class="flex items-center gap-1.5 flex-wrap">
            <span id="chart-caption">日足チャート (45本 + TP/SL・BB±2σ全体)</span>
            <span id="chart-span-badge" class="px-1.5 py-0.5 rounded bg-[var(--card)] border border-[var(--border)] text-[10px] tabular-nums"></span>
          </div>
          <div class="flex items-center gap-2 tabular-nums">
            <span class="text-[var(--success)] font-semibold">--- TP(利確)</span>
            <span class="text-[var(--error)] font-semibold">--- SL(損切)</span>
          </div>
        </div>
        <div class="w-full overflow-x-auto">
          <canvas id="stock-chart" class="w-full block" style="height: 280px;"></canvas>
        </div>
      </div>

      <!-- 4-Pillar Breakdown & Option Bonus -->
      <div class="grid grid-cols-1 sm:grid-cols-2 gap-2.5 text-xs">
        <div class="border border-[var(--border)] rounded-xl p-3 space-y-2">
          <h3 class="font-bold">テクニカル4本柱内訳（基本点100点＋パターン加減点）</h3>
          <div id="md-pillars" class="space-y-1.5"></div>
          <div id="md-notes" class="text-xs text-[var(--muted-foreground)] pt-1 border-t border-[var(--border)]"></div>
        </div>

        <div class="border border-[var(--border)] rounded-xl p-3 space-y-2">
          <div class="flex items-center justify-between gap-2">
            <h3 class="font-bold">楽天証券 iSPEED 注文レシピ</h3>
            <span id="md-order-type" class="px-2 py-0.5 rounded bg-[var(--accent)] text-[var(--primary)] font-bold"></span>
          </div>
          <div id="md-order-body" class="space-y-1.5 tabular-nums"></div>
          <div id="md-pf-box" class="pt-2 mt-2 border-t border-[var(--border)] space-y-1.5"></div>
        </div>
      </div>

      <!-- Phase 2a: JPX Supply/Demand & Earnings Schedule (Observe-Only Reference Box) -->
      <div id="md-sd-box" class="hidden border border-[var(--border)] rounded-xl p-3 space-y-2 text-xs"></div>
    </div>
  </div>

  <script>
    const DATA = {payload_json};

    const state = {{
      tab: "signals",
      horizon: "short",
      verifHorizon: "short",
      filter: "WATCHLIST",
      sortAdjusted: true,
      search: "",
      themeFilter: "",
      selectedCode: null,
    }};

    const RANK_STYLE = {{
      S: "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 border-emerald-500/40",
      A: "bg-blue-500/15 text-blue-600 dark:text-blue-400 border-blue-500/40",
      B: "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/40",
      C: "bg-slate-500/15 text-slate-600 dark:text-slate-400 border-slate-500/30",
    }};

    const STYLE_LABELS = {{
      DIP_BUY: "押し目・安値拾い型",
      REVERSAL: "トレンド転換型",
      BREAKOUT: "高値ブレイク型",
    }};

    const OPTION_LABELS = {{
      TAILWIND: "追い風 (+4pt以上)",
      NEUTRAL: "中立 (-1〜+4pt未満)",
      HEADWIND: "逆風 (-1pt未満)",
    }};

    const esc = s => String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");

    function fmtPrice(val, currency) {{
      if (val === null || val === undefined) return "—";
      if (currency === "USD") return "$" + Number(val).toFixed(2);
      return Number(val).toLocaleString("ja-JP", {{ maximumFractionDigits: 1 }}) + "円";
    }}

    function fmtPct(val) {{
      if (val === null || val === undefined) return "—";
      const n = Number(val);
      return (n >= 0 ? "+" : "") + n.toFixed(2) + "%";
    }}

    function pctClass(val) {{
      if (val === null || val === undefined) return "text-[var(--muted-foreground)]";
      return Number(val) >= 0 ? "text-[var(--success)]" : "text-[var(--error)]";
    }}

    // =========================================================================
    // Option A: Virtual Portfolio Simulator & Algorithmic Buy/Sell Engine
    // (100% client-side localStorage, zero server/GitHub exposure)
    // =========================================================================
    const PF_STORAGE_KEY = "jp_stock_scorer_pf_v1";
    const DEFAULT_PF = {{
      settings: {{
        initial_capital: 1000000,
        risk_per_trade_pct: 1.5,
        max_single_pct: 25,
        max_heat_pct: 6.0,
        use_brake: true,
      }},
      positions: [],
      closed_trades: [],
    }};
    window._pfMem = null;

    function loadPortfolio() {{
      try {{
        const raw = window.localStorage.getItem(PF_STORAGE_KEY);
        if (raw) {{
          const obj = JSON.parse(raw);
          if (obj && typeof obj === "object") {{
            return {{
              settings: Object.assign({{}}, DEFAULT_PF.settings, obj.settings || {{}}),
              positions: Array.isArray(obj.positions) ? obj.positions : [],
              closed_trades: Array.isArray(obj.closed_trades) ? obj.closed_trades : [],
            }};
          }}
        }}
      }} catch (e) {{
        if (window._pfMem) return window._pfMem;
      }}
      if (!window._pfMem) window._pfMem = JSON.parse(JSON.stringify(DEFAULT_PF));
      return window._pfMem;
    }}

    function savePortfolio(pf) {{
      window._pfMem = pf;
      try {{
        window.localStorage.setItem(PF_STORAGE_KEY, JSON.stringify(pf));
      }} catch (e) {{}}
    }}

    function getUsdJpyRate() {{
      const m = (DATA.macro || []).find(x => x.code === "JPY=X" || (x.name || "").includes("ドル円"));
      return (m && Number(m.close) > 50) ? Number(m.close) : 155.0;
    }}

    function fmtJpy(val) {{
      if (val === null || val === undefined || !isFinite(Number(val))) return "—";
      return Math.round(Number(val)).toLocaleString("ja-JP") + "円";
    }}

    function calcDaysBetween(d1, d2) {{
      if (!d1 || !d2) return 0;
      const t1 = Date.parse(d1);
      const t2 = Date.parse(d2);
      if (!isFinite(t1) || !isFinite(t2)) return 0;
      return Math.max(0, Math.floor((t2 - t1) / 86400000));
    }}

    function evaluateSellAlert(pos, item, sc, curPx, pnlPct, daysHeld) {{
      const asOf = (DATA.meta && DATA.meta.as_of_date) || "";
      const isSameDayEntry = pos.entry_date === asOf;
      const lastBar = (item && item.bars && item.bars.length) ? item.bars[item.bars.length - 1] : null;
      const barLow = (!isSameDayEntry && lastBar && lastBar.l != null) ? Number(lastBar.l) : curPx;
      const barHigh = (!isSameDayEntry && lastBar && lastBar.h != null) ? Number(lastBar.h) : curPx;
      const tp = Number(pos.tp_price || 0);
      const sl = Number(pos.sl_price || 0);

      if (sl > 0 && (curPx <= sl || barLow <= sl)) {{
        return {{ code: "SL_HIT", severity: 5, badge: "🚨 損切り到達・撤退推奨", cls: "bg-red-500/15 text-[var(--error)] border-red-500/40", note: `現在値/安値がSL(${{fmtPrice(sl, pos.currency)}})に到達` }};
      }}
      if (tp > 0 && (curPx >= tp || barHigh >= tp)) {{
        return {{ code: "TP_HIT", severity: 4, badge: "🎯 利確到達・売り推奨", cls: "bg-emerald-500/15 text-[var(--success)] border-emerald-500/40", note: `現在値/高値がTP(${{fmtPrice(tp, pos.currency)}})に到達` }};
      }}
      if (pos.horizon === "mid" && !pos.breakeven_locked && pnlPct >= 4.5) {{
        const bePx = Math.round(pos.entry_price * 1.002 * 10) / 10;
        return {{ code: "BE_LOCK", severity: 3, badge: "🔒 建値ロック発動・SL引上げ推奨", cls: "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/40", note: `含み益${{fmtPct(pnlPct)}}達成。SLを建値+0.2%(${{fmtPrice(bePx, pos.currency)}})へ引上げ推奨` }};
      }}
      if (sc && sc.details) {{
        const cdl = sc.details.cdl_label || "";
        const regB = Number((DATA.meta && DATA.meta.regime && DATA.meta.regime.regime_bonus) || 0);
        const badReasons = [];
        if (cdl.includes("大陰線安値引け")) badReasons.push("大陰線安値引け");
        if (sc.details.dow_head_shoulders_warn) badReasons.push("三尊警戒");
        else if (sc.details.dow_double_top_warn) badReasons.push("ダブルトップ警戒");
        if (sc.details.dow_trend === "DOWNTREND") badReasons.push("ダウ下降転換");
        if (sc.adjusted_rank === "C" && regB < 0) badReasons.push("弱気地合い×実践C");
        if (badReasons.length) {{
          return {{ code: "CHART_WARN", severity: 2, badge: "⚠️ チャート悪化・縮小/手仕舞い検討", cls: "bg-orange-500/15 text-orange-600 dark:text-orange-400 border-orange-500/40", note: badReasons.join("・") }};
        }}
      }}
      const maxCalDays = pos.horizon === "mid" ? 42 : 14;
      if (daysHeld >= maxCalDays) {{
        return {{ code: "TIME_EXIT", severity: 1, badge: "⏱️ 保有期間超過・入替検討", cls: "bg-[var(--secondary)] text-[var(--foreground)] border-[var(--border)]", note: `保有${{daysHeld}}日経過(目安${{maxCalDays}}日)。資金効率見直し検討` }};
      }}
      const toTp = (tp > 0 && curPx > 0) ? ((tp / curPx - 1) * 100) : null;
      const toSl = (sl > 0 && curPx > 0) ? ((sl / curPx - 1) * 100) : null;
      return {{ code: "HOLD", severity: 0, badge: "✅ 保有継続", cls: "bg-[var(--secondary)] text-[var(--muted-foreground)] border-[var(--border)]", note: `TPまで${{toTp !== null ? fmtPct(toTp) : "—"}} ／ SLまで${{toSl !== null ? fmtPct(toSl) : "—"}}` }};
    }}

    function calcBizDaysBetween(d1, d2) {{
      if (!d1 || !d2) return 0;
      const t1 = Date.parse(String(d1).slice(0, 10) + "T00:00:00Z");
      const t2 = Date.parse(String(d2).slice(0, 10) + "T00:00:00Z");
      if (!isFinite(t1) || !isFinite(t2) || t2 <= t1) return 0;
      let cnt = 0;
      const cur = new Date(t1 + 86400000);
      while (cur.getTime() <= t2) {{
        const dow = cur.getUTCDay();
        if (dow !== 0 && dow !== 6) cnt += 1;
        cur.setUTCDate(cur.getUTCDate() + 1);
      }}
      return cnt;
    }}

    function computePortfolioMetrics(pf) {{
      const fx = getUsdJpyRate();
      const s = pf.settings || DEFAULT_PF.settings;
      const asOf = (DATA.meta && DATA.meta.as_of_date) || "";
      const sigMap = new Map((DATA.signals || []).map(x => [x.code, x]));
      const realizedPnlJpy = (pf.closed_trades || []).reduce((acc, t) => acc + Number(t.pnl_jpy || 0), 0);
      let investedCostJpy = 0;
      let investedMarketJpy = 0;
      let currentHeatJpy = 0;
      const heldCodes = new Set();
      const heldThemes = new Map();

      const positions = (pf.positions || []).map(pos => {{
        const item = sigMap.get(pos.code) || null;
        const sc = item ? (item[pos.horizon] || item.short || item.mid) : null;
        const rate = pos.currency === "USD" ? fx : 1.0;
        const curPx = item ? Number(item.close) : Number(pos.entry_price);
        const costJpy = Number(pos.entry_price) * Number(pos.shares) * rate;
        const mktJpy = curPx * Number(pos.shares) * rate;
        const pnlJpy = mktJpy - costJpy;
        const pnlPct = pos.entry_price > 0 ? ((curPx / pos.entry_price - 1) * 100) : 0;
        const slRiskPerShare = Math.max(0, Number(pos.entry_price) - Number(pos.sl_price || 0));
        const heatJpy = slRiskPerShare * Number(pos.shares) * rate;
        const daysHeld = calcDaysBetween(pos.entry_date, asOf);
        const bizDaysHeld = calcBizDaysBetween(pos.entry_date, asOf);
        const liveScore = sc ? Number(sc.adjusted_score || 0) : null;
        const liveRank = sc ? (sc.adjusted_rank || sc.base_rank || "") : "";
        const sellAlert = evaluateSellAlert(pos, item, sc, curPx, pnlPct, daysHeld);

        investedCostJpy += costJpy;
        investedMarketJpy += mktJpy;
        currentHeatJpy += heatJpy;
        heldCodes.add(pos.code);
        const themes = (item && item.themes) ? item.themes : (pos.themes || []);
        themes.forEach(th => {{ if (!heldThemes.has(th)) heldThemes.set(th, pos.code); }});

        return Object.assign({{}}, pos, {{
          name: item ? item.name : (pos.name || pos.code),
          curPx,
          costJpy,
          mktJpy,
          pnlJpy,
          pnlPct,
          heatJpy,
          daysHeld,
          bizDaysHeld,
          themes,
          liveScore,
          liveRank,
          sellAlert,
        }});
      }});

      const unrealizedPnlJpy = investedMarketJpy - investedCostJpy;
      const cashJpy = Number(s.initial_capital) + realizedPnlJpy - investedCostJpy;
      const totalEquityJpy = Math.max(1, cashJpy + investedMarketJpy);
      const investedPct = (investedMarketJpy / totalEquityJpy) * 100;
      const cashPct = (cashJpy / totalEquityJpy) * 100;
      const heatPct = (currentHeatJpy / totalEquityJpy) * 100;
      const urgentCount = positions.filter(p => p.sellAlert.severity >= 2).length;

      return {{
        settings: s,
        fx,
        positions,
        realizedPnlJpy,
        investedCostJpy,
        investedMarketJpy,
        unrealizedPnlJpy,
        cashJpy,
        totalEquityJpy,
        investedPct,
        cashPct,
        currentHeatJpy,
        heatPct,
        heldCodes,
        heldThemes,
        urgentCount,
      }};
    }}

    function findSwitchProposals(pfM, horizonKey) {{
      const hz = horizonKey || state.horizon || "short";
      const allPos = pfM.positions || [];
      if (!allPos.length) return [];
      const sigMap = new Map((DATA.signals || []).map(x => [x.code, x]));
      const totalEq = Math.max(1, Number(pfM.totalEquityJpy || 1));

      // 1. 枠逼迫でそのまま買えない新規S候補 (RR >= 1.8)
      const constrained = [];
      (DATA.signals || []).forEach(item => {{
        if (pfM.heldCodes.has(item.code)) return;
        const sc = item[hz];
        if (!sc) return;
        const adjRk = sc.adjusted_rank || sc.base_rank || "C";
        const rr = Number(sc.risk_reward_ratio || 0);
        if (adjRk !== "S" || rr < 1.8) return;
        const adjNow = evalPortfolioAdjustment(item, sc, pfM);
        const szNow = calcRecommendedSize(item, sc, pfM);
        const canBuyNow = item.currency === "USD" ? (szNow.shares >= 1) : (szNow.shares >= 100 || szNow.kabuMini >= 1);
        const isConstrained = adjNow.blocked || adjNow.pfRank !== "S" || !canBuyNow || (pfM.cashPct < 25.0 && item.currency !== "USD" && szNow.shares < 100);
        if (isConstrained) {{
          constrained.push({{ item, sc, buyScore: Number(sc.adjusted_score || 0), buyRr: rr }});
        }}
      }});
      if (!constrained.length) return [];
      constrained.sort((a, b) => (b.buyScore !== a.buyScore) ? (b.buyScore - a.buyScore) : (b.buyRr - a.buyRr));

      // 2. 売却対象となる保有株 (3営業日以上・SL/TP未到達・現在実践B/C)
      const victims = [];
      allPos.forEach(p => {{
        if (Number(p.bizDaysHeld || 0) < 3) return;
        if (p.sellAlert && (p.sellAlert.code === "SL_HIT" || p.sellAlert.code === "TP_HIT")) return;
        const sItem = sigMap.get(p.code);
        if (!sItem) return;
        const sellSc = sItem[p.horizon] || sItem[hz];
        if (!sellSc) return;
        const sellRank = sellSc.adjusted_rank || sellSc.base_rank || "";
        if (!["B", "C"].includes(sellRank)) return;
        victims.push({{ sellPos: p, sellRank, sellScore: Number(sellSc.adjusted_score || 0) }});
      }});
      if (!victims.length) return [];
      victims.sort((a, b) => a.sellScore - b.sellScore);

      const usedIds = new Set();
      const usedBuys = new Set();
      const proposals = [];
      for (const c of constrained) {{
        if (usedBuys.has(c.item.code)) continue;
        for (const v of victims) {{
          if (usedIds.has(v.sellPos.id)) continue;
          const scoreGap = c.buyScore - v.sellScore;
          if (scoreGap < 20.0) continue;

          const freedMkt = Number(v.sellPos.mktJpy || 0);
          const freedHeat = Number(v.sellPos.heatJpy || 0);
          const newCash = Number(pfM.cashJpy || 0) + freedMkt;
          const newInv = Math.max(0, Number(pfM.investedMarketJpy || 0) - freedMkt);
          const newHeat = Math.max(0, Number(pfM.currentHeatJpy || 0) - freedHeat);
          const newThemes = new Map();
          allPos.forEach(op => {{
            if (op.id === v.sellPos.id) return;
            (op.themes || []).forEach(th => {{ if (!newThemes.has(th)) newThemes.set(th, op.code); }});
          }});
          const postMetrics = Object.assign({{}}, pfM, {{
            cashJpy: newCash,
            cashPct: (newCash / totalEq) * 100,
            investedMarketJpy: newInv,
            investedPct: (newInv / totalEq) * 100,
            currentHeatJpy: newHeat,
            heatPct: (newHeat / totalEq) * 100,
            heldThemes: newThemes,
          }});
          const postAdj = evalPortfolioAdjustment(c.item, c.sc, postMetrics);
          if (postAdj.blocked || postAdj.pfRank !== "S") continue;
          const postSz = calcRecommendedSize(c.item, c.sc, postMetrics);
          const canBuyAfter = c.item.currency === "USD" ? (postSz.shares >= 1) : (postSz.shares >= 100 || postSz.kabuMini >= 1);
          if (!canBuyAfter) continue;

          usedIds.add(v.sellPos.id);
          usedBuys.add(c.item.code);
          proposals.push({{
            horizon: hz,
            sellPos: v.sellPos,
            sellRank: v.sellRank,
            sellScore: v.sellScore,
            buyItem: c.item,
            buySc: c.sc,
            scoreGap,
            postAdj,
            postSz,
          }});
          break;
        }}
        if (proposals.length >= 3) break;
      }}
      return proposals;
    }}

    function executeVirtualSwitch(posId, sellPrice, buyCode, buyShares, buyPrice, horizon) {{
      const buyItem = (DATA.signals || []).find(x => x.code === buyCode);
      if (!buyItem) return;
      const pf = loadPortfolio();
      const idx = pf.positions.findIndex(p => p.id === posId);
      if (idx < 0) return;
      const sellPos = pf.positions[idx];
      const fxSell = sellPos.currency === "USD" ? getUsdJpyRate() : 1.0;
      const pnlJpy = (Number(sellPrice) - Number(sellPos.entry_price)) * Number(sellPos.shares) * fxSell;
      const pnlPct = sellPos.entry_price > 0 ? ((Number(sellPrice) / Number(sellPos.entry_price) - 1) * 100) : 0;
      const asOf = (DATA.meta && DATA.meta.as_of_date) || "";
      pf.closed_trades.unshift({{
        id: sellPos.id,
        code: sellPos.code,
        name: sellPos.name,
        currency: sellPos.currency,
        horizon: sellPos.horizon,
        shares: sellPos.shares,
        entry_date: sellPos.entry_date,
        entry_price: sellPos.entry_price,
        exit_date: asOf,
        exit_price: Number(sellPrice),
        pnl_jpy: Math.round(pnlJpy),
        pnl_pct: Number(pnlPct.toFixed(2)),
        reason: `入替売却→${{buyCode}}`,
      }});
      pf.positions.splice(idx, 1);

      const hz = horizon || state.horizon || "short";
      const sc = buyItem[hz] || buyItem.short || buyItem.mid;
      pf.positions.push({{
        id: "p_" + Date.now() + "_" + Math.floor(Math.random() * 1000),
        code: buyItem.code,
        name: buyItem.name,
        currency: buyItem.currency || "JPY",
        horizon: hz,
        shares: Math.round(buyShares),
        entry_price: Number(buyPrice),
        entry_date: asOf,
        tp_price: sc ? Number(sc.tp_price) : 0,
        sl_price: sc ? Number(sc.sl_price) : 0,
        style_tag: sc ? sc.style_tag : "",
        themes: buyItem.themes || [],
        breakeven_locked: false,
      }});
      savePortfolio(pf);
      renderPortfolioTab();
      renderSignalsTab();
      if (state.selectedCode === sellPos.code || state.selectedCode === buyCode) {{
        openDetail(state.selectedCode);
      }}
    }}

    function evalPortfolioAdjustment(item, sc, pfM) {{
      const s = pfM.settings;
      const reg = Number((DATA.meta && DATA.meta.regime && DATA.meta.regime.regime_bonus) || 0);
      const order = {{ S: 3, A: 2, B: 1, C: 0 }};
      const baseAdjScore = Number(sc.adjusted_score || 0);
      const baseAdjRank = sc.adjusted_rank || sc.base_rank || "C";
      let penalty = 0;
      let reasons = [];
      let blocked = false;
      let capRank = baseAdjRank;
      let brakeLevel = "none";

      if (s.use_brake) {{
        if (reg <= -2.0 && pfM.investedPct >= 30) {{
          penalty += 8;
          reasons.push(`地合い弱気×投資比率${{pfM.investedPct.toFixed(0)}}%: 新規リスク抑制(-8pt)`);
          brakeLevel = "warn";
        }} else if (reg <= 0.0 && pfM.investedPct >= 50) {{
          penalty += 6;
          reasons.push(`地合い中立以下×余力低下: キャッシュ温存(-6pt)`);
          brakeLevel = "warn";
        }} else if (pfM.investedPct >= 75) {{
          penalty += 5;
          reasons.push(`現金余力25%未満: 買付枠逼迫(-5pt)`);
          brakeLevel = "warn";
        }}

        if (pfM.heatPct >= Number(s.max_heat_pct)) {{
          penalty += 12;
          reasons.push(`総リスク上限(${{s.max_heat_pct}}%)到達: 新規見送り推奨(-12pt)`);
          blocked = true;
          brakeLevel = "block";
          if (order[capRank] > order.B) capRank = "B";
        }}

        const overlapTheme = (item.themes || []).find(th => pfM.heldThemes.has(th) && pfM.heldThemes.get(th) !== item.code);
        if (overlapTheme) {{
          penalty += 3;
          reasons.push(`同一テーマ「${{overlapTheme}}」保有中(-3pt)`);
          if (brakeLevel === "none") brakeLevel = "info";
        }}
      }}

      const pfScore = Math.max(0, Math.min(100, baseAdjScore - penalty));
      let pfRank = pfScore >= 78 ? "S" : pfScore >= 66 ? "A" : pfScore >= 52 ? "B" : "C";
      if (order[pfRank] > order[capRank]) pfRank = capRank;
      return {{ penalty, reasons, pfScore, pfRank, blocked, brakeLevel }};
    }}

    function calcRecommendedSize(item, sc, pfM) {{
      const s = pfM.settings;
      const fx = item.currency === "USD" ? pfM.fx : 1.0;
      const close = Number(item.close || 0);
      const sl = Number(sc.sl_price || 0);
      if (close <= 0) {{
        return {{ shares: 0, kabuMini: 0, defaultShares: 1, costJpy: 0, riskJpy: 0, riskPct: 0, label: "価格データなし" }};
      }}
      const riskPerShare = Math.max(close - sl, close * 0.005);
      const reg = Number((DATA.meta && DATA.meta.regime && DATA.meta.regime.regime_bonus) || 0);
      const regScale = (reg < 0 && s.use_brake) ? 0.7 : 1.0;
      const riskBudgetJpy = pfM.totalEquityJpy * (Number(s.risk_per_trade_pct) / 100) * regScale;
      const remHeatJpy = Math.max(0, pfM.totalEquityJpy * (Number(s.max_heat_pct) / 100) - pfM.currentHeatJpy);
      const effRiskJpy = Math.min(riskBudgetJpy, remHeatJpy);
      const maxSingleJpy = pfM.totalEquityJpy * (Number(s.max_single_pct) / 100);
      const effBudgetJpy = Math.min(maxSingleJpy, Math.max(0, pfM.cashJpy));

      if (effRiskJpy <= 0 || effBudgetJpy <= 0) {{
        return {{ shares: 0, kabuMini: 0, defaultShares: 1, costJpy: 0, riskJpy: 0, riskPct: 0, label: "⚠️ 余力または総リスク枠が上限のため新規0株推奨" }};
      }}

      const byRisk = effRiskJpy / (riskPerShare * fx);
      const byCash = effBudgetJpy / (close * fx);
      const rawShares = Math.floor(Math.min(byRisk, byCash));

      if (item.currency === "USD") {{
        const costJpy = rawShares * close * fx;
        const riskJpy = rawShares * riskPerShare * fx;
        const riskPct = (riskJpy / pfM.totalEquityJpy) * 100;
        const lbl = rawShares >= 1
          ? `推奨: ${{rawShares}}株 (約${{fmtJpy(costJpy)}} / SL時 -${{fmtJpy(riskJpy)}}=${{riskPct.toFixed(1)}}%)`
          : `余力・リスク枠不足（1株 約${{fmtJpy(close * fx)}}）`;
        return {{ shares: rawShares, kabuMini: rawShares, defaultShares: Math.max(1, rawShares), costJpy, riskJpy, riskPct, label: lbl }};
      }}

      const lotShares = Math.floor(rawShares / 100) * 100;
      if (lotShares >= 100) {{
        const costJpy = lotShares * close;
        const riskJpy = lotShares * riskPerShare;
        const riskPct = (riskJpy / pfM.totalEquityJpy) * 100;
        return {{
          shares: lotShares,
          kabuMini: rawShares,
          defaultShares: lotShares,
          costJpy,
          riskJpy,
          riskPct,
          label: `推奨: ${{lotShares}}株 (${{fmtJpy(costJpy)}} / SL時 -${{fmtJpy(riskJpy)}}=${{riskPct.toFixed(1)}}%)${{regScale < 1 ? " ※弱気0.7x抑制" : ""}}`,
        }};
      }}
      if (rawShares >= 1) {{
        const costJpy = rawShares * close;
        const riskJpy = rawShares * riskPerShare;
        const riskPct = (riskJpy / pfM.totalEquityJpy) * 100;
        return {{
          shares: 0,
          kabuMini: rawShares,
          defaultShares: rawShares,
          costJpy,
          riskJpy,
          riskPct,
          label: `単元超過（かぶミニ目安: ${{rawShares}}株 / 約${{fmtJpy(costJpy)}} / SL時 -${{fmtJpy(riskJpy)}}=${{riskPct.toFixed(1)}}%）`,
        }};
      }}
      return {{ shares: 0, kabuMini: 0, defaultShares: 1, costJpy: 0, riskJpy: 0, riskPct: 0, label: "予算・リスク枠に対して株価が高め（見送り推奨）" }};
    }}

    function getSignalActionTag(item, sc, pfM) {{
      if (!item || !sc) return {{ type: "WAIT", severity: -1, label: "", cls: "", cardBorder: "", adj: null, sz: null, pos: null }};
      const heldList = (pfM.positions || []).filter(p => p.code === item.code);
      if (heldList.length) {{
        const pos = [...heldList].sort((a, b) => b.sellAlert.severity - a.sellAlert.severity)[0];
        const code = pos.sellAlert.code;
        if (code === "SL_HIT") {{
          return {{ type: "SELL", severity: 5, label: "🚨 損切撤退", cls: "bg-red-500/15 text-[var(--error)] border border-red-500/40 font-bold", cardBorder: "border-red-500/50", adj: null, sz: null, pos }};
        }}
        if (code === "TP_HIT") {{
          return {{ type: "SELL", severity: 4, label: "🎯 利確売り", cls: "bg-emerald-500/15 text-[var(--success)] border border-emerald-500/40 font-bold", cardBorder: "border-emerald-500/50", adj: null, sz: null, pos }};
        }}
        if (code === "BE_LOCK") {{
          return {{ type: "SELL", severity: 3, label: "🔒 SL建値引上げ", cls: "bg-amber-500/15 text-amber-600 dark:text-amber-400 border border-amber-500/40 font-bold", cardBorder: "border-amber-500/50", adj: null, sz: null, pos }};
        }}
        if (code === "CHART_WARN") {{
          return {{ type: "SELL", severity: 2, label: "⚠️ 売り検討", cls: "bg-orange-500/15 text-orange-600 dark:text-orange-400 border border-orange-500/40 font-bold", cardBorder: "border-orange-500/50", adj: null, sz: null, pos }};
        }}
        if (code === "TIME_EXIT") {{
          return {{ type: "SELL", severity: 1, label: "⏱️ 期限見直し", cls: "bg-[var(--secondary)] text-[var(--foreground)] border border-[var(--border)] font-semibold", cardBorder: "", adj: null, sz: null, pos }};
        }}
        return {{ type: "HOLD", severity: 0, label: "💼 保有中", cls: "bg-indigo-500/15 text-indigo-600 dark:text-indigo-400 font-semibold", cardBorder: "", adj: null, sz: null, pos }};
      }}

      const adj = evalPortfolioAdjustment(item, sc, pfM);
      const sz = calcRecommendedSize(item, sc, pfM);
      const canBuy = item.currency === "USD" ? (sz.shares >= 1) : (sz.shares >= 100 || sz.kabuMini >= 1);
      if (adj.blocked) {{
        return {{ type: "BLOCKED", severity: -1, label: "🛑 枠上限見送り", cls: "bg-red-500/15 text-[var(--error)] border border-red-500/30 font-semibold", cardBorder: "", adj, sz, pos: null }};
      }}
      if (["S", "A"].includes(adj.pfRank) && canBuy) {{
        const sizeTxt = item.currency === "USD" ? `${{sz.shares}}株` : (sz.shares >= 100 ? `${{sz.shares}}株` : `ミニ${{sz.kabuMini}}株`);
        return {{ type: "BUY", severity: 0, label: `🟢 買い推奨 (${{sizeTxt}})`, cls: "bg-emerald-500/15 text-[var(--success)] border border-emerald-500/40 font-bold", cardBorder: "", adj, sz, pos: null }};
      }}
      return {{ type: "WAIT", severity: -1, label: "", cls: "", cardBorder: "", adj, sz, pos: null }};
    }}

    const PF_NOTIFIED_KEY = "jp_stock_scorer_pf_notified_v1";

    function updateBrowserNotifyBtn() {{
      const btn = document.getElementById("pf-notify-btn");
      if (!btn) return;
      if (typeof Notification === "undefined") {{
        btn.textContent = "🔔 通知非対応";
        btn.disabled = true;
        btn.className = "px-2.5 py-1 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-xs font-medium opacity-50";
        return;
      }}
      if (Notification.permission === "granted") {{
        btn.textContent = "🔔 ブラウザ通知ON";
        btn.className = "px-2.5 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-[var(--success)] text-xs font-bold";
      }} else if (Notification.permission === "denied") {{
        btn.textContent = "🔕 通知ブロック中";
        btn.className = "px-2.5 py-1 rounded-lg bg-red-500/10 border border-red-500/30 text-[var(--error)] text-xs font-medium";
      }} else {{
        btn.textContent = "🔔 ブラウザ通知";
        btn.className = "px-2.5 py-1 rounded-lg bg-[var(--secondary)] border border-[var(--border)] text-xs font-medium";
      }}
    }}

    function maybeFireBrowserSellNotification(pfM, fromUserClick, switches) {{
      if (typeof Notification === "undefined" || Notification.permission !== "granted") return;
      const urgent = (pfM.positions || []).filter(p => p.sellAlert.severity >= 2).sort((a, b) => b.sellAlert.severity - a.sellAlert.severity);
      const swList = Array.isArray(switches) ? switches : [];
      if (!urgent.length && !swList.length) return;
      const asOf = (DATA.meta && DATA.meta.as_of_date) || "latest";
      const sig = `${{asOf}}_${{urgent.map(p => p.code + ":" + p.sellAlert.code).join(",")}}_sw:${{swList.map(s => s.sellPos.code + ">" + s.buyItem.code).join(",")}}`;
      if (!fromUserClick) {{
        try {{
          if (window.localStorage.getItem(PF_NOTIFIED_KEY) === sig) return;
        }} catch (e) {{}}
      }}
      try {{
        const parts = [];
        if (urgent.length) parts.push(...urgent.slice(0, 2).map(p => `${{p.code}} ${{p.name}}: ${{p.sellAlert.badge}}`));
        if (swList.length) parts.push(...swList.slice(0, 2).map(s => `入替: ${{s.sellPos.code}}→${{s.buyItem.code}}`));
        const title = (urgent.length && swList.length)
          ? `仮想PF 売り${{urgent.length}}件 / 入替${{swList.length}}件`
          : urgent.length
            ? `仮想PF 売り・SL調整アラート (${{urgent.length}}件)`
            : `仮想PF 銘柄入替提案 (${{swList.length}}件)`;
        new Notification(title, {{ body: parts.join(" / ") }});
        window.localStorage.setItem(PF_NOTIFIED_KEY, sig);
      }} catch (e) {{}}
    }}

    function renderGlobalPfAlert(pfM, switches) {{
      const bar = document.getElementById("pf-global-alert");
      if (!bar) return;
      const swList = Array.isArray(switches) ? switches : [];
      const sellAlerts = (pfM.positions || []).filter(p => p.sellAlert.severity >= 1).sort((a, b) => b.sellAlert.severity - a.sellAlert.severity);
      let buyCount = 0;
      (DATA.signals || []).forEach(item => {{
        const sc = item[state.horizon];
        if (!sc || pfM.heldCodes.has(item.code)) return;
        if (getSignalActionTag(item, sc, pfM).type === "BUY") buyCount += 1;
      }});

      if (sellAlerts.length > 0) {{
        const isUrgent = pfM.urgentCount > 0;
        const barCls = isUrgent
          ? "rounded-xl border border-red-500/40 bg-red-500/10 px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2 shadow-sm"
          : "rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2 shadow-sm";
        const snippet = sellAlerts.slice(0, 3).map(p => {{
          const tag = p.sellAlert.code === "SL_HIT" ? "🚨損切撤退"
            : p.sellAlert.code === "TP_HIT" ? "🎯利確売り"
            : p.sellAlert.code === "BE_LOCK" ? "🔒建値引上げ"
            : p.sellAlert.code === "CHART_WARN" ? "⚠️売り検討"
            : "⏱️期限見直し";
          return `${{esc(p.code)}} ${{esc(p.name)}} [${{tag}}]`;
        }}).join(" ／ ");
        const swPart = swList.length > 0 ? ` ｜ <span class="text-indigo-600 dark:text-indigo-400 font-bold">🔄 入替提案 ${{swList.length}}件</span>` : "";
        bar.className = barCls;
        bar.innerHTML = `
          <div class="flex items-center gap-1.5 flex-wrap min-w-0">
            <span class="font-bold ${{isUrgent ? "text-[var(--error)]" : "text-amber-600 dark:text-amber-400"}}">🔔 仮想PFアラート：🔴 売り/SL調整 ${{sellAlerts.length}}件</span>
            <span class="text-[var(--foreground)] truncate">（${{snippet}}）</span>${{swPart}}
            <span class="text-[var(--muted-foreground)]">｜ 🟢 買い推奨 ${{buyCount}}件</span>
          </div>
          <div class="flex items-center gap-1.5 shrink-0">
            <button type="button" onclick="state.tab='signals'; state.filter='PF_SELL'; renderTabs(); renderSignalsTab();" class="px-2 py-1 rounded-lg bg-[var(--error)] text-white text-[11px] font-bold">🔴 売りタグ一覧</button>
            <button type="button" onclick="state.tab='portfolio'; renderTabs();" class="px-2 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] text-[11px] font-bold">💼 仮想PFで確認 ▸</button>
          </div>
        `;
        return;
      }}
      if (swList.length > 0) {{
        const s0 = swList[0];
        bar.className = "rounded-xl border border-indigo-500/40 bg-indigo-500/10 px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2 shadow-sm";
        bar.innerHTML = `
          <div class="flex items-center gap-1.5 flex-wrap min-w-0">
            <span class="font-bold text-indigo-600 dark:text-indigo-400">🔔 仮想PFアラート：🔄 銘柄入替提案 ${{swList.length}}件</span>
            <span class="text-[var(--foreground)] truncate">（売:${{esc(s0.sellPos.code)}} → 買:${{esc(s0.buyItem.code)}} / 差+${{s0.scoreGap.toFixed(0)}}pt）</span>
          </div>
          <div class="flex items-center gap-1.5 shrink-0">
            <button type="button" onclick="state.tab='portfolio'; renderTabs();" class="px-2 py-1 rounded-lg bg-indigo-600 text-white text-[11px] font-bold">💼 仮想PFで確認 ▸</button>
          </div>
        `;
        return;
      }}
      if ((pfM.positions || []).length > 0) {{
        bar.className = "rounded-xl border border-[var(--border)] bg-[var(--secondary)] px-3 py-2 text-xs flex flex-wrap items-center justify-between gap-2 shadow-sm";
        bar.innerHTML = `
          <div class="flex items-center gap-1.5 flex-wrap">
            <span class="font-semibold">💼 仮想PF監視中（保有${{pfM.positions.length}}銘柄・売りアラートなし ｜ 🟢 買い推奨 ${{buyCount}}件）</span>
          </div>
          <div class="flex items-center gap-1.5 shrink-0">
            <button type="button" onclick="state.tab='signals'; state.filter='PF_BUY'; renderTabs(); renderSignalsTab();" class="px-2 py-1 rounded-lg bg-emerald-500/15 border border-emerald-500/40 text-[var(--success)] text-[11px] font-bold">🟢 買い候補</button>
            <button type="button" onclick="state.tab='portfolio'; renderTabs();" class="px-2 py-1 rounded-lg bg-[var(--card)] border border-[var(--border)] text-[11px] font-medium">詳細 ▸</button>
          </div>
        `;
        return;
      }}
      bar.className = "hidden";
      bar.innerHTML = "";
    }}

    function recordVirtualBuy(code, shares, price, horizon) {{
      const item = (DATA.signals || []).find(x => x.code === code);
      if (!item) return;
      const sc = item[horizon] || item.short || item.mid;
      const pf = loadPortfolio();
      const pos = {{
        id: "p_" + Date.now() + "_" + Math.floor(Math.random() * 1000),
        code: item.code,
        name: item.name,
        currency: item.currency || "JPY",
        horizon: horizon || "short",
        shares: Math.round(shares),
        entry_price: Number(price),
        entry_date: (DATA.meta && DATA.meta.as_of_date) || "",
        tp_price: sc ? Number(sc.tp_price) : 0,
        sl_price: sc ? Number(sc.sl_price) : 0,
        style_tag: sc ? sc.style_tag : "",
        themes: item.themes || [],
        breakeven_locked: false,
      }};
      pf.positions.push(pos);
      savePortfolio(pf);
      renderPortfolioTab();
      renderSignalsTab();
      if (state.selectedCode === code) openDetail(code);
    }}

    function recordVirtualSell(posId, exitPrice, reason) {{
      const pf = loadPortfolio();
      const idx = pf.positions.findIndex(p => p.id === posId);
      if (idx < 0) return;
      const pos = pf.positions[idx];
      const fx = pos.currency === "USD" ? getUsdJpyRate() : 1.0;
      const pnlJpy = (Number(exitPrice) - Number(pos.entry_price)) * Number(pos.shares) * fx;
      const pnlPct = pos.entry_price > 0 ? ((Number(exitPrice) / Number(pos.entry_price) - 1) * 100) : 0;
      pf.closed_trades.unshift({{
        id: pos.id,
        code: pos.code,
        name: pos.name,
        currency: pos.currency,
        horizon: pos.horizon,
        shares: pos.shares,
        entry_date: pos.entry_date,
        entry_price: pos.entry_price,
        exit_date: (DATA.meta && DATA.meta.as_of_date) || "",
        exit_price: Number(exitPrice),
        pnl_jpy: Math.round(pnlJpy),
        pnl_pct: Number(pnlPct.toFixed(2)),
        reason: reason || "手動決済",
      }});
      pf.positions.splice(idx, 1);
      savePortfolio(pf);
      renderPortfolioTab();
      renderSignalsTab();
      if (state.selectedCode === pos.code) openDetail(pos.code);
    }}

    function applyBreakevenLock(posId) {{
      const pf = loadPortfolio();
      const pos = pf.positions.find(p => p.id === posId);
      if (!pos) return;
      pos.sl_price = pos.currency === "USD"
        ? Math.round(pos.entry_price * 1.002 * 100) / 100
        : Math.round(pos.entry_price * 1.002 * 10) / 10;
      pos.breakeven_locked = true;
      savePortfolio(pf);
      renderPortfolioTab();
      renderSignalsTab();
      if (state.selectedCode === pos.code) openDetail(pos.code);
    }}

    function deleteVirtualPosition(posId) {{
      const pf = loadPortfolio();
      const target = pf.positions.find(p => p.id === posId);
      pf.positions = pf.positions.filter(p => p.id !== posId);
      savePortfolio(pf);
      renderPortfolioTab();
      renderSignalsTab();
      if (target && state.selectedCode === target.code) openDetail(target.code);
    }}

    function updateQuickBuyPreview() {{
      const sel = document.getElementById("pf-quick-code");
      const shEl = document.getElementById("pf-quick-shares");
      const pxEl = document.getElementById("pf-quick-price");
      const noteEl = document.getElementById("pf-quick-note");
      if (!sel || !sel.value) return;
      const item = (DATA.signals || []).find(x => x.code === sel.value);
      if (!item) return;
      const sc = item[state.horizon] || item.short || item.mid;
      const pfM = computePortfolioMetrics(loadPortfolio());
      const sz = calcRecommendedSize(item, sc, pfM);
      if (shEl) shEl.value = sz.defaultShares;
      if (pxEl) pxEl.value = item.close;
      if (noteEl) noteEl.textContent = sz.label;
    }}

    function renderPortfolioTab() {{
      const pf = loadPortfolio();
      const pfM = computePortfolioMetrics(pf);
      const isShort = state.horizon === "short";
      const sBtn = document.getElementById("pfhz-short");
      const mBtn = document.getElementById("pfhz-mid");
      if (sBtn) sBtn.className = `pfhz-btn px-2.5 py-1 rounded-md text-xs font-bold ${{isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;
      if (mBtn) mBtn.className = `pfhz-btn px-2.5 py-1 rounded-md text-xs font-bold ${{!isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;

      // Update urgent badge on nav tab + top alert bar + browser notification
      const switches = findSwitchProposals(pfM, state.horizon);
      const badgeTotal = pfM.urgentCount + switches.length;
      const tabBadge = document.getElementById("pf-tab-badge");
      if (tabBadge) {{
        if (badgeTotal > 0) {{
          tabBadge.textContent = String(badgeTotal);
          tabBadge.classList.remove("hidden");
        }} else {{
          tabBadge.classList.add("hidden");
        }}
      }}
      renderGlobalPfAlert(pfM, switches);
      updateBrowserNotifyBtn();
      maybeFireBrowserSellNotification(pfM, false, switches);

      // Populate settings inputs
      const scMap = {{
        "pf-set-capital": pfM.settings.initial_capital,
        "pf-set-risk": pfM.settings.risk_per_trade_pct,
        "pf-set-maxpos": pfM.settings.max_single_pct,
        "pf-set-maxheat": pfM.settings.max_heat_pct,
      }};
      Object.entries(scMap).forEach(([id, v]) => {{
        const el = document.getElementById(id);
        if (el && document.activeElement !== el) el.value = v;
      }});
      const brkEl = document.getElementById("pf-set-brake");
      if (brkEl) brkEl.checked = Boolean(pfM.settings.use_brake);

      // Summary KPI Grid
      const sg = document.getElementById("pf-summary-grid");
      if (sg) {{
        sg.innerHTML = `
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">総資産評価額</div>
            <div class="text-sm font-extrabold">${{fmtJpy(pfM.totalEquityJpy)}}</div>
          </div>
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">現金残高 (比率)</div>
            <div class="text-sm font-bold">${{fmtJpy(pfM.cashJpy)}} <span class="text-[11px] text-[var(--muted-foreground)]">(${{pfM.cashPct.toFixed(0)}}%)</span></div>
          </div>
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">投資中金額 (比率)</div>
            <div class="text-sm font-bold">${{fmtJpy(pfM.investedMarketJpy)}} <span class="text-[11px] text-[var(--muted-foreground)]">(${{pfM.investedPct.toFixed(0)}}%)</span></div>
          </div>
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">評価損益 (含み)</div>
            <div class="text-sm font-bold ${{pctClass(pfM.unrealizedPnlJpy)}}">${{pfM.unrealizedPnlJpy >= 0 ? "+" : ""}}${{fmtJpy(pfM.unrealizedPnlJpy)}}</div>
          </div>
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">実現損益 (累計)</div>
            <div class="text-sm font-bold ${{pctClass(pfM.realizedPnlJpy)}}">${{pfM.realizedPnlJpy >= 0 ? "+" : ""}}${{fmtJpy(pfM.realizedPnlJpy)}}</div>
          </div>
          <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
            <div class="text-[11px] text-[var(--muted-foreground)]">総SLリスク (Heat)</div>
            <div class="text-sm font-bold ${{pfM.heatPct >= pfM.settings.max_heat_pct ? "text-[var(--error)]" : ""}}">${{pfM.heatPct.toFixed(1)}}% <span class="text-[11px] text-[var(--muted-foreground)]">/ ${{pfM.settings.max_heat_pct}}%</span></div>
          </div>
        `;
      }}

      // Brake status banner
      const bb = document.getElementById("pf-brake-banner");
      if (bb) {{
        const reg = Number((DATA.meta && DATA.meta.regime && DATA.meta.regime.regime_bonus) || 0);
        const regLbl = (DATA.meta && DATA.meta.regime && DATA.meta.regime.regime_label) || "中立";
        let msg = "";
        let cls = "";
        if (!pfM.settings.use_brake) {{
          cls = "bg-[var(--secondary)] border-[var(--border)] text-[var(--muted-foreground)]";
          msg = "残高×地合いブレーキはOFFです（客観スコア・ランクのみで表示中）。";
        }} else if (pfM.heatPct >= pfM.settings.max_heat_pct) {{
          cls = "bg-red-500/10 border-red-500/40 text-[var(--error)] font-semibold";
          msg = `🛑 総リスク上限到達（Heat ${{pfM.heatPct.toFixed(1)}}% ≥ ${{pfM.settings.max_heat_pct}}%）：新規買いは-12pt＆見送り推奨です。`;
        }} else if (reg <= -2.0 && pfM.investedPct >= 30) {{
          cls = "bg-amber-500/10 border-amber-500/40 text-amber-600 dark:text-amber-400 font-semibold";
          msg = `⚠️ 地合い警戒（${{regLbl}} ${{reg.toFixed(1)}}pt）× 投資比率${{pfM.investedPct.toFixed(0)}}%：新規買いは-8pt ＆ 許容リスク0.7倍に自動抑制中。`;
        }} else if (reg <= 0.0 && pfM.investedPct >= 50) {{
          cls = "bg-amber-500/10 border-amber-500/40 text-amber-600 dark:text-amber-400 font-semibold";
          msg = `⚠️ 地合い中立以下 × 余力低下（投資比率${{pfM.investedPct.toFixed(0)}}%）：新規買いは-6pt（キャッシュ温存優先）。`;
        }} else if (pfM.investedPct >= 75) {{
          cls = "bg-amber-500/10 border-amber-500/40 text-amber-600 dark:text-amber-400 font-semibold";
          msg = `⚠️ 現金余力25%未満（投資比率${{pfM.investedPct.toFixed(0)}}%）：新規買いは-5pt。`;
        }} else {{
          cls = "bg-emerald-500/10 border-emerald-500/30 text-[var(--success)] font-medium";
          msg = `✅ 資金管理ブレーキ良好（地合い: ${{regLbl}} / 余力 ${{pfM.cashPct.toFixed(0)}}% / 総リスク ${{pfM.heatPct.toFixed(1)}}%）。規定サイズでのエントリー可能。`;
        }}
        bb.className = `p-2.5 rounded-lg border text-xs leading-snug ${{cls}}`;
        bb.textContent = msg;
      }}

      // 0) Algorithmic Switching Proposals (案1)
      const swCard = document.getElementById("pf-switch-card");
      const swCntEl = document.getElementById("pf-switch-count");
      const swListEl = document.getElementById("pf-switch-actions");
      if (swCard && swListEl) {{
        if (swCntEl) swCntEl.textContent = `${{switches.length}}件`;
        if (!switches.length) {{
          swCard.classList.add("hidden");
          swListEl.innerHTML = "";
        }} else {{
          swCard.classList.remove("hidden");
          swListEl.innerHTML = switches.map(s => `
            <div class="p-2.5 rounded-lg border border-indigo-500/35 bg-indigo-500/10 space-y-1.5">
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div class="font-bold flex items-center gap-1 flex-wrap">
                  <span class="px-1.5 py-0.5 rounded bg-[var(--error)]/15 text-[var(--error)] text-[11px]">売</span>
                  <button type="button" onclick="openDetail('${{s.sellPos.code}}')" class="underline hover:text-[var(--primary)]">${{esc(s.sellPos.code)}} ${{esc(s.sellPos.name)}}</button>
                  <span class="text-[11px] font-normal text-[var(--muted-foreground)]">(保有${{s.sellPos.bizDaysHeld}}営業日 / 実践${{s.sellRank}} ${{s.sellScore.toFixed(0)}}点 / <span class="${{pctClass(s.sellPos.pnlPct)}}">${{fmtPct(s.sellPos.pnlPct)}}</span>)</span>
                </div>
                <span class="text-xs font-extrabold text-indigo-600 dark:text-indigo-400">差 +${{s.scoreGap.toFixed(0)}}pt</span>
              </div>
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div class="font-bold flex items-center gap-1 flex-wrap">
                  <span class="px-1.5 py-0.5 rounded bg-emerald-500/15 text-[var(--success)] text-[11px]">買</span>
                  <button type="button" onclick="openDetail('${{s.buyItem.code}}')" class="underline hover:text-[var(--primary)]">${{s.buyItem.is_watchlist ? "★" : ""}}${{esc(s.buyItem.code)}} ${{esc(s.buyItem.name)}}</button>
                  <span class="text-[11px] font-normal text-[var(--muted-foreground)]">(実践S ${{Number(s.buySc.adjusted_score).toFixed(0)}}点 / RR 1:${{Number(s.buySc.risk_reward_ratio).toFixed(2)}})</span>
                </div>
                <button type="button" onclick="executeVirtualSwitch('${{s.sellPos.id}}', ${{s.sellPos.curPx}}, '${{s.buyItem.code}}', ${{s.postSz.defaultShares}}, ${{s.buyItem.close}}, '${{s.horizon}}')" class="px-2.5 py-1 rounded bg-indigo-600 text-white text-[11px] font-bold hover:opacity-90">🔄 仮想入替を実行（売→買）</button>
              </div>
              <div class="text-[11px] text-[var(--foreground)]">入替後の推奨サイズ：${{esc(s.postSz.label)}}</div>
            </div>
          `).join("");
        }}
      }}

      // 1) Recommended SELL / SL Actions
      const sellCountEl = document.getElementById("pf-sell-count");
      if (sellCountEl) sellCountEl.textContent = `${{pfM.positions.length}}件保有（要対応 ${{pfM.urgentCount}}件）`;
      const sellEl = document.getElementById("pf-sell-actions");
      if (sellEl) {{
        if (!pfM.positions.length) {{
          sellEl.innerHTML = `<div class="p-3 rounded-lg bg-[var(--secondary)] text-[var(--muted-foreground)] text-center">まだ仮想保有銘柄がありません。右の新規買い候補や銘柄詳細モーダルから「＋仮想買い」で追加できます。</div>`;
        }} else {{
          const sortedPos = [...pfM.positions].sort((a, b) => b.sellAlert.severity - a.sellAlert.severity);
          sellEl.innerHTML = sortedPos.map(pos => `
            <div class="p-2.5 rounded-lg border ${{pos.sellAlert.cls}} space-y-1.5">
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div class="font-bold">
                  <button type="button" onclick="openDetail('${{pos.code}}')" class="underline hover:text-[var(--primary)]">${{esc(pos.code)}} ${{esc(pos.name)}}</button>
                  <span class="text-[11px] font-normal ml-1">${{pos.shares}}株 / ${{pos.horizon === "mid" ? "中期" : "短期"}}</span>
                </div>
                <span class="font-bold tabular-nums ${{pctClass(pos.pnlPct)}}">${{pos.pnlJpy >= 0 ? "+" : ""}}${{fmtJpy(pos.pnlJpy)}} (${{fmtPct(pos.pnlPct)}})</span>
              </div>
              <div class="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                <span class="font-bold">${{esc(pos.sellAlert.badge)}}</span>
                <span class="text-[var(--muted-foreground)]">${{esc(pos.sellAlert.note)}}</span>
              </div>
              <div class="flex items-center gap-1.5 flex-wrap pt-0.5">
                ${{pos.sellAlert.code === "BE_LOCK" ? `<button type="button" onclick="applyBreakevenLock('${{pos.id}}')" class="px-2 py-1 rounded bg-[var(--warning)] text-white text-[11px] font-bold">SLを建値へ更新</button>` : ""}}
                ${{pos.sellAlert.severity >= 2 ? `<button type="button" onclick="recordVirtualSell('${{pos.id}}', ${{pos.curPx}}, '${{esc(pos.sellAlert.code)}}')" class="px-2 py-1 rounded bg-[var(--error)] text-white text-[11px] font-bold">現在値で仮想決済 (${{fmtPrice(pos.curPx, pos.currency)}})</button>` : ""}}
              </div>
            </div>
          `).join("");
        }}
      }}

      // 2) Recommended BUY TOP5 (non-held)
      const buyEl = document.getElementById("pf-buy-actions");
      if (buyEl) {{
        const cands = (DATA.signals || [])
          .filter(item => !pfM.heldCodes.has(item.code) && item[state.horizon])
          .map(item => {{
            const sc = item[state.horizon];
            const adj = evalPortfolioAdjustment(item, sc, pfM);
            const sz = calcRecommendedSize(item, sc, pfM);
            return {{ item, sc, adj, sz }};
          }})
          .filter(c => ["S", "A"].includes(c.sc.adjusted_rank) || c.adj.pfScore >= 70)
          .sort((a, b) => b.adj.pfScore - a.adj.pfScore)
          .slice(0, 5);

        if (!cands.length) {{
          buyEl.innerHTML = `<div class="p-3 rounded-lg bg-[var(--secondary)] text-[var(--muted-foreground)] text-center">現在、S/A水準の新規買い候補がありません。キャッシュ温存を推奨します。</div>`;
        }} else {{
          buyEl.innerHTML = cands.map(c => {{
            const rkCls = RANK_STYLE[c.adj.pfRank] || RANK_STYLE.C;
            const penStr = c.adj.penalty > 0 ? `<span class="text-[var(--error)] font-bold">PF-${{c.adj.penalty}}pt</span>` : `<span class="text-[var(--success)] font-medium">ブレーキなし</span>`;
            return `
              <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5">
                <div class="flex items-center justify-between gap-2">
                  <div class="min-w-0">
                    <button type="button" onclick="openDetail('${{c.item.code}}')" class="font-bold underline hover:text-[var(--primary)] truncate">${{c.item.is_watchlist ? "★" : ""}}${{esc(c.item.code)}} ${{esc(c.item.name)}}</button>
                    <div class="text-[11px] text-[var(--muted-foreground)]">${{esc(c.sc.style_label)}} ｜ RR 1:${{c.sc.risk_reward_ratio.toFixed(2)}} ｜ ${{penStr}}</div>
                  </div>
                  <div class="flex items-center gap-1.5 shrink-0 tabular-nums">
                    <div class="text-right text-[11px]">
                      <div class="text-[var(--muted-foreground)]">客観 ${{c.sc.adjusted_score.toFixed(0)}}</div>
                      <div class="font-bold">PF ${{c.adj.pfScore.toFixed(0)}}点</div>
                    </div>
                    <div class="w-8 h-8 rounded-lg border flex items-center justify-center font-extrabold text-sm ${{rkCls}}">${{c.adj.pfRank}}</div>
                  </div>
                </div>
                <div class="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                  <span class="font-semibold">${{esc(c.sz.label)}}</span>
                  <button type="button" ${{c.adj.blocked || c.sz.defaultShares < 1 ? "disabled" : ""}} onclick="recordVirtualBuy('${{c.item.code}}', ${{c.sz.defaultShares}}, ${{c.item.close}}, state.horizon)" class="px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] font-bold disabled:opacity-40">＋仮想買い (${{c.sz.defaultShares}}株)</button>
                </div>
                ${{c.adj.reasons.length ? `<div class="text-[11px] text-[var(--error)]">${{esc(c.adj.reasons.join(" ／ "))}}</div>` : ""}}
              </div>
            `;
          }}).join("");
        }}
      }}

      // Populate Quick Buy dropdown (preserve selection)
      const qSel = document.getElementById("pf-quick-code");
      if (qSel) {{
        const prevVal = qSel.value;
        const sortedSigs = [...(DATA.signals || [])].sort((a, b) => (b.is_watchlist ? 1 : 0) - (a.is_watchlist ? 1 : 0));
        qSel.innerHTML = sortedSigs.map(x => `<option value="${{esc(x.code)}}">${{x.is_watchlist ? "★" : ""}}${{esc(x.code)}} ${{esc(x.name)}} (${{fmtPrice(x.close, x.currency)}})</option>`).join("");
        if (prevVal && sortedSigs.some(x => x.code === prevVal)) qSel.value = prevVal;
        updateQuickBuyPreview();
      }}

      // 3) Open Positions list
      const posListEl = document.getElementById("pf-positions-list");
      if (posListEl) {{
        if (!pfM.positions.length) {{
          posListEl.innerHTML = `<div class="text-[var(--muted-foreground)] text-center py-2">保有ポジションはありません。</div>`;
        }} else {{
          posListEl.innerHTML = pfM.positions.map(pos => `
            <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] space-y-1.5 tabular-nums">
              <div class="flex items-center justify-between gap-2 flex-wrap">
                <div>
                  <button type="button" onclick="openDetail('${{pos.code}}')" class="font-bold underline hover:text-[var(--primary)]">${{esc(pos.code)}} ${{esc(pos.name)}}</button>
                  <span class="text-[11px] text-[var(--muted-foreground)] ml-1">${{pos.shares}}株 ｜ 買値 ${{fmtPrice(pos.entry_price, pos.currency)}} → 現在 ${{fmtPrice(pos.curPx, pos.currency)}} ｜ 保有${{pos.daysHeld}}日</span>
                </div>
                <div class="font-bold ${{pctClass(pos.pnlPct)}}">${{pos.pnlJpy >= 0 ? "+" : ""}}${{fmtJpy(pos.pnlJpy)}} (${{fmtPct(pos.pnlPct)}})</div>
              </div>
              <div class="flex items-center justify-between gap-2 flex-wrap text-[11px]">
                <span class="text-[var(--muted-foreground)]">TP ${{fmtPrice(pos.tp_price, pos.currency)}} ／ SL ${{fmtPrice(pos.sl_price, pos.currency)}}${{pos.breakeven_locked ? " (建値ロック済)" : ""}} ｜ SLリスク -${{fmtJpy(pos.heatJpy)}}</span>
                <div class="flex items-center gap-1.5">
                  <input id="pfsell-${{pos.id}}" type="number" step="any" value="${{pos.curPx}}" class="w-20 px-1.5 py-1 rounded bg-[var(--card)] border border-[var(--border)] text-[11px]" />
                  <button type="button" onclick="const v=Number(document.getElementById('pfsell-${{pos.id}}').value); if(v>0) recordVirtualSell('${{pos.id}}', v, '手動決済');" class="px-2 py-1 rounded bg-[var(--error)] text-white font-bold">仮想決済</button>
                  <button type="button" onclick="deleteVirtualPosition('${{pos.id}}')" class="px-1.5 py-1 rounded border border-[var(--border)] text-[var(--muted-foreground)]">削除</button>
                </div>
              </div>
            </div>
          `).join("");
        }}
      }}

      // 4) Closed Trades History
      const hStats = document.getElementById("pf-history-stats");
      const hList = document.getElementById("pf-history-list");
      const closed = pf.closed_trades || [];
      if (hStats) {{
        if (!closed.length) {{
          hStats.textContent = "決済履歴なし";
        }} else {{
          const wins = closed.filter(t => Number(t.pnl_jpy) > 0).length;
          const wr = (wins / closed.length) * 100;
          hStats.textContent = `${{closed.length}}件 ｜ 勝率 ${{wr.toFixed(0)}}% ｜ 累計 ${{pfM.realizedPnlJpy >= 0 ? "+" : ""}}${{fmtJpy(pfM.realizedPnlJpy)}}`;
        }}
      }}
      if (hList) {{
        if (!closed.length) {{
          hList.innerHTML = `<div class="text-[var(--muted-foreground)] text-center py-2">決済済みの仮想トレードはまだありません。</div>`;
        }} else {{
          hList.innerHTML = `
            <table class="w-full text-xs tabular-nums whitespace-nowrap">
              <thead>
                <tr class="border-b border-[var(--border)] text-[var(--muted-foreground)]">
                  <th class="py-1.5 pr-2 text-left">決済日</th>
                  <th class="py-1.5 px-2 text-left">銘柄</th>
                  <th class="py-1.5 px-2 text-right">株数</th>
                  <th class="py-1.5 px-2 text-right">買値→売値</th>
                  <th class="py-1.5 px-2 text-right">損益</th>
                  <th class="py-1.5 pl-2 text-left">理由</th>
                </tr>
              </thead>
              <tbody>
                ${{closed.slice(0, 30).map(t => `
                  <tr class="border-b border-[var(--border)]">
                    <td class="py-1.5 pr-2">${{esc(t.exit_date)}}</td>
                    <td class="py-1.5 px-2 font-medium">${{esc(t.code)}} ${{esc(t.name)}}</td>
                    <td class="py-1.5 px-2 text-right">${{t.shares}}</td>
                    <td class="py-1.5 px-2 text-right">${{t.entry_price}} → ${{t.exit_price}}</td>
                    <td class="py-1.5 px-2 text-right font-bold ${{pctClass(t.pnl_jpy)}}">${{t.pnl_jpy >= 0 ? "+" : ""}}${{fmtJpy(t.pnl_jpy)}} (${{fmtPct(t.pnl_pct)}})</td>
                    <td class="py-1.5 pl-2 text-[var(--muted-foreground)]">${{esc(t.reason)}}</td>
                  </tr>
                `).join("")}}
              </tbody>
            </table>
          `;
        }}
      }}
    }}

    function renderHeader() {{
      const m = DATA.meta;
      document.getElementById("mode-badge").textContent = m.run_mode === "EOD" ? "大引け確定便" : "場中/寄り前速報";
      document.getElementById("asof-sub").textContent =
        `基準日: ${{m.as_of_date}} ｜ 更新: ${{m.generated_at_jst}} ｜ 分析: ${{m.total_scored}}銘柄 (★お気に入り ${{m.watchlist_count}}件)`;

      const reg = m.regime || {{}};
      const rb = Number(reg.regime_bonus || 0);
      const rColor = rb >= 2 ? "text-[var(--success)]" : rb <= -2 ? "text-[var(--error)]" : "text-[var(--warning)]";
      const reasons = (reg.reasons || []).slice(0, 2).join("・") || "標準地合い";
      document.getElementById("regime-box").innerHTML = `
        <div class="text-xs">
          <div class="text-[var(--muted-foreground)]">日本株地合い</div>
          <div class="font-bold ${{rColor}} tabular-nums">${{reg.regime_label || "中立"}} (${{rb >= 0 ? "+" : ""}}${{rb.toFixed(1)}}pt)</div>
        </div>
        <div class="text-xs text-[var(--muted-foreground)] hidden sm:block border-l border-[var(--border)] pl-2">${{reasons}}</div>
      `;

      const strip = document.getElementById("macro-strip");
      strip.innerHTML = (DATA.macro || []).map(x => {{
        const cStr = x.close !== null ? Number(x.close).toLocaleString("ja-JP", {{ maximumFractionDigits: 2 }}) : "—";
        const r1 = x.ret_1d;
        return `
          <div class="shrink-0 px-2.5 py-1.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] min-w-[110px]">
            <div class="text-xs text-[var(--muted-foreground)] truncate">${{x.name}}</div>
            <div class="flex items-baseline justify-between gap-2 tabular-nums mt-0.5">
              <span class="text-xs font-bold">${{cStr}}</span>
              <span class="text-xs font-semibold ${{pctClass(r1)}}">${{fmtPct(r1)}}</span>
            </div>
          </div>
        `;
      }}).join("");
    }}

    function renderTabs() {{
      document.querySelectorAll(".tab-btn").forEach(btn => {{
        const active = btn.dataset.tab === state.tab;
        btn.className = `tab-btn flex-1 min-w-max px-3 py-2 rounded-lg text-xs sm:text-sm font-semibold transition-colors ${{
          active
            ? "bg-[var(--primary)] text-[var(--primary-foreground)] shadow-sm"
            : "text-[var(--muted-foreground)] hover:bg-[var(--secondary)]"
        }}`;
      }});
      document.querySelectorAll(".tab-panel").forEach(p => {{
        p.classList.toggle("hidden", p.id !== "tab-" + state.tab);
      }});
    }}

    function renderSignalsTab() {{
      const isShort = state.horizon === "short";
      document.getElementById("hz-short").className = `hz-btn px-3 py-1.5 rounded-md text-xs font-bold ${{isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;
      document.getElementById("hz-mid").className = `hz-btn px-3 py-1.5 rounded-md text-xs font-bold ${{!isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;

      document.querySelectorAll(".f-pill").forEach(btn => {{
        const active = btn.dataset.filter === state.filter;
        btn.className = `f-pill px-2.5 py-1.5 rounded-lg text-xs font-medium border shrink-0 transition-colors ${{
          active
            ? "bg-[var(--primary)] text-[var(--primary-foreground)] border-transparent"
            : "bg-[var(--secondary)] text-[var(--foreground)] border-[var(--border)]"
        }}`;
      }});

      const themeChip = document.getElementById("active-theme-chip");
      if (state.themeFilter) {{
        themeChip.classList.remove("hidden");
        themeChip.classList.add("flex");
        document.getElementById("active-theme-name").textContent = "テーマ: " + state.themeFilter;
      }} else {{
        themeChip.classList.add("hidden");
        themeChip.classList.remove("flex");
      }}

      const q = state.search.trim().toLowerCase();
      const pfMetrics = computePortfolioMetrics(loadPortfolio());
      const actionMap = new Map();
      (DATA.signals || []).forEach(item => {{
        const sc = item[state.horizon];
        if (!sc) return;
        actionMap.set(item.code, getSignalActionTag(item, sc, pfMetrics));
      }});

      const filtered = (DATA.signals || []).filter(item => {{
        const sc = item[state.horizon];
        if (!sc) return false;
        const act = actionMap.get(item.code);
        if (state.themeFilter && !(item.themes || []).includes(state.themeFilter)) return false;
        if (state.filter === "WATCHLIST" && !item.is_watchlist) return false;
        const activeRank = state.sortAdjusted ? (sc.adjusted_rank || sc.base_rank) : sc.base_rank;
        if (state.filter === "SA_ONLY" && !["S", "A"].includes(activeRank)) return false;
        if (state.filter === "PF_BUY" && (!act || act.type !== "BUY")) return false;
        if (state.filter === "PF_SELL" && (!act || act.type !== "SELL")) return false;
        if (["DIP_BUY", "REVERSAL", "BREAKOUT"].includes(state.filter) && sc.style_tag !== state.filter) return false;
        if (state.filter === "TAILWIND" && sc.option_bonus < 4.0) return false;
        if (q) {{
          const hay = `${{item.code}} ${{item.name}} ${{item.sector_name}} ${{(item.themes || []).join(" ")}}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }}
        return true;
      }});

      filtered.sort((a, b) => {{
        const sa = a[state.horizon];
        const sb = b[state.horizon];
        const aa = actionMap.get(a.code);
        const ab = actionMap.get(b.code);
        if (state.filter === "PF_SELL") {{
          const svA = aa ? aa.severity : 0;
          const svB = ab ? ab.severity : 0;
          if (svB !== svA) return svB - svA;
        }} else if (state.filter === "PF_BUY") {{
          const pfA = (aa && aa.adj) ? aa.adj.pfScore : 0;
          const pfB = (ab && ab.adj) ? ab.adj.pfScore : 0;
          if (pfB !== pfA) return pfB - pfA;
        }}
        const va = state.sortAdjusted ? sa.adjusted_score : sa.base_score;
        const vb = state.sortAdjusted ? sb.adjusted_score : sb.base_score;
        if (vb !== va) return vb - va;
        return (b.is_watchlist ? 1 : 0) - (a.is_watchlist ? 1 : 0);
      }});

      document.getElementById("signals-count").textContent = `${{filtered.length}}銘柄表示`;

      const listEl = document.getElementById("signals-list");
      if (!filtered.length) {{
        const emptyMsg = state.filter === "PF_SELL"
          ? "現在、保有銘柄に売り・SL調整アラートはありません。仮想保有の登録は「💼 仮想PF・推奨売買」タブまたは各銘柄詳細から行えます。"
          : state.filter === "PF_BUY"
            ? "現在、残高ブレーキ・1R資金管理ルールを通過した新規の買い推奨（PF実践S/A）はありません。"
            : "該当する銘柄がありません。フィルタ条件を緩めてお試しください。";
        listEl.innerHTML = `<div class="col-span-full bg-[var(--card)] border border-[var(--border)] rounded-xl p-6 text-center text-xs text-[var(--muted-foreground)]">${{emptyMsg}}</div>`;
        return;
      }}

      const switchList = findSwitchProposals(pfMetrics, state.horizon);
      const switchSellCodes = new Set(switchList.map(s => s.sellPos.code));
      const switchBuyCodes = new Set(switchList.map(s => s.buyItem.code));

      listEl.innerHTML = filtered.slice(0, 120).map(item => {{
        const sc = item[state.horizon];
        const activeRank = state.sortAdjusted ? (sc.adjusted_rank || sc.base_rank) : sc.base_rank;
        const rkCls = RANK_STYLE[activeRank] || RANK_STYLE.C;
        const optSign = sc.option_bonus >= 0 ? "+" : "";
        const optCls = sc.option_bonus >= 4 ? "text-[var(--success)]" : sc.option_bonus <= -2 ? "text-[var(--error)]" : "text-[var(--muted-foreground)]";
        const themeTags = (item.themes || []).slice(0, 2).map(t => `<span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)]">${{t}}</span>`).join("");
        const capBadge = (sc.adjusted_rank && sc.base_rank !== sc.adjusted_rank)
          ? `<span class="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-600 dark:text-amber-400 font-semibold">基本${{sc.base_rank}}→実践${{sc.adjusted_rank}}</span>`
          : "";
        const act = actionMap.get(item.code);
        const actionBadge = (act && act.label)
          ? `<span class="px-1.5 py-0.5 rounded ${{act.cls}}">${{esc(act.label)}}</span>`
          : "";
        const isUrgentSell = Boolean(act && act.pos && (act.pos.sellAlert.code === "SL_HIT" || act.pos.sellAlert.code === "TP_HIT"));
        const switchBadge = (switchSellCodes.has(item.code) && !isUrgentSell)
          ? `<span class="px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-400 border border-indigo-500/40 font-bold">🔄 入替売候補</span>`
          : switchBuyCodes.has(item.code)
            ? `<span class="px-1.5 py-0.5 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-400 border border-indigo-500/40 font-bold">🔄 入替買候補</span>`
            : "";
        const pfBrakeBadge = (act && !act.pos && act.adj && act.adj.penalty > 0 && !act.adj.blocked)
          ? `<span class="px-1.5 py-0.5 rounded bg-red-500/15 text-[var(--error)] font-semibold">PF補正 -${{act.adj.penalty}}pt</span>`
          : "";
        const sdBadges = buildSupplyDemandBadges(item);
        const boSub = classifyBreakoutSubBadge(item, sc);
        const boSubBadge = boSub
          ? `<span title="${{esc(boSub.tip)}}" class="px-1.5 py-0.5 rounded ${{boSub.cls}}">${{boSub.label}}</span>`
          : "";
        const cardBorder = (act && act.type === "SELL" && act.severity >= 2 && act.cardBorder)
          ? act.cardBorder
          : "border-[var(--border)]";
        const sellStrip = (act && act.type === "SELL" && act.pos)
          ? `<div class="px-2 py-1 rounded-lg border text-[11px] font-semibold ${{act.pos.sellAlert.cls}}">${{esc(act.pos.sellAlert.badge)}} — ${{esc(act.pos.sellAlert.note)}}（評価損益 ${{fmtPct(act.pos.pnlPct)}}）</div>`
          : "";

        return `
          <article onclick="openDetail('${{item.code}}')" class="cursor-pointer bg-[var(--card)] border ${{cardBorder}} hover:border-[var(--primary)] rounded-xl p-3 space-y-2 transition-colors shadow-sm">
            <div class="flex items-start justify-between gap-2">
              <div class="min-w-0">
                <div class="flex items-center gap-1.5 flex-wrap">
                  ${{item.is_watchlist ? '<span class="text-[var(--warning)] text-sm leading-none">★</span>' : ''}}
                  <span class="font-mono text-xs text-[var(--muted-foreground)]">${{item.code}}</span>
                  <span class="font-bold text-sm truncate">${{item.name}}</span>
                  <span class="text-xs px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)]">${{item.market}}</span>
                </div>
                <div class="flex items-center gap-1.5 flex-wrap mt-1 text-xs">
                  <span class="px-2 py-0.5 rounded-md font-medium bg-[var(--accent)] text-[var(--primary)]">${{sc.style_label}}</span>
                  ${{boSubBadge}}
                  ${{capBadge}}
                  ${{actionBadge}}
                  ${{switchBadge}}
                  ${{pfBrakeBadge}}
                  ${{sdBadges}}
                  ${{themeTags}}
                </div>
              </div>
              <div class="flex items-center gap-1.5 shrink-0">
                <div class="text-right tabular-nums">
                  <div class="text-xs text-[var(--muted-foreground)]">${{state.sortAdjusted ? "基本 / 実践総合" : "基本 / 補正後"}}</div>
                  <div class="text-sm font-bold">${{sc.base_score.toFixed(0)}} <span class="text-xs ${{optCls}}">(${{optSign}}${{sc.option_bonus.toFixed(0)}})</span> → ${{sc.adjusted_score.toFixed(0)}}</div>
                </div>
                <div class="w-9 h-9 rounded-lg border flex items-center justify-center font-extrabold text-base ${{rkCls}}">
                  ${{activeRank}}
                </div>
              </div>
            </div>

            <div class="grid grid-cols-4 gap-1.5 pt-2 border-t border-[var(--border)] text-xs tabular-nums">
              <div>
                <div class="text-[var(--muted-foreground)]">終値 (前日比)</div>
                <div class="font-semibold">${{fmtPrice(item.close, item.currency)}} <span class="${{pctClass(item.ret_1d)}}">${{fmtPct(item.ret_1d)}}</span></div>
              </div>
              <div>
                <div class="text-[var(--muted-foreground)]">推奨利確(TP)</div>
                <div class="font-semibold text-[var(--success)]">${{fmtPrice(sc.tp_price, item.currency)}} (${{fmtPct(sc.reward_pct)}})</div>
              </div>
              <div>
                <div class="text-[var(--muted-foreground)]">推奨損切(SL)</div>
                <div class="font-semibold text-[var(--error)]">${{fmtPrice(sc.sl_price, item.currency)}} (${{fmtPct(sc.risk_pct)}})</div>
              </div>
              <div>
                <div class="text-[var(--muted-foreground)]">RR比 / 楽天注文</div>
                <div class="font-semibold">1 : ${{sc.risk_reward_ratio.toFixed(2)}}</div>
              </div>
            </div>
            ${{(activeRank === "S" || activeRank === "A" || item.is_watchlist) && sc.details.rank_summary ? `
            <div class="px-2 py-1.5 rounded-lg bg-[var(--secondary)]/80 border border-[var(--border)] text-[11px] leading-snug text-[var(--foreground)]">
              ${{esc(sc.details.rank_summary)}}
            </div>` : ""}}
            ${{sellStrip}}
            <div class="flex items-center justify-between text-xs text-[var(--muted-foreground)] gap-2">
              <span class="truncate">${{sc.details.cdl_label}} ｜ ${{sc.details.dow_trend}}${{sc.details.dow_double_bottom_bo ? ' <span class="text-[var(--success)] font-bold">🚀二番底/逆三尊突破</span>' : ''}}${{sc.details.dow_head_shoulders_warn ? ' <span class="text-[var(--error)] font-bold">⚠️三尊警戒</span>' : (sc.details.dow_double_top_warn ? ' <span class="text-[var(--error)] font-bold">⚠️ダブルトップ警戒</span>' : '')}}</span>
              <span class="font-medium text-[var(--primary)] shrink-0">${{sc.rakuten_order_type}} ▸</span>
            </div>
          </article>
        `;
      }}).join("");
    }}

    function fmtSharesMan(val) {{
      if (val === null || val === undefined || !isFinite(Number(val))) return "—";
      const n = Number(val);
      if (Math.abs(n) >= 10000) return (n / 10000).toFixed(1) + "万株";
      return Math.round(n).toLocaleString("ja-JP") + "株";
    }}

    function classifyBreakoutSubBadge(item, sc) {{
      if (!sc || sc.style_tag !== "BREAKOUT") return null;
      const accel = {{
        kind: "ACCEL_BO",
        label: "📈 高値圏・加速",
        cls: "bg-sky-500/15 text-sky-700 dark:text-sky-300 border border-sky-500/35 font-medium",
        tip: "高値未突破の上昇加速・ブレイク直前ゾーン（バックテスト上は好成績帯）",
      }};
      const bars = (item && Array.isArray(item.bars)) ? item.bars : [];
      if (bars.length < 2) return accel;
      const last = bars[bars.length - 1];
      const cl = Number(last.c);
      const op = Number(last.o);
      const sh1 = (last.sh1 !== null && last.sh1 !== undefined) ? Number(last.sh1) : NaN;
      const prevBars = bars.slice(Math.max(0, bars.length - 21), bars.length - 1);
      const prevHighs = prevBars.map(b => Number(b.h)).filter(v => isFinite(v));
      const h20 = prevHighs.length ? Math.max(...prevHighs) : NaN;
      if (!isFinite(cl) || !isFinite(op)) return accel;
      if (isFinite(h20) && cl > h20 && cl <= op) {{
        return {{
          kind: "BEAR_BO",
          label: "⚠️ 高値陰線",
          cls: "bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/40 font-semibold",
          tip: "前20日高値を終値超えも陰線・十字引け（特に中期はダマシ警戒）",
        }};
      }}
      if (cl > op && ((isFinite(h20) && cl > h20) || (isFinite(sh1) && cl > sh1))) {{
        return {{
          kind: "TRUE_BO",
          label: "🔥 実体ブレイク",
          cls: "bg-rose-500/15 text-rose-600 dark:text-rose-400 border border-rose-500/35 font-bold",
          tip: "日足陽線の実体で前20日高値または直近スイング高値(SH1)を明確突破",
        }};
      }}
      return accel;
    }}

    function buildSupplyDemandBadges(item) {{
      const sd = item && item.supply_demand;
      if (!sd) return "";
      const out = [];
      if (sd.earnings_days_left !== null && sd.earnings_days_left !== undefined && sd.earnings_days_left >= 0 && sd.earnings_days_left <= 7) {{
        const lbl = sd.earnings_days_left === 0 ? "📅 本日決算" : `📅 決算あと${{sd.earnings_days_left}}日`;
        out.push(`<span class="px-1.5 py-0.5 rounded bg-amber-500/15 text-amber-700 dark:text-amber-300 border border-amber-500/40 font-semibold">${{lbl}}</span>`);
      }}
      if (sd.margin_flag) {{
        if (sd.margin_flag.includes("規")) {{
          out.push(`<span class="px-1.5 py-0.5 rounded bg-orange-500/15 text-orange-600 dark:text-orange-400 border border-orange-500/35 font-semibold">⚠️ 信用規制</span>`);
        }} else if (sd.margin_flag.includes("日")) {{
          out.push(`<span class="px-1.5 py-0.5 rounded bg-orange-500/15 text-orange-600 dark:text-orange-400 border border-orange-500/35 font-semibold">⚠️ 日々公表</span>`);
        }}
      }}
      if ((sd.credit_ratio !== null && sd.credit_ratio >= 10.0) || (sd.buy_vol_days !== null && sd.buy_vol_days >= 5.0 && sd.credit_ratio !== null && sd.credit_ratio >= 5.0)) {{
        out.push(`<span class="px-1.5 py-0.5 rounded bg-slate-500/15 text-[var(--foreground)] border border-[var(--border)] font-medium">⚖️ 信用重め(${{Number(sd.credit_ratio).toFixed(1)}}x)</span>`);
      }}
      if (sd.inst_short_ratio !== null && sd.inst_short_ratio >= 1.5) {{
        out.push(`<span class="px-1.5 py-0.5 rounded bg-purple-500/15 text-purple-700 dark:text-purple-300 border border-purple-500/35 font-semibold">🏦 機関空売${{Number(sd.inst_short_ratio).toFixed(1)}}%</span>`);
      }}
      return out.join("");
    }}

    function filterByTheme(themeName) {{
      state.themeFilter = themeName;
      state.filter = "ALL";
      state.tab = "signals";
      renderTabs();
      renderSignalsTab();
    }}

    function renderThemesTab() {{
      const titleEl = document.getElementById("themes-title-count");
      if (titleEl) titleEl.textContent = `カスタム${{(DATA.themes || []).length}}テーマ`;

      const ef = DATA.event_flash || [];
      const efBox = document.getElementById("event-flash-box");
      if (efBox) {{
        if (ef.length) {{
          efBox.classList.remove("hidden");
          document.getElementById("event-flash-list").innerHTML = ef.map(ev => {{
            const tierCls = ev.tier === 1
              ? "bg-red-500/15 text-red-600 dark:text-red-400 border-red-500/40"
              : ev.tier === 2
                ? "bg-amber-500/15 text-amber-600 dark:text-amber-400 border-amber-500/40"
                : "bg-[var(--secondary)] text-[var(--muted-foreground)] border-[var(--border)]";
            const safeLink = (ev.headline_link || "").startsWith("http") ? esc(ev.headline_link) : "";
            const headlineHtml = safeLink
              ? `<a href="${{safeLink}}" target="_blank" rel="noopener noreferrer" class="underline hover:text-[var(--primary)]">${{esc(ev.headline)}}</a>`
              : esc(ev.headline);
            const playsHtml = (ev.pure_plays || []).slice(0, 3).map(pp => `
              <div class="p-2 rounded-lg bg-[var(--card)] border border-[var(--border)] text-xs space-y-0.5 tabular-nums">
                <div class="flex items-center justify-between gap-1">
                  <span class="font-bold truncate">${{esc(pp.code)}} ${{esc(pp.name)}}</span>
                  <span class="text-[var(--muted-foreground)]">${{pp.close != null ? fmtPrice(pp.close, "JPY") : "—"}}</span>
                </div>
                <div class="text-[var(--muted-foreground)]">
                  PTS上限 <strong class="text-[var(--warning)]">${{pp.pts_max_price != null ? fmtPrice(pp.pts_max_price, "JPY") : "—"}}</strong> ｜
                  T+2目標 <strong class="text-[var(--success)]">${{pp.t2_target_price != null ? fmtPrice(pp.t2_target_price, "JPY") : "—"}}</strong> ｜
                  SL <strong class="text-[var(--error)]">${{pp.fast_sl_price != null ? fmtPrice(pp.fast_sl_price, "JPY") : "—"}}</strong>
                </div>
                <div class="text-[11px] text-[var(--muted-foreground)] truncate">${{esc(pp.pts_note || "")}}</div>
              </div>
            `).join("");
            return `
              <div class="p-2.5 rounded-xl bg-[var(--secondary)] border border-[var(--border)] space-y-2">
                <div class="flex items-center justify-between gap-2 flex-wrap">
                  <div class="flex items-center gap-1.5 flex-wrap">
                    <span class="px-1.5 py-0.5 rounded border text-[11px] font-bold ${{tierCls}}">${{esc(ev.tier_label)}}</span>
                    <button onclick="filterByTheme('${{esc(ev.theme)}}')" class="text-xs font-bold text-[var(--primary)] hover:underline">${{esc(ev.theme)}}</button>
                  </div>
                  <span class="text-[11px] text-[var(--muted-foreground)]">${{esc(ev.published_jst)}} (関連${{ev.hit_count || 1}}件)</span>
                </div>
                <div class="text-xs font-semibold leading-snug">${{headlineHtml}}</div>
                <div class="grid grid-cols-1 sm:grid-cols-3 gap-1.5">${{playsHtml}}</div>
                <div class="text-[11px] text-[var(--muted-foreground)]">${{esc(ev.exit_rule || "")}}</div>
              </div>
            `;
          }}).join("");
        }} else {{
          efBox.classList.add("hidden");
        }}
      }}

      const em = DATA.emerging_themes || [];
      const emBanner = document.getElementById("emerging-banner");
      if (em.length) {{
        emBanner.classList.remove("hidden");
        document.getElementById("emerging-cards").innerHTML = em.map(t => `
          <div onclick="filterByTheme('${{t.group_name}}')" class="cursor-pointer p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)] hover:border-[var(--primary)] space-y-1">
            <div class="flex items-center justify-between gap-2">
              <span class="font-bold text-xs sm:text-sm">${{t.group_name}}</span>
              <span class="text-xs font-bold text-[var(--warning)] tabular-nums">${{t.flow_score}}pt (+${{t.flow_delta_5d}})</span>
            </div>
            <div class="text-xs text-[var(--muted-foreground)] tabular-nums">
              代金倍率 ${{t.turnover_ratio_5_25}}x ｜ 対TOPIX5日 ${{fmtPct(t.rel_return_5d)}}
            </div>
          </div>
        `).join("");
      }}

      document.getElementById("themes-grid").innerHTML = (DATA.themes || []).map((t, idx) => {{
        const barColor = t.flow_score >= 65 ? "bg-[var(--success)]" : t.flow_score >= 45 ? "bg-[var(--primary)]" : "bg-[var(--muted-foreground)]";
        const stocksStr = (t.constituents || []).slice(0, 4).map(c => c.name).join("・");
        return `
          <div onclick="filterByTheme('${{t.group_name}}')" class="cursor-pointer p-3 rounded-xl bg-[var(--secondary)] border border-[var(--border)] hover:border-[var(--primary)] space-y-2">
            <div class="flex items-center justify-between gap-2">
              <div class="flex items-center gap-1.5 min-w-0">
                <span class="text-xs font-mono text-[var(--muted-foreground)]">#${{idx + 1}}</span>
                <span class="font-bold text-xs sm:text-sm truncate">${{t.group_name}}</span>
                ${{t.is_emerging ? '<span class="text-xs">🔥</span>' : ''}}
              </div>
              <span class="font-bold text-sm tabular-nums">${{t.flow_score}}</span>
            </div>
            <div class="w-full h-1.5 rounded-full bg-[var(--card)] overflow-hidden">
              <div class="h-full ${{barColor}}" style="width: ${{Math.min(100, t.flow_score)}}%"></div>
            </div>
            <div class="grid grid-cols-3 gap-1 text-xs tabular-nums text-[var(--muted-foreground)]">
              <div>代金 <strong class="text-[var(--foreground)]">${{t.turnover_ratio_5_25}}x</strong></div>
              <div>5日RS <strong class="${{pctClass(t.rel_return_5d)}}">${{fmtPct(t.rel_return_5d)}}</strong></div>
              <div>25MA上 <strong class="text-[var(--foreground)]">${{t.above_ma25_ratio}}%</strong></div>
            </div>
            <div class="text-xs text-[var(--muted-foreground)] truncate">主力: ${{stocksStr}}</div>
          </div>
        `;
      }}).join("");

      document.getElementById("sector-etf-tbody").innerHTML = (DATA.sector_etfs || []).map(e => `
        <tr class="border-b border-[var(--border)]">
          <td class="py-2 pr-2 font-medium">${{e.group_name}}</td>
          <td class="py-2 px-2 text-right font-bold">${{e.flow_score}}</td>
          <td class="py-2 px-2 text-right ${{e.flow_delta_5d >= 0 ? "text-[var(--success)]" : "text-[var(--error)]"}}">${{e.flow_delta_5d >= 0 ? "+" : ""}}${{e.flow_delta_5d}}</td>
          <td class="py-2 px-2 text-right">${{e.turnover_ratio_5_25}}x</td>
          <td class="py-2 px-2 text-right ${{pctClass(e.rel_return_5d)}}">${{fmtPct(e.rel_return_5d)}}</td>
          <td class="py-2 pl-2 text-right ${{pctClass(e.rel_return_20d)}}">${{fmtPct(e.rel_return_20d)}}</td>
        </tr>
      `).join("");
    }}

    function renderVerificationTab() {{
      const isShort = state.verifHorizon === "short";
      document.getElementById("vhz-short").className = `vhz-btn px-3 py-1 rounded-md text-xs font-bold ${{isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;
      document.getElementById("vhz-mid").className = `vhz-btn px-3 py-1 rounded-md text-xs font-bold ${{!isShort ? "bg-[var(--primary)] text-[var(--primary-foreground)]" : "text-[var(--muted-foreground)]"}}`;

      const v = DATA.verification[state.verifHorizon];
      const renderRankRows = tbl => ["S", "A", "B", "C"].map(rk => {{
        const s = (tbl && tbl[rk]) || {{ resolved: 0, win_rate: 0, avg_return_pct: 0, profit_factor: 0, avg_r: 0, avg_mfe_pct: 0, avg_mae_pct: 0 }};
        return `
          <tr class="border-b border-[var(--border)]">
            <td class="py-1.5 font-bold">${{rk}}ランク</td>
            <td class="py-1.5 text-right">${{s.resolved}}</td>
            <td class="py-1.5 text-right font-semibold">${{s.win_rate}}%</td>
            <td class="py-1.5 text-right ${{pctClass(s.avg_return_pct)}}">${{fmtPct(s.avg_return_pct)}}</td>
            <td class="py-1.5 text-right font-bold">${{s.profit_factor.toFixed(2)}}</td>
            <td class="py-1.5 text-right">${{s.avg_r >= 0 ? "+" : ""}}${{s.avg_r.toFixed(2)}}R</td>
            <td class="py-1.5 text-right text-[var(--muted-foreground)]">+${{s.avg_mfe_pct}}% / ${{s.avg_mae_pct}}%</td>
          </tr>
        `;
      }}).join("");

      const adjEl = document.getElementById("verif-adj-rank-tbody");
      if (adjEl) adjEl.innerHTML = renderRankRows(v.by_adj_rank || v.by_rank);
      document.getElementById("verif-rank-tbody").innerHTML = renderRankRows(v.by_rank);

      document.getElementById("verif-style-tbody").innerHTML = ["DIP_BUY", "REVERSAL", "BREAKOUT"].map(st => {{
        const s = v.by_style[st];
        const sa = v.by_sa_style[st];
        return `
          <tr class="border-b border-[var(--border)]">
            <td class="py-1.5 font-medium">${{STYLE_LABELS[st]}} <span class="text-[var(--muted-foreground)]">(S/A)</span></td>
            <td class="py-1.5 text-right">${{s.resolved}} (${{sa.resolved}})</td>
            <td class="py-1.5 text-right">${{s.win_rate}}% (${{sa.win_rate}}%)</td>
            <td class="py-1.5 text-right ${{pctClass(sa.avg_return_pct)}}">${{fmtPct(s.avg_return_pct)}} (${{fmtPct(sa.avg_return_pct)}})</td>
            <td class="py-1.5 text-right font-bold">${{s.profit_factor.toFixed(2)}} (${{sa.profit_factor.toFixed(2)}})</td>
            <td class="py-1.5 text-right">${{sa.avg_r >= 0 ? "+" : ""}}${{sa.avg_r.toFixed(2)}}R</td>
          </tr>
        `;
      }}).join("");

      document.getElementById("verif-option-tbody").innerHTML = ["TAILWIND", "NEUTRAL", "HEADWIND"].map(k => {{
        const s = v.by_option[k];
        return `
          <tr class="border-b border-[var(--border)]">
            <td class="py-1.5 font-medium">${{OPTION_LABELS[k]}}</td>
            <td class="py-1.5 text-right">${{s.resolved}}</td>
            <td class="py-1.5 text-right">${{s.win_rate}}%</td>
            <td class="py-1.5 text-right">${{s.tp_rate}}%</td>
            <td class="py-1.5 text-right ${{pctClass(s.avg_return_pct)}}">${{fmtPct(s.avg_return_pct)}}</td>
            <td class="py-1.5 text-right font-bold">${{s.profit_factor.toFixed(2)}}</td>
            <td class="py-1.5 text-right">${{s.avg_r >= 0 ? "+" : ""}}${{s.avg_r.toFixed(2)}}R</td>
          </tr>
        `;
      }}).join("");

      document.getElementById("pending-count").textContent = (v.overall.pending || 0);
      const statusBadge = st => {{
        if (st === "WIN_TP") return `<span class="px-1.5 py-0.5 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 font-bold">TP利確</span>`;
        if (st === "LOSS_SL") return `<span class="px-1.5 py-0.5 rounded bg-red-500/15 text-red-600 dark:text-red-400 font-bold">SL損切</span>`;
        return `<span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)]">期限決済</span>`;
      }};

      document.getElementById("resolved-tbody").innerHTML = (DATA.verification.recent_resolved || []).map(r => `
        <tr class="border-b border-[var(--border)]">
          <td class="py-1.5 pr-2">${{r.signal_date}}</td>
          <td class="py-1.5 px-2 font-medium">${{r.is_watchlist ? "★" : ""}}${{r.code}} ${{r.name}}</td>
          <td class="py-1.5 px-2 text-center font-bold">${{r.horizon === "SHORT" ? "短" : "中"}}/${{r.base_rank}}</td>
          <td class="py-1.5 px-2">${{STYLE_LABELS[r.style_tag] || r.style_tag}}</td>
          <td class="py-1.5 px-2 text-right">${{r.entry_open}} → ${{r.exit_price}}</td>
          <td class="py-1.5 px-2 text-right font-bold ${{pctClass(r.return_pct)}}">${{fmtPct(r.return_pct)}} (${{r.r_multiple >= 0 ? "+" : ""}}${{r.r_multiple}}R)</td>
          <td class="py-1.5 pl-2 text-center">${{statusBadge(r.status)}}</td>
        </tr>
      `).join("");
    }}

    function openDetail(code) {{
      const item = (DATA.signals || []).find(s => s.code === code);
      if (!item) return;
      state.selectedCode = code;
      const sc = item[state.horizon] || item.short || item.mid;

      document.getElementById("md-code").textContent = item.code;
      document.getElementById("md-name").textContent = item.name;
      document.getElementById("md-star").textContent = item.is_watchlist ? "★お気に入り" : "";
      document.getElementById("md-sub").textContent =
        `${{item.market}} ｜ ${{item.sector_name}} ｜ テーマ: ${{(item.themes || []).join("・") || "—"}} ｜ 基準日 ${{item.as_of_date}}`;

      const adjRank = sc.adjusted_rank || sc.base_rank;
      const rkCls = RANK_STYLE[adjRank] || RANK_STYLE.C;
      const boSub = classifyBreakoutSubBadge(item, sc);
      const boSubHtml = boSub
        ? `<div class="mt-0.5"><span title="${{esc(boSub.tip)}}" class="inline-block px-1.5 py-0.5 rounded text-[11px] ${{boSub.cls}}">${{boSub.label}}</span></div>`
        : "";
      document.getElementById("md-score-banner").innerHTML = `
        <div class="p-2.5 rounded-lg border ${{rkCls}}">
          <div class="text-[var(--muted-foreground)]">実践ランク / 総合スコア</div>
          <div class="text-base font-extrabold tabular-nums">[${{adjRank}}] ${{sc.adjusted_score.toFixed(1)}}点</div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
          <div class="text-[var(--muted-foreground)]">純粋基本 / オプション補正</div>
          <div class="text-sm font-bold tabular-nums">${{sc.base_score.toFixed(1)}}点 [${{sc.base_rank}}] (${{sc.option_bonus >= 0 ? "+" : ""}}${{sc.option_bonus.toFixed(1)}}pt)</div>
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
          <div class="text-[var(--muted-foreground)]">スタイル / RR比</div>
          <div class="text-sm font-bold">${{sc.style_label}} (1:${{sc.risk_reward_ratio.toFixed(2)}})</div>
          ${{boSubHtml}}
        </div>
        <div class="p-2.5 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
          <div class="text-[var(--muted-foreground)]">TP利確 / SL損切</div>
          <div class="text-xs font-bold tabular-nums">
            <span class="text-[var(--success)]">${{fmtPrice(sc.tp_price, item.currency)}}</span> /
            <span class="text-[var(--error)]">${{fmtPrice(sc.sl_price, item.currency)}}</span>
          </div>
        </div>
      `;

      const sumEl = document.getElementById("md-summary");
      if (sumEl) {{
        const rs = sc.details.rank_summary || "";
        if (rs) {{
          sumEl.innerHTML = `<span class="font-bold text-[var(--primary)]">📝 総評：</span>${{esc(rs)}}`;
          sumEl.classList.remove("hidden");
        }} else {{
          sumEl.classList.add("hidden");
        }}
      }}

      const p = sc.details.pillars || {{}};
      const pr = sc.details.pillar_reasons || {{}};
      const rows = [
        ["① ダウ理論・節目構造", p.dow, p.dow_max, pr.dow || ""],
        ["② 移動平均線構造", p.ma, p.ma_max, pr.ma || ""],
        ["③ BB・ボラ適性", p.bb, p.bb_max, pr.bb || ""],
      ];
      if (Number(p.candlestick_max || 0) > 0) {{
        rows.push(["④ 酒田五法・ローソク足", p.candlestick, p.candlestick_max, ""]);
        rows.push(["⑤ 出来高・売買代金需給", p.volume, p.volume_max, pr.volume || ""]);
      }} else {{
        rows.push(["④ 出来高・売買代金需給", p.volume, p.volume_max, pr.volume || ""]);
      }}
      document.getElementById("md-pillars").innerHTML = rows.map(([label, val, maxv, reason]) => {{
        const pct = maxv > 0 ? Math.min(100, (val / maxv) * 100) : 0;
        return `
          <div class="space-y-0.5 tabular-nums">
            <div class="flex justify-between">
              <span>${{label}}</span>
              <strong>${{Number(val).toFixed(1)}} / ${{Number(maxv).toFixed(0)}}</strong>
            </div>
            <div class="w-full h-1.5 rounded-full bg-[var(--secondary)] overflow-hidden">
              <div class="h-full bg-[var(--primary)]" style="width: ${{pct}}%"></div>
            </div>
            ${{reason ? `<div class="text-[11px] text-[var(--muted-foreground)] leading-snug">${{esc(reason)}}</div>` : ""}}
          </div>
        `;
      }}).join("");

      const met = sc.details.metrics || {{}};
      const bons = (sc.details.bonuses || []).join("・");
      const bonVal = Number(sc.details.pattern_bonus || 0);
      const pens = (sc.details.penalties || []).join("・");
      const rrNote = sc.details.rr_guardrail_note ? ` ／ ガードレール: ${{sc.details.rr_guardrail_note}}` : "";
      document.getElementById("md-notes").innerHTML = `
        <div>RSI14: <strong>${{met.rsi14}}</strong> ｜ 25MA乖離: <strong>${{met.dev_ma25_pct}}%</strong> ｜ 出来高比: <strong>${{met.vol_ratio_20}}x</strong> ｜ 5日代金: <strong>${{met.avg_turnover_5d_oku}}億円</strong></div>
        <div>TP根拠: ${{sc.tp_reason}} ／ SL根拠: ${{sc.sl_reason}}${{rrNote}}</div>
        ${{bons ? `<div class="text-[var(--success)] font-semibold mt-0.5">加点 (+${{bonVal.toFixed(1)}}pt): ${{bons}}</div>` : ""}}
        ${{pens ? `<div class="text-[var(--error)] font-semibold mt-0.5">減点: ${{pens}}</div>` : ""}}
      `;

      const rk = sc.rakuten_order || {{}};
      document.getElementById("md-order-type").textContent = sc.rakuten_order_type;
      document.getElementById("md-order-body").innerHTML = `
        <div class="flex justify-between gap-2 border-b border-[var(--border)] pb-1">
          <span class="text-[var(--muted-foreground)]">新規買い条件</span>
          <strong class="text-right">${{rk.entry_action || "—"}}</strong>
        </div>
        <div class="flex justify-between gap-2 border-b border-[var(--border)] pb-1">
          <span class="text-[var(--muted-foreground)]">見送り上限(GU時)</span>
          <span class="text-right font-semibold text-[var(--warning)]">${{rk.gap_skip_limit || "—"}}</span>
        </div>
        <div class="flex justify-between gap-2 border-b border-[var(--border)] pb-1">
          <span class="text-[var(--muted-foreground)]">決済利確 (TP)</span>
          <strong class="text-right text-[var(--success)]">${{rk.settlement_tp || "—"}}</strong>
        </div>
        <div class="flex justify-between gap-2 border-b border-[var(--border)] pb-1">
          <span class="text-[var(--muted-foreground)]">決済損切 (SL)</span>
          <strong class="text-right text-[var(--error)]">${{rk.settlement_sl || "—"}}</strong>
        </div>
        ${{rk.trailing_start && rk.trailing_start !== "—" ? `
        <div class="flex justify-between gap-2 border-b border-[var(--border)] pb-1">
          <span class="text-[var(--muted-foreground)]">トレイル設定</span>
          <span class="text-right font-semibold">${{rk.trailing_start}} / ${{rk.trailing_width}}</span>
        </div>` : ""}}
        <div class="text-xs text-[var(--muted-foreground)] pt-1">
          <span class="inline-block px-1.5 py-0.5 rounded bg-[var(--secondary)] font-medium mr-1">${{rk.liquidity_badge || ""}}</span>
          ${{rk.guide || ""}}
        </div>
      `;

      const pfBox = document.getElementById("md-pf-box");
      if (pfBox) {{
        const pfM = computePortfolioMetrics(loadPortfolio());
        const adj = evalPortfolioAdjustment(item, sc, pfM);
        const sz = calcRecommendedSize(item, sc, pfM);
        const heldPos = pfM.positions.find(p => p.code === item.code);
        const penBadge = adj.penalty > 0
          ? `<span class="px-1.5 py-0.5 rounded bg-red-500/15 text-[var(--error)] font-bold">PF補正 -${{adj.penalty}}pt → ${{adj.pfRank}}(${{adj.pfScore.toFixed(0)}})</span>`
          : `<span class="px-1.5 py-0.5 rounded bg-emerald-500/15 text-[var(--success)] font-bold">PFブレーキなし</span>`;
        const brakeLine = adj.reasons.length
          ? `<div class="text-[11px] text-[var(--error)]">${{esc(adj.reasons.join(" ／ "))}}</div>`
          : `<div class="text-[11px] text-[var(--muted-foreground)]">残高余力 ${{pfM.cashPct.toFixed(0)}}%・総リスク ${{pfM.heatPct.toFixed(1)}}% / ${{pfM.settings.max_heat_pct}}%</div>`;
        const heldHtml = heldPos
          ? `<div class="p-2 rounded-lg bg-amber-500/10 border border-amber-500/30 space-y-1">
              <div class="flex items-center justify-between gap-2 text-[11px] font-bold">
                <span>💼 保有中: ${{heldPos.shares}}株 (平均 ${{fmtPrice(heldPos.entry_price, item.currency)}})</span>
                <span class="${{pctClass(heldPos.pnlPct)}}">${{heldPos.pnlJpy >= 0 ? "+" : ""}}${{fmtJpy(heldPos.pnlJpy)}} (${{fmtPct(heldPos.pnlPct)}})</span>
              </div>
              <div class="text-[11px]">${{esc(heldPos.sellAlert.badge)}} — ${{esc(heldPos.sellAlert.note)}}</div>
              <div class="flex items-center gap-1.5 pt-0.5">
                <input id="md-sell-px" type="number" step="any" value="${{item.close}}" class="w-24 px-2 py-1 rounded bg-[var(--card)] border border-[var(--border)] text-[11px] tabular-nums" />
                <button type="button" onclick="const v=Number(document.getElementById('md-sell-px').value); if(v>0) recordVirtualSell('${{heldPos.id}}', v, 'モーダル手動決済');" class="px-2.5 py-1 rounded bg-[var(--error)] text-white text-[11px] font-bold">仮想決済(売り)</button>
                ${{heldPos.sellAlert.code === "BE_LOCK" ? `<button type="button" onclick="applyBreakevenLock('${{heldPos.id}}');" class="px-2 py-1 rounded bg-[var(--warning)] text-white text-[11px] font-bold">SL建値更新</button>` : ""}}
              </div>
            </div>`
          : "";
        pfBox.innerHTML = `
          <div class="flex items-center justify-between gap-2 flex-wrap">
            <span class="font-bold text-xs">💼 推奨ボリューム ＆ 仮想売買</span>
            ${{penBadge}}
          </div>
          <div class="text-[11px] font-semibold text-[var(--foreground)]">${{esc(sz.label)}}</div>
          ${{brakeLine}}
          ${{heldHtml}}
          <div class="flex items-center gap-1.5 flex-wrap pt-0.5">
            <input id="md-buy-shares" type="number" min="1" step="1" value="${{sz.defaultShares}}" class="w-20 px-2 py-1 rounded bg-[var(--secondary)] border border-[var(--border)] text-[11px] tabular-nums" />
            <span class="text-[11px] text-[var(--muted-foreground)]">株 ×</span>
            <input id="md-buy-price" type="number" min="0.01" step="any" value="${{item.close}}" class="w-24 px-2 py-1 rounded bg-[var(--secondary)] border border-[var(--border)] text-[11px] tabular-nums" />
            <button type="button" onclick="const sh=Math.round(Number(document.getElementById('md-buy-shares').value)); const px=Number(document.getElementById('md-buy-price').value); if(sh>0 && px>0) recordVirtualBuy('${{item.code}}', sh, px, state.horizon);" class="px-2.5 py-1 rounded bg-[var(--primary)] text-[var(--primary-foreground)] text-[11px] font-bold hover:opacity-90">＋仮想買い</button>
          </div>
        `;
      }}

      const sdBox = document.getElementById("md-sd-box");
      if (sdBox) {{
        const sd = item.supply_demand;
        if (!sd && item.currency === "USD") {{
          sdBox.classList.add("hidden");
          sdBox.innerHTML = "";
        }} else {{
          const s = sd || {{}};
          const crText = (s.credit_ratio !== null && s.credit_ratio !== undefined) ? `${{Number(s.credit_ratio).toFixed(2)}}倍` : "—";
          const buySellText = `買 ${{fmtSharesMan(s.margin_buy)}} / 売 ${{fmtSharesMan(s.margin_sell)}}`;
          const shDays = (s.buy_vol_days !== null && s.buy_vol_days !== undefined) ? `20日出来高の ${{Number(s.buy_vol_days).toFixed(1)}}日分` : "出来高比 —";
          const flagText = s.margin_flag ? esc(s.margin_flag) : "なし";
          const flagSub = s.margin_date ? `基準日 ${{esc(s.margin_date)}}` : "JPXデータ未取得";
          const shortText = (s.inst_short_ratio !== null && s.inst_short_ratio !== undefined && Number(s.inst_short_ratio) > 0)
            ? `${{Number(s.inst_short_ratio).toFixed(2)}}% (${{Number(s.inst_short_count || 0)}}社)`
            : "報告なし (0.5%未満)";
          const shortSub = s.short_date ? `最新開示 ${{esc(s.short_date)}}` : "直近90日開示なし";
          let earnText = "JPX予定一覧に未掲載";
          let earnSub = "発表時期が近づくと自動反映";
          if (s.next_earnings_date) {{
            earnText = esc(s.next_earnings_date);
            const dLeft = (s.earnings_days_left !== null && s.earnings_days_left !== undefined)
              ? (s.earnings_days_left === 0 ? "本日発表" : `あと${{s.earnings_days_left}}日`)
              : "";
            earnSub = [dLeft, s.earnings_period ? esc(s.earnings_period) : ""].filter(Boolean).join(" / ");
          }}
          const badgeLine = buildSupplyDemandBadges(item);
          sdBox.classList.remove("hidden");
          sdBox.innerHTML = `
            <div class="flex items-center justify-between gap-2 flex-wrap">
              <div class="flex items-center gap-1.5 flex-wrap">
                <h3 class="font-bold">📊 JPX需給・決算メモ</h3>
                <span class="px-1.5 py-0.5 rounded bg-[var(--secondary)] text-[var(--muted-foreground)] text-[10px]">Phase 2a 参考表示・スコア非反映</span>
              </div>
              <div class="flex items-center gap-1 flex-wrap">${{badgeLine}}</div>
            </div>
            <div class="grid grid-cols-2 sm:grid-cols-4 gap-2 tabular-nums">
              <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
                <div class="text-[11px] text-[var(--muted-foreground)]">信用倍率 / しこり目安</div>
                <div class="font-bold text-sm">${{crText}}</div>
                <div class="text-[10px] text-[var(--muted-foreground)]">${{shDays}}</div>
                <div class="text-[10px] text-[var(--muted-foreground)]">${{buySellText}}</div>
              </div>
              <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
                <div class="text-[11px] text-[var(--muted-foreground)]">信用規制 / 日々公表</div>
                <div class="font-bold text-sm">${{flagText}}</div>
                <div class="text-[10px] text-[var(--muted-foreground)]">${{flagSub}}</div>
              </div>
              <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
                <div class="text-[11px] text-[var(--muted-foreground)]">機関空売り (0.5%以上)</div>
                <div class="font-bold text-sm">${{shortText}}</div>
                <div class="text-[10px] text-[var(--muted-foreground)]">${{shortSub}}</div>
              </div>
              <div class="p-2 rounded-lg bg-[var(--secondary)] border border-[var(--border)]">
                <div class="text-[11px] text-[var(--muted-foreground)]">次回決算発表予定</div>
                <div class="font-bold text-sm">${{earnText}}</div>
                <div class="text-[10px] text-[var(--muted-foreground)]">${{earnSub}}</div>
              </div>
            </div>
          `;
        }}
      }}

      const modal = document.getElementById("detail-modal");
      modal.classList.remove("hidden");
      modal.classList.add("flex");
      requestAnimationFrame(() => drawStockChart(item, sc));
    }}

    function drawStockChart(item, sc) {{
      const canvas = document.getElementById("stock-chart");
      if (!canvas || !item || !item.bars || !item.bars.length) return;

      const bars = item.bars;
      if (!bars.length) return;

      const capEl = document.getElementById("chart-caption");
      if (capEl) {{
        capEl.textContent = "日足チャート (" + bars.length + "本 + TP/SL・BB±2σ全体)";
      }}

      const styles = getComputedStyle(document.documentElement);
      const colFg = styles.getPropertyValue("--foreground").trim() || "#0f172a";
      const colCard = styles.getPropertyValue("--card").trim() || "#ffffff";
      const colMuted = styles.getPropertyValue("--muted-foreground").trim() || "#64748b";
      const colBorder = styles.getPropertyValue("--border").trim() || "#cbd5e1";
      const colSuccess = styles.getPropertyValue("--success").trim() || "#16a34a";
      const colError = styles.getPropertyValue("--error").trim() || "#dc2626";
      const colPrimary = styles.getPropertyValue("--primary").trim() || "#2563eb";
      const colWarn = styles.getPropertyValue("--warning").trim() || "#d97706";

      const rect = canvas.getBoundingClientRect();
      const dpr = window.devicePixelRatio || 1;
      const W = Math.max(300, Math.floor(rect.width));
      const H = 280;
      canvas.width = W * dpr;
      canvas.height = H * dpr;
      const ctx = canvas.getContext("2d");
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, W, H);

      const padL = 8, padR = 58, padT = 14, padB = 22;
      const chartH = Math.floor((H - padT - padB) * 0.80);
      const volTop = padT + chartH + 8;
      const volH = H - padB - volTop;
      const plotW = W - padL - padR;

      let pMin = Infinity, pMax = -Infinity, vMax = 1;
      for (const b of bars) {{
        if (b.l !== null && b.l !== undefined) pMin = Math.min(pMin, b.l);
        if (b.h !== null && b.h !== undefined) pMax = Math.max(pMax, b.h);
        if (b.bbu !== null && b.bbu !== undefined) pMax = Math.max(pMax, b.bbu);
        if (b.bbl !== null && b.bbl !== undefined) pMin = Math.min(pMin, b.bbl);
        if (b.v !== null && b.v !== undefined) vMax = Math.max(vMax, b.v);
      }}
      pMin = Math.min(pMin, sc.sl_price);
      pMax = Math.max(pMax, sc.tp_price);
      const lastBar = bars[bars.length - 1];
      const lastC = (lastBar && lastBar.c !== null && lastBar.c !== undefined) ? lastBar.c : sc.close_price;
      if (!isFinite(pMin) || !isFinite(pMax)) {{
        pMin = lastC;
        pMax = lastC;
      }}
      const rawSpan = Math.max(pMax - pMin, 1e-4);
      const minSpan = Math.max(1e-4, lastC * 0.018);
      const effSpan = Math.max(rawSpan, minSpan);
      const midP = (pMin + pMax) / 2;
      pMin = midP - effSpan * 0.58;
      pMax = midP + effSpan * 0.58;

      const spanBadge = document.getElementById("chart-span-badge");
      if (spanBadge) {{
        const pctRaw = lastC > 0 ? (rawSpan / lastC) * 100 : 0;
        const pctView = lastC > 0 ? ((pMax - pMin) / lastC) * 100 : 0;
        spanBadge.textContent = "値幅 " + pctRaw.toFixed(1) + "% (表示 " + pctView.toFixed(1) + "%)";
      }}

      const dec = item.currency === "USD" ? 1 : ((pMax - pMin) < 10 ? 1 : 0);
      const fmtP = p => Number(p).toFixed(dec);
      const yOf = p => padT + (1 - (p - pMin) / (pMax - pMin)) * chartH;
      const stepX = plotW / bars.length;
      const candleW = Math.min(26, Math.max(3, Math.floor(stepX * 0.62)));

      // Grid lines (5 levels: g=0..4)
      ctx.strokeStyle = colBorder;
      ctx.lineWidth = 0.7;
      ctx.font = "11px sans-serif";
      ctx.fillStyle = colMuted;
      for (let g = 0; g <= 4; g++) {{
        const pv = pMin + (pMax - pMin) * (g / 4);
        const yy = yOf(pv);
        ctx.beginPath();
        ctx.moveTo(padL, yy);
        ctx.lineTo(W - padR, yy);
        ctx.stroke();
        ctx.fillText(fmtP(pv), W - padR + 4, yy + 3);
      }}

      // Clip price plot area so MAs/BB/candles stay clean during zoomed Y-axis
      ctx.save();
      ctx.beginPath();
      ctx.rect(padL, padT, plotW, chartH);
      ctx.clip();

      // BB Lines & MAs
      const drawLine = (key, color, dash = []) => {{
        ctx.save();
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.2;
        ctx.setLineDash(dash);
        ctx.beginPath();
        let started = false;
        bars.forEach((b, i) => {{
          const val = b[key];
          if (val === null || val === undefined) return;
          const x = padL + i * stepX + stepX / 2;
          const y = yOf(val);
          if (!started) {{ ctx.moveTo(x, y); started = true; }}
          else ctx.lineTo(x, y);
        }});
        ctx.stroke();
        ctx.restore();
      }};
      drawLine("bbu", colMuted, [2, 2]);
      drawLine("bbl", colMuted, [2, 2]);
      drawLine("ma75", "#9333ea");
      drawLine("ma25", colWarn);
      drawLine("ma5", colPrimary);

      // Candles
      bars.forEach((b, i) => {{
        const cx = padL + i * stepX + stepX / 2;
        const isUp = b.c >= b.o;
        const col = isUp ? colSuccess : colError;

        // Wick
        ctx.strokeStyle = col;
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.moveTo(cx, yOf(b.h));
        ctx.lineTo(cx, yOf(b.l));
        ctx.stroke();

        // Body
        const yO = yOf(b.o);
        const yC = yOf(b.c);
        const top = Math.min(yO, yC);
        const bh = Math.max(2, Math.abs(yC - yO));
        ctx.fillStyle = col;
        ctx.fillRect(cx - candleW / 2, top, candleW, bh);
      }});

      ctx.restore();

      // Volume bars
      bars.forEach((b, i) => {{
        const cx = padL + i * stepX + stepX / 2;
        const isUp = b.c >= b.o;
        const vh = (b.v / vMax) * volH;
        ctx.fillStyle = isUp ? "rgba(34,197,94,0.35)" : "rgba(239,68,68,0.35)";
        ctx.fillRect(cx - candleW / 2, volTop + volH - vh, candleW, vh);
      }});

      // Latest close dotted line + right-margin pill
      if (lastC !== null && lastC !== undefined && isFinite(lastC)) {{
        const yLast = Math.max(padT, Math.min(padT + chartH, yOf(lastC)));
        ctx.save();
        ctx.strokeStyle = colFg;
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(padL, yLast);
        ctx.lineTo(W - padR, yLast);
        ctx.stroke();
        const lbl = fmtP(lastC);
        ctx.font = "bold 10px sans-serif";
        const boxW = Math.max(38, ctx.measureText(lbl).width + 8);
        const boxY = Math.max(padT - 8, Math.min(padT + chartH - 8, yLast - 8));
        ctx.fillStyle = colPrimary;
        ctx.fillRect(W - padR + 2, boxY, Math.min(padR - 3, boxW), 16);
        ctx.fillStyle = "#ffffff";
        ctx.fillText(lbl, W - padR + 5, boxY + 11.5);
        ctx.restore();
      }}

      // Smart TP & SL Horizontal Dashed Lines or Pinned Off-Scale Pills
      const drawSmartLevel = (price, color, tag, pillOffsetRow) => {{
        ctx.save();
        if (price >= pMin && price <= pMax) {{
          const y = yOf(price);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.5;
          ctx.setLineDash([5, 4]);
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(W - padR, y);
          ctx.stroke();
          ctx.fillStyle = color;
          ctx.font = "bold 10px sans-serif";
          ctx.fillText(tag + " " + price, W - padR + 4, Math.max(padT + 10, Math.min(padT + chartH - 4, y + 3)));
        }} else {{
          const above = price > pMax;
          const arrow = above ? "▲ " : "▼ ";
          const text = arrow + tag + " " + price;
          ctx.font = "bold 10px sans-serif";
          const tw = ctx.measureText(text).width;
          const pw = tw + 10;
          const ph = 16;
          const px = W - padR - pw - 4;
          const py = above ? (padT + 3 + pillOffsetRow * 18) : (padT + chartH - ph - 3 - pillOffsetRow * 18);
          ctx.fillStyle = colCard;
          ctx.strokeStyle = color;
          ctx.lineWidth = 1.2;
          ctx.fillRect(px, py, pw, ph);
          ctx.strokeRect(px, py, pw, ph);
          ctx.fillStyle = color;
          ctx.fillText(text, px + 5, py + 11.5);
        }}
        ctx.restore();
      }};
      drawSmartLevel(sc.tp_price, colSuccess, "TP", 0);
      drawSmartLevel(sc.sl_price, colError, "SL", (sc.tp_price > pMax && sc.sl_price > pMax) || (sc.tp_price < pMin && sc.sl_price < pMin) ? 1 : 0);

      // X-axis first/mid/last date labels
      ctx.fillStyle = colMuted;
      ctx.font = "11px sans-serif";
      const idxs = bars.length >= 3 ? [0, Math.floor(bars.length / 2), bars.length - 1] : [0, bars.length - 1];
      idxs.forEach(idx => {{
        const dt = bars[idx].d.slice(5);
        const x = Math.min(W - padR - 32, Math.max(padL, padL + idx * stepX));
        ctx.fillText(dt, x, H - 5);
      }});
    }}

    // Event bindings
    document.querySelectorAll(".tab-btn").forEach(btn => {{
      btn.addEventListener("click", () => {{
        state.tab = btn.dataset.tab;
        renderTabs();
      }});
    }});

    document.getElementById("hz-short").addEventListener("click", () => {{ state.horizon = "short"; renderSignalsTab(); renderPortfolioTab(); }});
    document.getElementById("hz-mid").addEventListener("click", () => {{ state.horizon = "mid"; renderSignalsTab(); renderPortfolioTab(); }});
    document.getElementById("pfhz-short").addEventListener("click", () => {{ state.horizon = "short"; renderSignalsTab(); renderPortfolioTab(); }});
    document.getElementById("pfhz-mid").addEventListener("click", () => {{ state.horizon = "mid"; renderSignalsTab(); renderPortfolioTab(); }});
    document.getElementById("vhz-short").addEventListener("click", () => {{ state.verifHorizon = "short"; renderVerificationTab(); }});
    document.getElementById("vhz-mid").addEventListener("click", () => {{ state.verifHorizon = "mid"; renderVerificationTab(); }});

    document.getElementById("sort-adjusted").addEventListener("change", e => {{
      state.sortAdjusted = e.target.checked;
      renderSignalsTab();
    }});
    document.querySelectorAll(".f-pill").forEach(btn => {{
      btn.addEventListener("click", () => {{
        state.filter = btn.dataset.filter;
        renderSignalsTab();
      }});
    }});
    document.getElementById("search-input").addEventListener("input", e => {{
      state.search = e.target.value;
      renderSignalsTab();
    }});
    document.getElementById("clear-theme-btn").addEventListener("click", () => {{
      state.themeFilter = "";
      renderSignalsTab();
    }});
    document.getElementById("pf-quick-code").addEventListener("change", updateQuickBuyPreview);
    document.getElementById("pf-quick-buy-btn").addEventListener("click", () => {{
      const code = document.getElementById("pf-quick-code").value;
      const shares = Number(document.getElementById("pf-quick-shares").value);
      const price = Number(document.getElementById("pf-quick-price").value);
      const noteEl = document.getElementById("pf-quick-note");
      if (!code || !isFinite(shares) || shares <= 0 || !isFinite(price) || price <= 0) {{
        if (noteEl) noteEl.textContent = "⚠️ 銘柄・株数・買付単価を正しく入力してください。";
        return;
      }}
      recordVirtualBuy(code, Math.round(shares), price, state.horizon);
      if (noteEl) noteEl.textContent = `✅ ${{code}} を ${{Math.round(shares)}}株 × ${{price}} で仮想買い登録しました。`;
    }});
    document.getElementById("pf-save-settings-btn").addEventListener("click", () => {{
      const pf = loadPortfolio();
      const cap = Math.max(10000, Number(document.getElementById("pf-set-capital").value) || 1000000);
      const risk = Math.min(10, Math.max(0.2, Number(document.getElementById("pf-set-risk").value) || 1.5));
      const maxPos = Math.min(100, Math.max(5, Number(document.getElementById("pf-set-maxpos").value) || 25));
      const maxHeat = Math.min(30, Math.max(1, Number(document.getElementById("pf-set-maxheat").value) || 6.0));
      const useBrake = Boolean(document.getElementById("pf-set-brake").checked);
      pf.settings = {{ initial_capital: cap, risk_per_trade_pct: risk, max_single_pct: maxPos, max_heat_pct: maxHeat, use_brake: useBrake }};
      savePortfolio(pf);
      const msg = document.getElementById("pf-settings-msg");
      if (msg) {{
        msg.textContent = "保存しました";
        setTimeout(() => {{ if (msg.textContent === "保存しました") msg.textContent = ""; }}, 2500);
      }}
      renderPortfolioTab();
      renderSignalsTab();
    }});
    document.getElementById("pf-export-btn").addEventListener("click", () => {{
      const dataStr = JSON.stringify(loadPortfolio(), null, 2);
      const box = document.getElementById("pf-import-box");
      const ta = document.getElementById("pf-import-text");
      const msg = document.getElementById("pf-import-msg");
      if (box && ta) {{
        box.classList.remove("hidden");
        ta.value = dataStr;
        ta.select();
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(dataStr).catch(() => {{}});
        }}
        if (msg) msg.textContent = "現在のデータを表示（コピー可）しました。別端末の「JSON読込」移行や、GitHub Secrets「PORTFOLIO_JSON」への登録（メール/Discord売りアラート受信）に使えます。";
      }}
    }});
    const pfNotifyBtn = document.getElementById("pf-notify-btn");
    if (pfNotifyBtn) {{
      pfNotifyBtn.addEventListener("click", () => {{
        if (typeof Notification === "undefined") {{
          updateBrowserNotifyBtn();
          return;
        }}
        if (Notification.permission === "granted") {{
          maybeFireBrowserSellNotification(computePortfolioMetrics(loadPortfolio()), true);
          return;
        }}
        Notification.requestPermission().then(() => {{
          updateBrowserNotifyBtn();
          maybeFireBrowserSellNotification(computePortfolioMetrics(loadPortfolio()), true);
        }}).catch(() => updateBrowserNotifyBtn());
      }});
    }}
    document.getElementById("pf-import-toggle-btn").addEventListener("click", () => {{
      const box = document.getElementById("pf-import-box");
      if (box) box.classList.toggle("hidden");
    }});
    document.getElementById("pf-import-apply-btn").addEventListener("click", () => {{
      const ta = document.getElementById("pf-import-text");
      const msg = document.getElementById("pf-import-msg");
      try {{
        const parsed = JSON.parse((ta && ta.value) || "");
        if (!parsed || typeof parsed !== "object" || !parsed.settings || !Array.isArray(parsed.positions)) {{
          throw new Error("invalid schema");
        }}
        if (!Array.isArray(parsed.closed_trades)) parsed.closed_trades = [];
        savePortfolio(parsed);
        if (msg) msg.textContent = "✅ 読み込みました。";
        renderPortfolioTab();
        renderSignalsTab();
      }} catch (err) {{
        if (msg) msg.textContent = "⚠️ JSON形式が正しくありません。";
      }}
    }});
    document.getElementById("pf-reset-btn").addEventListener("click", function() {{
      if (this.dataset.confirm !== "1") {{
        this.dataset.confirm = "1";
        this.textContent = "もう一度押すと初期化";
        setTimeout(() => {{
          if (this.dataset.confirm === "1") {{
            this.dataset.confirm = "";
            this.textContent = "リセット";
          }}
        }}, 4000);
        return;
      }}
      this.dataset.confirm = "";
      this.textContent = "リセット";
      savePortfolio(JSON.parse(JSON.stringify(DEFAULT_PF)));
      renderPortfolioTab();
      renderSignalsTab();
      if (state.selectedCode) openDetail(state.selectedCode);
    }});
    document.getElementById("md-close").addEventListener("click", () => {{
      document.getElementById("detail-modal").classList.add("hidden");
      document.getElementById("detail-modal").classList.remove("flex");
      state.selectedCode = null;
    }});
    document.getElementById("detail-modal").addEventListener("click", e => {{
      if (e.target.id === "detail-modal") {{
        document.getElementById("md-close").click();
      }}
    }});

    window.addEventListener("themechange", () => {{
      if (state.selectedCode) {{
        const item = (DATA.signals || []).find(s => s.code === state.selectedCode);
        if (item) drawStockChart(item, item[state.horizon] || item.short || item.mid);
      }}
    }});

    // Initial render
    renderHeader();
    renderTabs();
    renderSignalsTab();
    renderPortfolioTab();
    renderThemesTab();
    renderVerificationTab();
  </script>
</body>
</html>
"""
    return html
