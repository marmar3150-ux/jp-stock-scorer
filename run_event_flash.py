"""イベント初動・PTS速報レーン 単発CLI（夜間PTS時間帯・急変ニュース確認用）."""

from __future__ import annotations

import argparse
import os
from typing import Any

import pandas as pd

from src.features.pipeline import build_stock_features
from src.fetcher.event_scanner import scan_event_catalysts
from src.reporting.notifier import send_webhook_if_configured
from src.runtime import DATA_DIR, OUTPUTS_DIR, load_all_configs
from src.storage.repository import StockRepository


def run_event_flash(days_back: int = 10, notify: bool = True) -> list[dict[str, Any]]:
    params, _, stocks_list, _ = load_all_configs()
    stocks_meta = {s["code"]: s for s in stocks_list}

    db_path = DATA_DIR / "stock_system.db"
    feature_dfs: dict[str, pd.DataFrame] = {}
    if db_path.exists():
        repo = StockRepository(db_path)
        price_map = repo.load_all_prices_dict([s["code"] for s in stocks_list])
        bench_raw = price_map.get("1306.T") if "1306.T" in price_map else price_map.get("^N225")
        bench_feat = build_stock_features(bench_raw, params=params) if bench_raw is not None else None
        for code, df in price_map.items():
            feature_dfs[code] = build_stock_features(df, params=params, benchmark_df=bench_feat)

    events = scan_event_catalysts(
        feature_dfs=feature_dfs,
        stocks_meta=stocks_meta,
        days_back=days_back,
        outputs_dir=OUTPUTS_DIR,
    )

    lines = [f"⚡ **イベント初動・PTS速報 ({len(events)}テーマ検知)**"]
    for ev in events[:5]:
        lines.append(f"\n[{ev['tier_label']}] {ev['catalyst_name']} ({ev['published_jst']}, {ev['hit_count']}件)")
        lines.append(f"  📰 {ev['headline']}")
        for pp in ev["pure_plays"][:3]:
            px = f"{pp['close']:,.0f}円" if pp["close"] is not None else "—"
            pmax = f"{pp['pts_max_price']:,.0f}円" if pp["pts_max_price"] is not None else "—"
            t2 = f"{pp['t2_target_price']:,.0f}円" if pp["t2_target_price"] is not None else "—"
            lines.append(f"  ・{pp['code']} {pp['name']} | 終値 {px} → PTS上限 {pmax} / T+2目標 {t2}")

    dash_url = (
        os.environ.get("DASHBOARD_URL", "").strip()
        or "https://marmar3150-ux.github.io/jp-stock-scorer/"
    )
    lines.extend(["", f"📱 ダッシュボード: {dash_url}"])
    msg = "\n".join(lines)
    print(msg)
    (OUTPUTS_DIR / "event_flash_preview.txt").write_text(msg, encoding="utf-8")
    if notify:
        send_webhook_if_configured(msg)
    return events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="イベント初動・PTS速報スキャナー")
    parser.add_argument("--days-back", type=int, default=10)
    parser.add_argument("--no-notify", action="store_true")
    args = parser.parse_args()
    run_event_flash(days_back=args.days_back, notify=not args.no_notify)
