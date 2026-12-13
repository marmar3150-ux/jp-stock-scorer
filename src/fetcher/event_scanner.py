"""イベント初動・PTS速報レーン用 ニュースカタリストRSSスキャナー."""

from __future__ import annotations

import json
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.features.tick_size import round_to_tick
from src.runtime import CONFIG_DIR, OUTPUTS_DIR, load_yaml

TIER1_KEYWORDS = (
    "政府", "省", "庁", "国策", "閣議", "声明", "NSA", "NIST",
    "要請", "法改正", "前倒し", "補助金", "採択", "S高", "ストップ高", "急浮上",
)
TIER2_KEYWORDS = (
    "提携", "実証", "受注", "開発", "開始", "成功", "世界初", "日本初", "採用", "一斉高",
)

JST = ZoneInfo("Asia/Tokyo")


def _classify_tier(title: str) -> tuple[int, str, float]:
    if any(k in title for k in TIER1_KEYWORDS):
        return 1, "Tier1: 国策・機関声明/強材料", 7.0
    if any(k in title for k in TIER2_KEYWORDS):
        return 2, "Tier2: 提携・実証・テーマ物色", 5.0
    return 3, "Tier3: 注目テーマ報道", 3.0


def _fetch_rss_query(query: str, timeout: int = 6) -> list[dict[str, Any]]:
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=ja&gl=JP&ceid=JP:ja"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        xml_bytes = resp.read()
    root = ET.fromstring(xml_bytes)
    out: list[dict[str, Any]] = []
    for it in root.findall("./channel/item"):
        title = (it.findtext("title") or "").strip()
        link = (it.findtext("link") or "").strip()
        pub_raw = (it.findtext("pubDate") or "").strip()
        if not title or not pub_raw:
            continue
        try:
            dt = parsedate_to_datetime(pub_raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=ZoneInfo("UTC"))
            dt_jst = dt.astimezone(JST)
        except Exception:
            continue
        out.append({"title": title, "link": link, "dt_jst": dt_jst})
    return out


def _build_pts_recipe(
    code: str,
    stock_name: str,
    tier: int,
    pts_prem_pct: float,
    fdf: pd.DataFrame | None,
) -> dict[str, Any]:
    if fdf is None or fdf.empty:
        return {
            "code": code,
            "name": stock_name,
            "close": None,
            "ret_1d": None,
            "dev_ma25_pct": None,
            "pts_max_price": None,
            "t2_target_price": None,
            "fast_sl_price": None,
            "pts_note": "価格データ未取得",
        }
    last = fdf.iloc[-1]
    close = float(last["close"])
    atr = float(last.get("atr14", np.nan))
    if not np.isfinite(atr) or atr <= 0:
        atr = close * 0.04
    ret_1d = float(last.get("ret_1d", np.nan))
    dev_ma25 = float(last.get("dev_ma25_pct", 0.0))
    if not np.isfinite(dev_ma25):
        dev_ma25 = 0.0
    vol_r = float(last.get("vol_ratio_20", 1.0))
    if not np.isfinite(vol_r):
        vol_r = 1.0

    pts_max = round_to_tick(close * (1.0 + pts_prem_pct / 100.0), "JPY", "up")
    t2_tgt = round_to_tick(max(close * 1.15, close + 2.5 * atr), "JPY", "up")
    fast_sl = round_to_tick(close - 1.2 * atr, "JPY", "down")

    if dev_ma25 > 18.0:
        note = f"※25MA乖離+{dev_ma25:.1f}%過熱のためPTS飛び乗り警戒・押し目待ち (許容上限 {pts_max:,.0f}円)"
    elif dev_ma25 <= 12.0:
        note = f"初動圏(25MA乖離{dev_ma25:+.1f}%)｜PTS許容 {pts_max:,.0f}円(終値+{pts_prem_pct:.0f}%)まで｜T+1〜T+2目標 {t2_tgt:,.0f}円"
    else:
        note = f"加速中(25MA乖離{dev_ma25:+.1f}%)｜PTS許容 {pts_max:,.0f}円まで｜T+2吹き値利確 {t2_tgt:,.0f}円"

    return {
        "code": code,
        "name": stock_name,
        "close": round(close, 1),
        "ret_1d": round(ret_1d, 2) if np.isfinite(ret_1d) else None,
        "dev_ma25_pct": round(dev_ma25, 1),
        "vol_ratio_20": round(vol_r, 2),
        "pts_max_price": pts_max,
        "t2_target_price": t2_tgt,
        "fast_sl_price": fast_sl,
        "pts_note": note,
    }


def scan_event_catalysts(
    feature_dfs: dict[str, pd.DataFrame] | None = None,
    stocks_meta: dict[str, dict[str, Any]] | None = None,
    days_back: int = 10,
    config_dir: Path = CONFIG_DIR,
    outputs_dir: Path = OUTPUTS_DIR,
    use_cache_on_error: bool = True,
) -> list[dict[str, Any]]:
    """event_catalysts辞書に沿ってRSSニュースを収集し、PTS・T+2速報リストを返す."""
    themes_raw = load_yaml(config_dir / "themes.yaml")
    catalysts_cfg: dict[str, dict[str, Any]] = themes_raw.get("event_catalysts", {})
    if stocks_meta is None:
        uni_raw = load_yaml(config_dir / "universe.yaml")
        stocks_meta = {s["code"]: s for s in uni_raw.get("stocks", [])}

    feature_dfs = feature_dfs or {}
    cache_path = outputs_dir / "event_flash_latest.json"
    if not catalysts_cfg:
        return []

    now_jst = datetime.now(JST)
    cutoff = now_jst - timedelta(days=days_back)

    fetched_map: dict[str, list[dict[str, Any]]] = {}
    fetch_ok = False
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {
            pool.submit(_fetch_rss_query, str(cfg.get("query", ""))): name
            for name, cfg in catalysts_cfg.items()
            if cfg.get("query")
        }
        for fut in as_completed(futs):
            cat_name = futs[fut]
            try:
                fetched_map[cat_name] = fut.result()
                fetch_ok = True
            except Exception:
                fetched_map[cat_name] = []

    if not fetch_ok and use_cache_on_error and cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            return []

    events: list[dict[str, Any]] = []
    for cat_name, cfg in catalysts_cfg.items():
        items = fetched_map.get(cat_name, [])
        kws = [str(k).lower() for k in cfg.get("keywords", [])]
        matched: list[dict[str, Any]] = []
        for it in items:
            if it["dt_jst"] < cutoff:
                continue
            tl = it["title"].lower()
            if kws and not any(kw in tl for kw in kws):
                continue
            tier, tier_label, prem = _classify_tier(it["title"])
            matched.append(
                {
                    "title": it["title"],
                    "link": it["link"],
                    "published_jst": it["dt_jst"].strftime("%Y-%m-%d %H:%M JST"),
                    "pub_epoch": it["dt_jst"].timestamp(),
                    "tier": tier,
                    "tier_label": tier_label,
                    "pts_prem_pct": prem,
                }
            )
        if not matched:
            continue

        matched.sort(key=lambda x: (x["tier"], -x["pub_epoch"]))
        top = matched[0]
        pure_plays = []
        for c in cfg.get("pure_play_codes", [])[:4]:
            s_name = stocks_meta.get(c, {}).get("name", c)
            pure_plays.append(
                _build_pts_recipe(
                    code=c,
                    stock_name=s_name,
                    tier=top["tier"],
                    pts_prem_pct=top["pts_prem_pct"],
                    fdf=feature_dfs.get(c),
                )
            )

        events.append(
            {
                "catalyst_name": cat_name,
                "theme": cfg.get("theme", cat_name),
                "tier": top["tier"],
                "tier_label": top["tier_label"],
                "pts_prem_pct": top["pts_prem_pct"],
                "headline": top["title"],
                "headline_link": top["link"],
                "published_jst": top["published_jst"],
                "pub_epoch": top["pub_epoch"],
                "hit_count": len(matched),
                "headlines": [
                    {
                        "title": h["title"],
                        "published_jst": h["published_jst"],
                        "tier_label": h["tier_label"],
                        "link": h["link"],
                    }
                    for h in matched[:3]
                ],
                "pure_plays": pure_plays,
                "exit_rule": "PTS許容上限内で打診 → T+1〜T+2(翌々営業日)吹き値(+15%〜+2.5ATR)利確 / 伸び悩み時はT+2引け撤退",
            }
        )

    events.sort(key=lambda x: (x["tier"], -x["pub_epoch"]))
    events = events[:8]

    outputs_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(events, ensure_ascii=False, indent=2), encoding="utf-8")
    return events
