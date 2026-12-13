"""共通設定読み込み・ユニバース構築・セクター紐づけヘルパー."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT_DIR / "config"
DATA_DIR = ROOT_DIR / "data"
OUTPUTS_DIR = ROOT_DIR / "outputs"


def load_yaml(path: str | Path) -> dict[str, Any]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def load_all_configs(
    config_dir: Path = CONFIG_DIR,
) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[str, list[str]]]:
    params_path = config_dir / "scoring_params.yaml"
    params_text = params_path.read_text(encoding="utf-8")
    params = yaml.safe_load(params_text) or {}

    universe_raw = load_yaml(config_dir / "universe.yaml")
    stocks_list = universe_raw.get("stocks", [])
    for item in stocks_list:
        item.setdefault("market", "東P")
        item.setdefault("sector_name", "")
        item.setdefault("is_watchlist", False)
        item.setdefault("currency", "JPY")

    themes_raw = load_yaml(config_dir / "themes.yaml")
    themes_map: dict[str, list[str]] = themes_raw.get("themes", {})
    return params, params_text, stocks_list, themes_map


def resolve_best_theme_for_stock(
    code: str,
    sector_name: str,
    themes_map_by_code: dict[str, list[str]],
    flow_lookup: dict[tuple[str, str], float],
    date_str: str,
    sector_etfs: list[dict[str, Any]],
) -> tuple[float | None, str]:
    """銘柄の所属テーマ群（または業種ETF）の中から当日最も勢いのある資金流入スコアを取得する."""
    themes = themes_map_by_code.get(code, [])
    candidates: list[tuple[float, str]] = []
    for th in themes:
        sc = flow_lookup.get((date_str, th))
        if sc is not None:
            candidates.append((sc, th))

    # 業種ETFからの補完（テーマ未所属銘柄やETF自身）
    if not candidates and sector_name:
        for etf in sector_etfs:
            if etf.get("sector_name") == sector_name or sector_name in etf.get("name", ""):
                sc = flow_lookup.get((date_str, etf["name"]))
                if sc is not None:
                    candidates.append((sc, etf["name"]))

    if not candidates:
        return None, ""
    best_sc, best_name = max(candidates, key=lambda x: x[0])
    return best_sc, best_name
