"""セクター・カスタムテーマ資金流入＆日本株地合いレジーム（厳格因果計算）."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def _pct_ranks(values: list[float]) -> list[float]:
    """クロスセクションのパーセンタイル順位 (0.0..1.0) を返す."""
    n = len(values)
    if n <= 1:
        return [0.5] * n
    s = pd.Series(values, dtype=float)
    ranks = s.rank(method="average", pct=True)
    return [float(x) if np.isfinite(x) else 0.5 for x in ranks]


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def compute_sector_theme_flows(
    feature_dfs: dict[str, pd.DataFrame],
    themes_map: dict[str, list[str]],
    sector_etfs: list[dict[str, Any]],
    params: dict[str, Any],
    benchmark_code: str = "1306.T",
) -> tuple[list[dict[str, Any]], dict[tuple[str, str], float]]:
    """全取引日における22テーマ＆17業種ETFの資金流入スコアを因果的に算出する.

    Returns:
        - DB upsert用の dict リスト
        - (date, group_name) -> flow_score の高速ルックアップ辞書
    """
    opt_cfg = params.get("option_bonus", {})
    delta_thresh = float(opt_cfg.get("emerging_theme_delta_5d", 12.0))
    tr_thresh = float(opt_cfg.get("emerging_turnover_ratio", 1.15))
    min_flow_thresh = float(opt_cfg.get("emerging_min_flow_score", 58.0))

    bench_df = feature_dfs.get(benchmark_code)
    if bench_df is None or bench_df.empty:
        bench_df = feature_dfs.get("^N225")
    if bench_df is None or bench_df.empty:
        return [], {}

    # 銘柄ごとに date -> 行データ辞書を前処理
    bench_by_date: dict[str, tuple[float, float]] = {}
    for row in bench_df.itertuples(index=False):
        r5 = float(row.ret_5d) if np.isfinite(row.ret_5d) else 0.0
        r20 = float(row.ret_20d) if np.isfinite(row.ret_20d) else 0.0
        bench_by_date[str(row.date)] = (r5, r20)

    dates = sorted(bench_by_date.keys())

    # 必要カラムのみ抽出して高速参照テーブル作成
    stock_lookup: dict[str, dict[str, tuple[float, float, float, float, float]]] = {}
    for code, df in feature_dfs.items():
        if df.empty:
            continue
        dmap: dict[str, tuple[float, float, float, float, float]] = {}
        for row in df.itertuples(index=False):
            tr_ratio = (
                float(row.turnover_ratio_5_25)
                if np.isfinite(row.turnover_ratio_5_25)
                else 1.0
            )
            r5 = float(row.ret_5d) if np.isfinite(row.ret_5d) else 0.0
            r20 = float(row.ret_20d) if np.isfinite(row.ret_20d) else 0.0
            above25 = 1.0 if (np.isfinite(row.ma25) and row.close > row.ma25) else 0.0
            above5 = 1.0 if (np.isfinite(row.ma5) and row.close > row.ma5) else 0.0
            dmap[str(row.date)] = (tr_ratio, r5, r20, above25, above5)
        stock_lookup[code] = dmap

    etf_name_by_code = {item["code"]: item["name"] for item in sector_etfs}

    all_rows: list[dict[str, Any]] = []
    # (group_type, group_name) -> list of past flow_scores (因果5日前差分用)
    history_scores: dict[tuple[str, str], list[float]] = {}
    lookup_scores: dict[tuple[str, str], float] = {}

    for dt in dates:
        b_r5, b_r20 = bench_by_date[dt]

        # 1) テーマ集計
        raw_groups: list[dict[str, Any]] = []
        for theme_name, codes in themes_map.items():
            tr_vals: list[float] = []
            rel5_vals: list[float] = []
            rel20_vals: list[float] = []
            ab25_vals: list[float] = []
            for c in codes:
                rec = stock_lookup.get(c, {}).get(dt)
                if rec is None:
                    continue
                tr_ratio, r5, r20, ab25, _ = rec
                tr_vals.append(min(3.5, max(0.2, tr_ratio)))
                rel5_vals.append(r5 - b_r5)
                rel20_vals.append(r20 - b_r20)
                ab25_vals.append(ab25)
            if not tr_vals:
                continue
            raw_groups.append(
                {
                    "date": dt,
                    "group_type": "THEME",
                    "group_name": theme_name,
                    "turnover_ratio_5_25": float(np.median(tr_vals)),
                    "rel_return_5d": float(np.median(rel5_vals)),
                    "rel_return_20d": float(np.median(rel20_vals)),
                    "above_ma25_ratio": float(np.mean(ab25_vals)),
                    "stock_count": len(tr_vals),
                }
            )

        # 2) 業種ETF集計
        for etf_code, etf_name in etf_name_by_code.items():
            rec = stock_lookup.get(etf_code, {}).get(dt)
            if rec is None:
                continue
            tr_ratio, r5, r20, ab25, ab5 = rec
            breadth_proxy = 0.65 * ab25 + 0.35 * ab5
            raw_groups.append(
                {
                    "date": dt,
                    "group_type": "SECTOR_ETF",
                    "group_name": etf_name,
                    "turnover_ratio_5_25": min(3.5, max(0.2, tr_ratio)),
                    "rel_return_5d": r5 - b_r5,
                    "rel_return_20d": r20 - b_r20,
                    "above_ma25_ratio": breadth_proxy,
                    "stock_count": 1,
                }
            )

        # グループ種別ごとにクロスセクションでスコア化 (0..100)
        for gtype in ("THEME", "SECTOR_ETF"):
            sub = [g for g in raw_groups if g["group_type"] == gtype]
            if not sub:
                continue
            tr_ranks = _pct_ranks([g["turnover_ratio_5_25"] for g in sub])
            mom_raws = [0.55 * g["rel_return_5d"] + 0.45 * g["rel_return_20d"] for g in sub]
            mom_ranks = _pct_ranks(mom_raws)

            for idx, g in enumerate(sub):
                tr_abs = _clip01((g["turnover_ratio_5_25"] - 0.70) / 1.10)
                mom_abs = _clip01((mom_raws[idx] + 8.0) / 16.0)
                score = (
                    (tr_abs * 20.0 + tr_ranks[idx] * 15.0)
                    + (mom_abs * 22.0 + mom_ranks[idx] * 18.0)
                    + (g["above_ma25_ratio"] * 25.0)
                )
                score = round(min(100.0, max(0.0, score)), 2)

                key = (gtype, g["group_name"])
                hist = history_scores.setdefault(key, [])
                delta_5d = round(score - hist[-5], 2) if len(hist) >= 5 else 0.0
                hist.append(score)

                is_emerging = (
                    len(hist) >= 6
                    and delta_5d >= delta_thresh
                    and g["turnover_ratio_5_25"] >= tr_thresh
                    and score >= min_flow_thresh
                )

                g["flow_score"] = score
                g["flow_delta_5d"] = delta_5d
                g["is_emerging"] = is_emerging
                all_rows.append(g)
                lookup_scores[(dt, g["group_name"])] = score

    return all_rows, lookup_scores


def compute_market_regime_series(
    feature_dfs: dict[str, pd.DataFrame],
    params: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """日本株取引日ごとのマクロ地合いスコア (-5.0 .. +5.0) を因果的に計算する.

    米国指数(^SOX, ^IXIC, ^VIX)は時差を考慮し、必ず us_date < jp_date (前夜米国引け=当朝06:00JST確定分)
    のみを参照し、未来データ混入を厳格に防ぐ。
    """
    opt_cfg = params.get("option_bonus", {})
    r_max = float(opt_cfg.get("regime_max_bonus", 5.0))
    r_min = float(opt_cfg.get("regime_min_bonus", -5.0))

    topix_df = feature_dfs.get("1306.T")
    n225_df = feature_dfs.get("^N225")
    if topix_df is None or topix_df.empty:
        topix_df = n225_df
    if topix_df is None or topix_df.empty:
        return {}

    n225_map: dict[str, Any] = {}
    if n225_df is not None and not n225_df.empty:
        for r in n225_df.itertuples(index=False):
            n225_map[str(r.date)] = r

    sox_df = feature_dfs.get("^SOX")
    vix_df = feature_dfs.get("^VIX")
    sox_dates = sorted(str(d) for d in sox_df["date"]) if (sox_df is not None and not sox_df.empty) else []
    sox_map = {str(r.date): r for r in sox_df.itertuples(index=False)} if sox_dates else {}
    vix_dates = sorted(str(d) for d in vix_df["date"]) if (vix_df is not None and not vix_df.empty) else []
    vix_map = {str(r.date): r for r in vix_df.itertuples(index=False)} if vix_dates else {}

    out: dict[str, dict[str, Any]] = {}
    sox_ptr = -1
    vix_ptr = -1

    for r in topix_df.itertuples(index=False):
        dt = str(r.date)
        # 厳格に us_date < dt の最新米国確定終値を取得
        while sox_ptr + 1 < len(sox_dates) and sox_dates[sox_ptr + 1] < dt:
            sox_ptr += 1
        while vix_ptr + 1 < len(vix_dates) and vix_dates[vix_ptr + 1] < dt:
            vix_ptr += 1

        score = 0.0
        reasons: list[str] = []

        if np.isfinite(r.ma25) and np.isfinite(r.ma75):
            if r.close > r.ma25 > r.ma75:
                score += 2.5
                reasons.append("TOPIX上昇トレンド")
            elif r.close > r.ma25:
                score += 1.5
                reasons.append("TOPIX 25MA上")
            elif r.close < r.ma25 and r.close < r.ma75:
                score -= 2.5
                reasons.append("TOPIX調整局面")
            else:
                score -= 1.0

        r5 = float(r.ret_5d) if np.isfinite(r.ret_5d) else 0.0
        if r5 >= 1.5:
            score += 1.0
        elif r5 <= -2.5:
            score -= 1.5
            reasons.append("TOPIX短期下落")

        # 米国SOX/VIX前夜状況
        if sox_ptr >= 0:
            sox_r = sox_map[sox_dates[sox_ptr]]
            s_r1 = float(sox_r.ret_1d) if np.isfinite(sox_r.ret_1d) else 0.0
            if s_r1 >= 1.2:
                score += 1.0
                reasons.append("SOX堅調")
            elif s_r1 <= -2.5:
                score -= 1.5
                reasons.append("SOX急落警戒")

        if vix_ptr >= 0:
            vix_r = vix_map[vix_dates[vix_ptr]]
            v_c = float(vix_r.close)
            if v_c <= 18.0:
                score += 0.5
            elif v_c >= 26.0:
                score -= 1.5
                reasons.append(f"VIX高止まり({v_c:.1f})")

        clamped = round(max(r_min, min(r_max, score)), 2)
        label = "良好" if clamped >= 2.0 else ("警戒" if clamped <= -2.0 else "中立")
        out[dt] = {
            "regime_bonus": clamped,
            "regime_label": label,
            "reasons": reasons,
        }

    return out
