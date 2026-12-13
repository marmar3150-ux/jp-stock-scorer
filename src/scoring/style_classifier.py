"""スタイルタグ自動分類モジュール（スコア・ランクとは完全独立）."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


STYLE_LABELS = {
    "DIP_BUY": "押し目・安値拾い型",
    "REVERSAL": "トレンド転換型",
    "BREAKOUT": "高値ブレイク型",
}


def _finite(val: Any, default: float = np.nan) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def classify_style(
    row: pd.Series | Any,
    prev_row: pd.Series | Any | None = None,
    params: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """チャート局面を客観的に3スタイルへ分類する（加点・減点要素には使わない）."""
    cfg = (params or {}).get("style_classifier", {})
    near_high_atr = float(cfg.get("breakout_near_high_atr", 0.25))
    bb_z_min = float(cfg.get("breakout_bb_z_min", 1.35))
    dip_dev_max = float(cfg.get("dip_dev_ma25_max_pct", 4.0))
    dip_dev_min = float(cfg.get("dip_dev_ma25_min_pct", -12.0))
    rev_ma75_tol = float(cfg.get("reversal_below_ma75_tol", 1.02))

    close = _finite(getattr(row, "close", np.nan))
    open_p = _finite(getattr(row, "open", np.nan))
    low = _finite(getattr(row, "low", np.nan))
    ma5 = _finite(getattr(row, "ma5", np.nan))
    ma25 = _finite(getattr(row, "ma25", np.nan))
    ma75 = _finite(getattr(row, "ma75", np.nan))
    ma25_slope = _finite(getattr(row, "ma25_slope", np.nan), 0.0)
    ma75_slope = _finite(getattr(row, "ma75_slope", np.nan), 0.0)
    dev_ma25 = _finite(getattr(row, "dev_ma25_pct", np.nan), 0.0)
    bb_mid = _finite(getattr(row, "bb_mid", np.nan))
    bb_z = _finite(getattr(row, "bb_z", np.nan), 0.0)
    atr14 = _finite(getattr(row, "atr14", np.nan), close * 0.02 if np.isfinite(close) else 1.0)
    high_20d_prev = _finite(getattr(row, "high_20d_prev", np.nan))
    dow_s_sh1 = _finite(getattr(row, "dow_s_sh1", np.nan))
    dow_s_sl1 = _finite(getattr(row, "dow_s_sl1", np.nan))
    dow_s_sl2 = _finite(getattr(row, "dow_s_sl2", np.nan))
    dow_s_trend = str(getattr(row, "dow_s_trend", "RANGE"))
    dow_m_trend = str(getattr(row, "dow_m_trend", "RANGE"))
    dow_s_bo = bool(getattr(row, "dow_s_breakout", False))

    # 1. 高値ブレイク型 (BREAKOUT)
    is_sh1_break = dow_s_bo or (
        np.isfinite(dow_s_sh1)
        and close > dow_s_sh1
        and (close - dow_s_sh1) <= 1.2 * atr14
        and np.isfinite(ma25)
        and close >= ma25
    )
    is_20d_break = np.isfinite(high_20d_prev) and close > high_20d_prev and close >= ma25
    is_bb_expansion = (
        bb_z >= bb_z_min
        and np.isfinite(ma5)
        and np.isfinite(ma25)
        and ma5 >= ma25
        and close >= ma25
        and close >= open_p
        and dev_ma25 > 2.5
    )
    is_near_sh1_push = (
        np.isfinite(dow_s_sh1)
        and dow_s_sh1 >= close
        and (dow_s_sh1 - close) <= near_high_atr * atr14
        and dev_ma25 > 1.5
        and ma5 >= ma25
    )

    if is_sh1_break or is_20d_break or is_bb_expansion or is_near_sh1_push:
        return "BREAKOUT", STYLE_LABELS["BREAKOUT"]

    # 2. 押し目・安値拾い型 (DIP_BUY)
    # 中長期の基調が崩れていない（上昇・横ばい基調）中での短期調整・反発ゾーン
    baseline_intact = (
        dow_s_trend in ("UPTREND", "HIGHER_LOW")
        or dow_m_trend in ("UPTREND", "HIGHER_LOW")
        or ma25_slope >= -0.003
        or ma75_slope >= 0.0
        or (np.isfinite(ma75) and close >= ma75 * 0.98)
    )
    in_pullback_zone = (
        dip_dev_min <= dev_ma25 <= dip_dev_max
        and (
            (np.isfinite(ma5) and close <= ma5 * 1.015)
            or (np.isfinite(bb_mid) and low <= bb_mid * 1.015)
            or dev_ma25 <= 2.2
        )
    )
    if baseline_intact and in_pullback_zone:
        return "DIP_BUY", STYLE_LABELS["DIP_BUY"]

    # 3. トレンド転換型 (REVERSAL)
    # 下落トレンド/75MA下/逆配列から安値切り上げ・25MA奪還・売られすぎ回帰を狙う初動
    from_lower_base = (
        (np.isfinite(ma75) and close < ma75 * rev_ma75_tol)
        or (np.isfinite(ma25) and np.isfinite(ma75) and ma25 < ma75)
        or dow_m_trend == "DOWNTREND"
        or dev_ma25 < dip_dev_min
    )
    turning_signals = (
        (np.isfinite(dow_s_sl1) and np.isfinite(dow_s_sl2) and dow_s_sl1 > dow_s_sl2)
        or (np.isfinite(ma25) and close > ma25)
        or (bb_z >= -1.6 and (prev_row is not None and _finite(getattr(prev_row, "bb_z", 0.0)) < -1.5))
        or close > open_p
    )
    if from_lower_base and turning_signals:
        return "REVERSAL", STYLE_LABELS["REVERSAL"]

    # フォールバック整理
    if np.isfinite(ma25) and np.isfinite(ma75) and ma25 >= ma75 and dev_ma25 <= dip_dev_max:
        return "DIP_BUY", STYLE_LABELS["DIP_BUY"]
    if dev_ma25 > dip_dev_max:
        return "BREAKOUT", STYLE_LABELS["BREAKOUT"]
    return "REVERSAL", STYLE_LABELS["REVERSAL"]
