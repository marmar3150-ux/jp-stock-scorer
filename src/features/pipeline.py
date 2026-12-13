"""単一銘柄・ユニバース全体の特徴量生成パイプライン（厳格因果）."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.features.candlestick import compute_candlestick_features
from src.features.dow_theory import compute_dow_features
from src.features.indicators import compute_indicators


def build_stock_features(
    df: pd.DataFrame,
    params: dict[str, Any],
    benchmark_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """1銘柄分のOHLCVから全テクニカル特徴量を因果的に生成する."""
    if df.empty:
        return df.copy()

    feat = compute_indicators(df, params=params)

    dow_cfg = params.get("dow_theory", {})
    s_cfg = dow_cfg.get("short", {})
    m_cfg = dow_cfg.get("mid", {})

    dow_s = compute_dow_features(
        feat,
        left_bars=int(s_cfg.get("left_bars", 4)),
        right_bars=int(s_cfg.get("right_bars", 2)),
        min_swing_atr=float(s_cfg.get("min_swing_atr", 0.9)),
        prefix="dow_s",
    )
    dow_m = compute_dow_features(
        feat,
        left_bars=int(m_cfg.get("left_bars", 8)),
        right_bars=int(m_cfg.get("right_bars", 4)),
        min_swing_atr=float(m_cfg.get("min_swing_atr", 1.6)),
        prefix="dow_m",
    )
    cdl = compute_candlestick_features(feat)

    out = pd.concat([feat, dow_s, dow_m, cdl], axis=1)

    # 対TOPIX相対リターン (因果的: 同日または直近確定ベンチマークとの差分)
    if benchmark_df is not None and not benchmark_df.empty and "ret_20d" in benchmark_df.columns:
        b_map20 = dict(zip(benchmark_df["date"].astype(str), benchmark_df["ret_20d"]))
        b_map60 = dict(zip(benchmark_df["date"].astype(str), benchmark_df["ret_60d"]))
        b20 = out["date"].astype(str).map(b_map20)
        b60 = out["date"].astype(str).map(b_map60)
        out["rs_20d_vs_topix"] = out["ret_20d"] - b20
        out["rs_60d_vs_topix"] = out["ret_60d"] - b60
    else:
        out["rs_20d_vs_topix"] = np.nan
        out["rs_60d_vs_topix"] = np.nan

    return out
