"""厳格因果（ゼロ・ルックアヘッド）テクニカル指標計算モジュール."""

from __future__ import annotations

import numpy as np
import pandas as pd


def sanitize_ohlcv_causal(
    df: pd.DataFrame,
    drop_ratio: float = 0.45,
    spike_ratio: float = 2.20,
    max_glitch_bars: int = 3,
) -> pd.DataFrame:
    """Yahoo Finance等の一時的な分割ノイズ・異常スパイクを厳格因果で平滑化する.

    時刻 i においては [0..i] の情報のみを参照し、未来データを一切使わない。
    1〜max_glitch_bars営業日以内の一時異常値は直前の正常終値でフラット補完する一方、
    未調整の永続的な株式分割・併合(max_glitch_bars超過かつ前日比が整合的)では新水準へ移行する。
    """
    if df.empty or len(df) <= 1:
        return df.copy().reset_index(drop=True)

    out = df.copy().reset_index(drop=True)
    opens = out["open"].to_numpy(dtype=float, copy=True)
    highs = out["high"].to_numpy(dtype=float, copy=True)
    lows = out["low"].to_numpy(dtype=float, copy=True)
    closes = out["close"].to_numpy(dtype=float, copy=True)
    raw_c = closes.copy()
    has_vol = "volume" in out.columns
    vols = out["volume"].to_numpy(dtype=float, copy=True) if has_vol else np.zeros(len(out), dtype=float)
    raw_v = vols.copy()
    has_to = "turnover" in out.columns
    turnovers = out["turnover"].to_numpy(dtype=float, copy=True) if has_to else None

    first_valid = -1
    for idx, val in enumerate(raw_c):
        if np.isfinite(val) and val > 0.0:
            first_valid = idx
            break
    if first_valid < 0:
        return out

    last_valid_c = float(raw_c[first_valid])
    last_valid_v = float(raw_v[first_valid]) if np.isfinite(raw_v[first_valid]) else 0.0
    streak = 0

    for i in range(first_valid + 1, len(out)):
        c = float(raw_c[i])
        if not np.isfinite(c) or c <= 0.0:
            opens[i] = last_valid_c
            highs[i] = last_valid_c
            lows[i] = last_valid_c
            closes[i] = last_valid_c
            if has_vol:
                vols[i] = last_valid_v
            if turnovers is not None:
                turnovers[i] = last_valid_c * last_valid_v
            streak += 1
            continue

        ratio = c / last_valid_c
        is_extreme = (ratio <= drop_ratio) or (ratio >= spike_ratio)
        if not is_extreme:
            streak = 0
            last_valid_c = c
            if np.isfinite(raw_v[i]):
                last_valid_v = float(raw_v[i])
            if not np.isfinite(opens[i]) or opens[i] <= 0.0 or opens[i] < c * drop_ratio or opens[i] > c * spike_ratio:
                opens[i] = c
            if not np.isfinite(lows[i]) or lows[i] <= 0.0 or lows[i] < c * drop_ratio:
                lows[i] = min(c, opens[i])
            if not np.isfinite(highs[i]) or highs[i] > c * spike_ratio:
                highs[i] = max(c, opens[i])
            continue

        streak += 1
        prev_raw_c = float(raw_c[i - 1])
        step_consistent = (
            np.isfinite(prev_raw_c)
            and prev_raw_c > 0.0
            and (drop_ratio < (c / prev_raw_c) < spike_ratio)
        )
        if streak > max_glitch_bars and step_consistent:
            streak = 0
            last_valid_c = c
            if np.isfinite(raw_v[i]):
                last_valid_v = float(raw_v[i])
            if not np.isfinite(opens[i]) or opens[i] <= 0.0 or opens[i] < c * drop_ratio or opens[i] > c * spike_ratio:
                opens[i] = c
            if not np.isfinite(lows[i]) or lows[i] <= 0.0 or lows[i] < c * drop_ratio:
                lows[i] = min(c, opens[i])
            if not np.isfinite(highs[i]) or highs[i] > c * spike_ratio:
                highs[i] = max(c, opens[i])
            continue

        opens[i] = last_valid_c
        highs[i] = last_valid_c
        lows[i] = last_valid_c
        closes[i] = last_valid_c
        if has_vol:
            vols[i] = last_valid_v
        if turnovers is not None:
            turnovers[i] = last_valid_c * last_valid_v

    out["open"] = opens
    out["high"] = highs
    out["low"] = lows
    out["close"] = closes
    if has_vol:
        out["volume"] = vols
    if turnovers is not None:
        out["turnover"] = turnovers
    return out


def compute_indicators(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """日足OHLCVから因果的テクニカル指標を計算して追加したDataFrameを返す.

    すべての指標は時刻 t において [0..t] のデータのみを参照し、未来データを一切使用しない。
    """
    if df.empty:
        return df.copy()

    out = sanitize_ohlcv_causal(df)
    ind_cfg = (params or {}).get("indicators", {})
    ma_windows = ind_cfg.get("ma_windows", [5, 25, 75, 200])
    slope_lb = int(ind_cfg.get("slope_lookback", 5))
    bb_win = int(ind_cfg.get("bb_window", 20))
    bb_squeeze_lb = int(ind_cfg.get("bb_squeeze_lookback", 60))
    atr_win = int(ind_cfg.get("atr_window", 14))
    rsi_win = int(ind_cfg.get("rsi_window", 14))
    vol_win = int(ind_cfg.get("volume_window", 20))

    close = out["close"].astype(float)
    high = out["high"].astype(float)
    low = out["low"].astype(float)
    open_p = out["open"].astype(float)
    vol = out["volume"].astype(float)
    turnover = out["turnover"].astype(float)

    # 1. 移動平均線と傾き・乖離率
    for w in ma_windows:
        col = f"ma{w}"
        ma = close.rolling(w, min_periods=w).mean()
        out[col] = ma
        out[f"{col}_slope"] = (ma - ma.shift(slope_lb)) / ma.shift(slope_lb).replace(0.0, np.nan)
        out[f"dev_{col}_pct"] = ((close / ma.replace(0.0, np.nan)) - 1.0) * 100.0

    # 2. ボリンジャーバンド (母標準偏差 ddof=0)
    bb_mid = close.rolling(bb_win, min_periods=bb_win).mean()
    bb_std = close.rolling(bb_win, min_periods=bb_win).std(ddof=0)
    out["bb_mid"] = bb_mid
    out["bb_std"] = bb_std
    out["bb_upper1_5"] = bb_mid + 1.5 * bb_std
    out["bb_upper2"] = bb_mid + 2.0 * bb_std
    out["bb_lower1_5"] = bb_mid - 1.5 * bb_std
    out["bb_lower2"] = bb_mid - 2.0 * bb_std
    out["bb_z"] = (close - bb_mid) / bb_std.replace(0.0, np.nan)
    bb_width = (4.0 * bb_std) / bb_mid.replace(0.0, np.nan)
    out["bb_width"] = bb_width

    # 因果的 60日スクイーズ・パーセンタイル順位 (t時点の値が[t-59..t]中で何%順位か)
    def _causal_pct_rank(arr: np.ndarray) -> float:
        valid = arr[~np.isnan(arr)]
        if len(valid) < 20:
            return np.nan
        last = arr[-1]
        if np.isnan(last):
            return np.nan
        return float(np.sum(valid <= last) / len(valid) * 100.0)

    out["bb_width_pct_rank"] = bb_width.rolling(bb_squeeze_lb, min_periods=20).apply(
        _causal_pct_rank, raw=True
    )

    # 3. Wilder ATR(14) & RSI(14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.ewm(alpha=1.0 / atr_win, min_periods=atr_win, adjust=False).mean()
    out["atr14"] = atr14
    out["atr_pct"] = (atr14 / close.replace(0.0, np.nan)) * 100.0

    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_win, min_periods=rsi_win, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_win, min_periods=rsi_win, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    out["rsi14"] = np.where(avg_loss == 0.0, 100.0, 100.0 - (100.0 / (1.0 + rs)))

    # 4. 出来高・売買代金・需給バランス
    vol_sma20 = vol.rolling(vol_win, min_periods=10).mean()
    out["vol_sma20"] = vol_sma20
    out["vol_ratio_20"] = vol / vol_sma20.replace(0.0, np.nan)
    out["avg_turnover_5d"] = turnover.rolling(5, min_periods=3).mean()
    out["avg_turnover_25d"] = turnover.rolling(25, min_periods=10).mean()
    out["turnover_ratio_5_25"] = out["avg_turnover_5d"] / out["avg_turnover_25d"].replace(
        0.0, np.nan
    )

    up_vol = np.where(close > prev_close, vol, 0.0)
    down_vol = np.where(close < prev_close, vol, 0.0)
    up_sum = pd.Series(up_vol).rolling(vol_win, min_periods=10).sum()
    down_sum = pd.Series(down_vol).rolling(vol_win, min_periods=10).sum()
    out["up_down_vol_ratio_20"] = (up_sum / down_sum.replace(0.0, np.nan)).clip(0.2, 5.0).fillna(1.0)

    # 5. 過去レンジ高値/安値 (当日を含めない shift(1) 基準)
    out["high_20d_prev"] = high.shift(1).rolling(20, min_periods=10).max()
    out["high_60d_prev"] = high.shift(1).rolling(60, min_periods=20).max()
    out["low_20d_prev"] = low.shift(1).rolling(20, min_periods=10).min()

    # 6. リターン
    out["ret_1d"] = close.pct_change(1) * 100.0
    out["ret_5d"] = close.pct_change(5) * 100.0
    out["ret_20d"] = close.pct_change(20) * 100.0
    out["ret_60d"] = close.pct_change(60) * 100.0

    # ローソク足補助統計
    rng = (high - low).replace(0.0, np.nan)
    out["candle_body_pct_rng"] = (close - open_p).abs() / rng
    out["close_pos_in_rng"] = (close - low) / rng

    return out
