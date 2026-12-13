"""フォワード答え合わせ・因果バックテスト評価エンジン."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def evaluate_signal_against_future(
    df: pd.DataFrame,
    signal_idx: int,
    signal_close: float,
    tp_price: float,
    sl_price: float,
    horizon: str,
    params: dict[str, Any],
    arrays: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """判定日インデックス signal_idx の翌日以降の株価推移で勝敗・MFE/MAE・固定日数を判定する.

    - エントリー価格は翌日始値 (Open[t+1])
    - 同日にTPとSL両方到達時は保守的に LOSS_SL 優先
    - ギャップアップしすぎ / ギャップダウンSL割れ時は SKIPPED_GAP として分離
    - ギャップを跨いだSL/TP約定は始値約定（スリッページ考慮）で現実的に計算
    """
    ev_cfg = params.get("evaluation", {})
    h_key = "short" if horizon == "SHORT" else "mid"
    max_bars = int(ev_cfg.get(h_key, {}).get("max_holding_bars", 10 if h_key == "short" else 30))
    gap_frac = float(ev_cfg.get("gap_skip_tp_fraction", 0.40))
    gap_down_sl_skip = bool(ev_cfg.get("gap_down_sl_skip", True))
    conflict_rule = str(ev_cfg.get("same_bar_conflict", "LOSS_SL"))

    if arrays is None:
        dates = df["date"].to_numpy()
        opens = df["open"].to_numpy(dtype=float)
        highs = df["high"].to_numpy(dtype=float)
        lows = df["low"].to_numpy(dtype=float)
        closes = df["close"].to_numpy(dtype=float)
    else:
        dates, opens, highs, lows, closes = arrays

    n = len(dates)
    if signal_idx + 1 >= n:
        return {
            "actual_entry_date": None,
            "actual_entry_open": None,
            "status": "PENDING",
            "exit_date": None,
            "exit_price": None,
            "holding_days": 0,
            "return_pct": None,
            "r_multiple": None,
            "ret_5d_pct": None,
            "ret_10d_pct": None,
            "ret_20d_pct": None,
            "mfe_pct": None,
            "mae_pct": None,
        }

    start_idx = signal_idx + 1
    end_idx = min(n, start_idx + max_bars)
    fut_len = end_idx - start_idx

    entry_date = str(dates[start_idx])
    entry_open = float(opens[start_idx])

    gap_ceiling = signal_close + gap_frac * max(tp_price - signal_close, 0.0)
    if entry_open >= gap_ceiling or (gap_down_sl_skip and entry_open <= sl_price):
        return {
            "actual_entry_date": entry_date,
            "actual_entry_open": round(entry_open, 4),
            "status": "SKIPPED_GAP",
            "exit_date": entry_date,
            "exit_price": round(entry_open, 4),
            "holding_days": 0,
            "return_pct": 0.0,
            "r_multiple": 0.0,
            "ret_5d_pct": None,
            "ret_10d_pct": None,
            "ret_20d_pct": None,
            "mfe_pct": None,
            "mae_pct": None,
        }

    be_trig_pct = float(ev_cfg.get(h_key, {}).get("breakeven_trigger_pct", 0.0))
    be_lock_pct = float(ev_cfg.get(h_key, {}).get("breakeven_lock_pct", 0.2))

    risk_per_share = max(entry_open - sl_price, entry_open * 0.005)
    active_sl = sl_price
    best_high = entry_open
    worst_low = entry_open

    ret_5d = None
    ret_10d = None
    ret_20d = None

    for k in range(fut_len):
        idx = start_idx + k
        b_date = str(dates[idx])
        b_open = float(opens[idx])
        b_high = float(highs[idx])
        b_low = float(lows[idx])
        b_close = float(closes[idx])
        hold_days = k + 1

        if b_high > best_high:
            best_high = b_high
        if b_low < worst_low:
            worst_low = b_low

        if hold_days == 5:
            ret_5d = round((b_close / entry_open - 1.0) * 100.0, 2)
        elif hold_days == 10:
            ret_10d = round((b_close / entry_open - 1.0) * 100.0, 2)
        elif hold_days == 20:
            ret_20d = round((b_close / entry_open - 1.0) * 100.0, 2)

        hit_sl = b_low <= active_sl
        hit_tp = b_high >= tp_price

        if hit_sl and hit_tp:
            exit_px = b_open if (k >= 1 and b_open <= active_sl) else active_sl
            ret_pct = (exit_px / entry_open - 1.0) * 100.0
            r_mult = (exit_px - entry_open) / risk_per_share
            if active_sl > sl_price and exit_px >= entry_open:
                status = "TIME_EXIT"
            else:
                status = "LOSS_SL" if conflict_rule == "LOSS_SL" else "AMBIGUOUS"
            return {
                "actual_entry_date": entry_date,
                "actual_entry_open": round(entry_open, 4),
                "status": status,
                "exit_date": b_date,
                "exit_price": round(exit_px, 4),
                "holding_days": hold_days,
                "return_pct": round(ret_pct, 2),
                "r_multiple": round(r_mult, 2),
                "ret_5d_pct": ret_5d,
                "ret_10d_pct": ret_10d,
                "ret_20d_pct": ret_20d,
                "mfe_pct": round((best_high / entry_open - 1.0) * 100.0, 2),
                "mae_pct": round((worst_low / entry_open - 1.0) * 100.0, 2),
            }

        if hit_sl:
            exit_px = b_open if (k >= 1 and b_open <= active_sl) else active_sl
            ret_pct = (exit_px / entry_open - 1.0) * 100.0
            r_mult = (exit_px - entry_open) / risk_per_share
            status = "TIME_EXIT" if (active_sl > sl_price and exit_px >= entry_open) else "LOSS_SL"
            return {
                "actual_entry_date": entry_date,
                "actual_entry_open": round(entry_open, 4),
                "status": status,
                "exit_date": b_date,
                "exit_price": round(exit_px, 4),
                "holding_days": hold_days,
                "return_pct": round(ret_pct, 2),
                "r_multiple": round(r_mult, 2),
                "ret_5d_pct": ret_5d,
                "ret_10d_pct": ret_10d,
                "ret_20d_pct": ret_20d,
                "mfe_pct": round((best_high / entry_open - 1.0) * 100.0, 2),
                "mae_pct": round((worst_low / entry_open - 1.0) * 100.0, 2),
            }

        if hit_tp:
            exit_px = b_open if (k >= 1 and b_open >= tp_price) else tp_price
            ret_pct = (exit_px / entry_open - 1.0) * 100.0
            r_mult = (exit_px - entry_open) / risk_per_share
            return {
                "actual_entry_date": entry_date,
                "actual_entry_open": round(entry_open, 4),
                "status": "WIN_TP",
                "exit_date": b_date,
                "exit_price": round(exit_px, 4),
                "holding_days": hold_days,
                "return_pct": round(ret_pct, 2),
                "r_multiple": round(r_mult, 2),
                "ret_5d_pct": ret_5d,
                "ret_10d_pct": ret_10d,
                "ret_20d_pct": ret_20d,
                "mfe_pct": round((best_high / entry_open - 1.0) * 100.0, 2),
                "mae_pct": round((worst_low / entry_open - 1.0) * 100.0, 2),
            }

        # 因果厳守: 当日(k)の高値で建値発動を満たしても、引き上げ後のactive_sl適用は翌営業日(k+1)以降
        if be_trig_pct > 0.0 and best_high >= entry_open * (1.0 + be_trig_pct / 100.0):
            active_sl = max(active_sl, entry_open * (1.0 + be_lock_pct / 100.0))

    # 期限到達または保有中
    last_idx = end_idx - 1
    last_close = float(closes[last_idx])
    last_date = str(dates[last_idx])
    ret_pct = (last_close / entry_open - 1.0) * 100.0
    r_mult = (last_close - entry_open) / risk_per_share
    is_expired = fut_len >= max_bars

    return {
        "actual_entry_date": entry_date,
        "actual_entry_open": round(entry_open, 4),
        "status": "TIME_EXIT" if is_expired else "PENDING",
        "exit_date": last_date if is_expired else None,
        "exit_price": round(last_close, 4),
        "holding_days": fut_len,
        "return_pct": round(ret_pct, 2),
        "r_multiple": round(r_mult, 2),
        "ret_5d_pct": ret_5d,
        "ret_10d_pct": ret_10d,
        "ret_20d_pct": ret_20d,
        "mfe_pct": round((best_high / entry_open - 1.0) * 100.0, 2),
        "mae_pct": round((worst_low / entry_open - 1.0) * 100.0, 2),
    }
