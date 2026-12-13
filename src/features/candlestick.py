"""酒田五法・プライスアクション ＆ 合成5日足（疑似週足）検出モジュール."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_candlestick_features(df: pd.DataFrame) -> pd.DataFrame:
    """日足および直近5本合成足からプライスアクション・シグナルを因果的に検出する."""
    n = len(df)
    o = df["open"].astype(float).to_numpy()
    h = df["high"].astype(float).to_numpy()
    l = df["low"].astype(float).to_numpy()
    c = df["close"].astype(float).to_numpy()
    atr = (
        df["atr14"].astype(float).to_numpy()
        if "atr14" in df.columns
        else np.full(n, np.nan)
    )

    bullish_hammer = np.zeros(n, dtype=bool)
    bullish_engulfing = np.zeros(n, dtype=bool)
    morning_star = np.zeros(n, dtype=bool)
    piercing_line = np.zeros(n, dtype=bool)
    three_white_soldiers = np.zeros(n, dtype=bool)
    falling_knife = np.zeros(n, dtype=bool)
    shooting_star = np.zeros(n, dtype=bool)

    weekly_hammer = np.zeros(n, dtype=bool)
    weekly_bullish_engulfing = np.zeros(n, dtype=bool)
    weekly_strong_close = np.zeros(n, dtype=bool)
    pattern_label = [""] * n

    for t in range(n):
        rng = h[t] - l[t]
        if rng <= 0:
            continue
        body = abs(c[t] - o[t])
        upper_wick = h[t] - max(o[t], c[t])
        lower_wick = min(o[t], c[t]) - l[t]
        atr_t = atr[t] if (np.isfinite(atr[t]) and atr[t] > 0) else rng
        is_bull = c[t] > o[t]
        is_bear = c[t] < o[t]
        close_pos = (c[t] - l[t]) / rng

        labels: list[str] = []

        # 1. 下ヒゲ陽線 / カラカサ (Hammer / Bullish Pin Bar)
        if (
            lower_wick >= 1.8 * max(body, rng * 0.12)
            and lower_wick >= 0.45 * rng
            and upper_wick <= 0.25 * rng
            and close_pos >= 0.60
            and rng >= 0.55 * atr_t
        ):
            bullish_hammer[t] = True
            labels.append("下ヒゲ反発")

        # 2. 陽の包み足 (Bullish Engulfing)
        if t >= 1:
            prev_bear = c[t - 1] < o[t - 1]
            prev_body = abs(c[t - 1] - o[t - 1])
            if (
                prev_bear
                and is_bull
                and prev_body >= 0.25 * atr_t
                and o[t] <= c[t - 1] * 1.004
                and c[t] >= o[t - 1]
                and body > prev_body
            ):
                bullish_engulfing[t] = True
                labels.append("陽の包み足")

            # 3. 切り込み線 (Piercing Line)
            mid_prev = (o[t - 1] + c[t - 1]) / 2.0
            if (
                prev_bear
                and is_bull
                and prev_body >= 0.5 * atr_t
                and o[t] < c[t - 1]
                and c[t] > mid_prev
                and c[t] < o[t - 1]
            ):
                piercing_line[t] = True
                labels.append("切り込み線")

        # 4. 明けの明星 (Morning Star)
        if t >= 2:
            b0 = o[t - 2] - c[t - 2]  # 陰線幅
            b1 = abs(c[t - 1] - o[t - 1])  # 小実体
            b2 = c[t] - o[t]  # 陽線幅
            if (
                b0 >= 0.5 * atr_t
                and b1 <= 0.35 * b0
                and max(o[t - 1], c[t - 1]) <= c[t - 2] + 0.2 * atr_t
                and b2 >= 0.45 * atr_t
                and c[t] >= (o[t - 2] + c[t - 2]) / 2.0
            ):
                morning_star[t] = True
                labels.append("明けの明星")

        # 5. 赤三兵 / 3連続陽線上昇初動
        if t >= 2:
            if (
                c[t - 2] > o[t - 2]
                and c[t - 1] > o[t - 1]
                and c[t] > o[t]
                and c[t] > c[t - 1] > c[t - 2]
                and o[t] >= o[t - 1]
                and o[t - 1] >= o[t - 2]
            ):
                three_white_soldiers[t] = True
                labels.append("赤三兵")

        # 6. 危険シグナル: 大陰線安値引け (落ちるナイフ)
        if is_bear and body >= 0.85 * atr_t and close_pos <= 0.25:
            falling_knife[t] = True
            labels.append("⚠️大陰線安値引け")

        # 7. 危険シグナル: 長上ヒゲ陰線 / 上値拒絶
        if upper_wick >= 0.48 * rng and upper_wick >= 1.8 * max(body, rng * 0.1) and close_pos <= 0.40:
            shooting_star[t] = True
            labels.append("⚠️長上ヒゲ警戒")

        # 8. 合成5日足（疑似週足）パターン [t-4..t]
        if t >= 4:
            w_o = o[t - 4]
            w_h = float(np.max(h[t - 4 : t + 1]))
            w_l = float(np.min(l[t - 4 : t + 1]))
            w_c = c[t]
            w_rng = w_h - w_l
            if w_rng > 0:
                w_body = abs(w_c - w_o)
                w_lower = min(w_o, w_c) - w_l
                w_pos = (w_c - w_l) / w_rng
                if w_c > w_o and w_pos >= 0.68:
                    weekly_strong_close[t] = True
                if w_lower >= 0.42 * w_rng and w_pos >= 0.60 and w_c >= w_o:
                    weekly_hammer[t] = True
                if t >= 9:
                    pw_o = o[t - 9]
                    pw_c = c[t - 5]
                    if pw_c < pw_o and w_c > w_o and w_o <= pw_c * 1.01 and w_c >= pw_o:
                        weekly_bullish_engulfing[t] = True

        pattern_label[t] = " / ".join(labels) if labels else "通常足"

    return pd.DataFrame(
        {
            "cdl_hammer": bullish_hammer,
            "cdl_engulfing": bullish_engulfing,
            "cdl_morning_star": morning_star,
            "cdl_piercing": piercing_line,
            "cdl_three_soldiers": three_white_soldiers,
            "cdl_falling_knife": falling_knife,
            "cdl_shooting_star": shooting_star,
            "cdl_weekly_hammer": weekly_hammer,
            "cdl_weekly_engulfing": weekly_bullish_engulfing,
            "cdl_weekly_strong": weekly_strong_close,
            "cdl_label": pattern_label,
        }
    )
