"""厳格因果（ゼロ・ルックアヘッド）ダウ理論スイングハイ・スイングロー検出モジュール."""

from __future__ import annotations

import math
import numpy as np
import pandas as pd


def compute_dow_features(
    df: pd.DataFrame,
    left_bars: int = 4,
    right_bars: int = 2,
    min_swing_atr: float = 0.9,
    prefix: str = "dow_s",
) -> pd.DataFrame:
    """右側確認ラグを厳守した因果的ダウ理論ピボット検出・トレンド判定.

    時刻 t では p = t - right_bars 以前のみを確定候補とし、[p-left_bars .. t] のみ参照する。
    そのため df.iloc[:t+1] に対する結果と df 全体の t 番目の結果が完全に一致する。
    """
    n = len(df)
    opens = df["open"].astype(float).to_numpy()
    highs = df["high"].astype(float).to_numpy()
    lows = df["low"].astype(float).to_numpy()
    closes = df["close"].astype(float).to_numpy()
    atrs = (
        df["atr14"].astype(float).to_numpy()
        if "atr14" in df.columns
        else np.full(n, np.nan, dtype=float)
    )

    sh1_arr = np.full(n, np.nan)
    sh1_idx_arr = np.full(n, -1, dtype=int)
    sh2_arr = np.full(n, np.nan)
    sl1_arr = np.full(n, np.nan)
    sl1_idx_arr = np.full(n, -1, dtype=int)
    sl2_arr = np.full(n, np.nan)
    trend_arr = ["RANGE"] * n
    breakout_arr = np.zeros(n, dtype=bool)
    dt_warn_arr = np.zeros(n, dtype=bool)
    hs_warn_arr = np.zeros(n, dtype=bool)
    db_bo_arr = np.zeros(n, dtype=bool)
    dist_sl1_atr = np.full(n, np.nan)
    dist_sh1_atr = np.full(n, np.nan)

    # 確定済みスイングハイ・ロー履歴
    sh_list: list[tuple[int, float]] = []
    sl_list: list[tuple[int, float]] = []
    last_pivot_type: str | None = None  # "H" | "L"
    max_span = 45 if left_bars <= 4 else 85
    max_recency = 12 if left_bars <= 4 else 22

    prev_sh1_for_bo: float = np.nan

    for t in range(n):
        p = t - right_bars
        if p >= left_bars:
            atr_p = atrs[p]
            if math.isfinite(atr_p) and atr_p > 0:
                left_h = highs[p - left_bars : p]
                right_h = highs[p + 1 : t + 1]
                is_ph = (
                    (len(left_h) == 0 or highs[p] > float(np.max(left_h)))
                    and (len(right_h) == 0 or highs[p] >= float(np.max(right_h)))
                )

                left_l = lows[p - left_bars : p]
                right_l = lows[p + 1 : t + 1]
                is_pl = (
                    (len(left_l) == 0 or lows[p] < float(np.min(left_l)))
                    and (len(right_l) == 0 or lows[p] <= float(np.min(right_l)))
                )

                # 同バー両立時はATR相対でより極端な方を優先、あるいは交互更新
                if is_ph and is_pl:
                    if last_pivot_type == "L":
                        is_pl = False
                    elif last_pivot_type == "H":
                        is_ph = False

                if is_ph:
                    cand_h = float(highs[p])
                    if last_pivot_type == "H" and sh_list:
                        if cand_h > sh_list[-1][1]:
                            sh_list[-1] = (p, cand_h)
                    else:
                        amp_ok = (not sl_list) or ((cand_h - sl_list[-1][1]) >= min_swing_atr * atr_p)
                        if amp_ok:
                            sh_list.append((p, cand_h))
                            last_pivot_type = "H"

                if is_pl:
                    cand_l = float(lows[p])
                    if last_pivot_type == "L" and sl_list:
                        if cand_l < sl_list[-1][1]:
                            sl_list[-1] = (p, cand_l)
                    else:
                        amp_ok = (not sh_list) or ((sh_list[-1][1] - cand_l) >= min_swing_atr * atr_p)
                        if amp_ok:
                            sl_list.append((p, cand_l))
                            last_pivot_type = "L"

        sh1 = sh_list[-1][1] if len(sh_list) >= 1 else np.nan
        sh1_idx = sh_list[-1][0] if len(sh_list) >= 1 else -1
        sh2 = sh_list[-2][1] if len(sh_list) >= 2 else np.nan
        sl1 = sl_list[-1][1] if len(sl_list) >= 1 else np.nan
        sl1_idx = sl_list[-1][0] if len(sl_list) >= 1 else -1
        sl2 = sl_list[-2][1] if len(sl_list) >= 2 else np.nan

        sh1_arr[t] = sh1
        sh1_idx_arr[t] = sh1_idx
        sh2_arr[t] = sh2
        sl1_arr[t] = sl1
        sl1_idx_arr[t] = sl1_idx
        sl2_arr[t] = sl2

        c_t = float(closes[t])
        atr_t = float(atrs[t]) if math.isfinite(atrs[t]) else np.nan

        # ブレイクアウト判定: 直前確定SH1を今回初めて終値上抜け（または確認時既に上抜け維持）
        if t > 0 and math.isfinite(sh1) and math.isfinite(prev_sh1_for_bo):
            if c_t > sh1 and closes[t - 1] <= prev_sh1_for_bo:
                breakout_arr[t] = True

        prev_sh1_for_bo = sh1

        # ダウ理論トレンド状態判定
        hh = math.isfinite(sh1) and math.isfinite(sh2) and (sh1 > sh2)
        hl = math.isfinite(sl1) and math.isfinite(sl2) and (sl1 > sl2)
        lh = math.isfinite(sh1) and math.isfinite(sh2) and (sh1 < sh2)
        ll = math.isfinite(sl1) and math.isfinite(sl2) and (sl1 < sl2)

        above_sh1 = math.isfinite(sh1) and (c_t > sh1)
        below_sl1 = math.isfinite(sl1) and (c_t < sl1)

        if (hh and hl and not below_sl1) or (hl and above_sh1):
            trend = "UPTREND"
        elif hl and not below_sl1:
            trend = "HIGHER_LOW"
        elif (lh and ll) or below_sl1:
            trend = "DOWNTREND"
        else:
            trend = "RANGE"
        trend_arr[t] = trend

        if math.isfinite(atr_t) and atr_t > 0:
            if math.isfinite(sl1):
                dist_sl1_atr[t] = (c_t - sl1) / atr_t
            if math.isfinite(sh1):
                dist_sh1_atr[t] = (sh1 - c_t) / atr_t

            # ダブルトップ天井警戒（厳格因果: 確定済みSH2/SH1とその間の谷のみ参照）
            if len(sh_list) >= 2 and len(sl_list) >= 1:
                sh2_idx, sh2_px = sh_list[-2]
                sh1_idx, sh1_px = sh_list[-1]
                valley_px = np.nan
                for idx_l, px_l in reversed(sl_list):
                    if sh2_idx < idx_l < sh1_idx:
                        valley_px = px_l
                        break
                span = sh1_idx - sh2_idx
                rec = t - sh1_idx
                if math.isfinite(valley_px) and 4 <= span <= max_span and 0 < rec <= max_recency:
                    peak_diff = sh1_px - sh2_px
                    if -1.5 * atr_t <= peak_diff <= 0.6 * atr_t:
                        if c_t < min(sh1_px, sh2_px) and (
                            c_t <= valley_px + 0.3 * atr_t
                            or (c_t <= sh1_px - 0.6 * atr_t and c_t < float(opens[t]))
                        ):
                            dt_warn_arr[t] = True

            # 明示的な三尊（ヘッド＆ショルダーズ）右肩崩れ（厳格因果: 確定済み3山2谷のみ参照）
            if len(sh_list) >= 3 and len(sl_list) >= 2:
                sh3_idx, sh3_px = sh_list[-3]  # 左肩
                sh2_idx, sh2_px = sh_list[-2]  # 頭
                sh1_idx, sh1_px = sh_list[-1]  # 右肩
                v1_px = np.nan
                for idx_l, px_l in reversed(sl_list):
                    if sh3_idx < idx_l < sh2_idx:
                        v1_px = px_l
                        break
                v2_px = np.nan
                for idx_l, px_l in reversed(sl_list):
                    if sh2_idx < idx_l < sh1_idx:
                        v2_px = px_l
                        break
                total_span = sh1_idx - sh3_idx
                rec = t - sh1_idx
                if (
                    math.isfinite(v1_px)
                    and math.isfinite(v2_px)
                    and 8 <= total_span <= int(max_span * 1.8)
                    and 0 < rec <= max_recency
                ):
                    if sh2_px > sh3_px + 0.3 * atr_t and sh2_px > sh1_px + 0.3 * atr_t:
                        if c_t < sh1_px and (
                            c_t <= v2_px + 0.3 * atr_t
                            or (c_t <= sh1_px - 0.6 * atr_t and c_t < float(opens[t]))
                        ):
                            hs_warn_arr[t] = True
                            dt_warn_arr[t] = True

            # 二番底 / 逆三尊ネックライン突破（厳格因果: 統合1ルール）
            if t >= 2 and len(sl_list) >= 2 and len(sh_list) >= 1:
                sl2_idx, sl2_px = sl_list[-2]
                sl1_idx, sl1_px = sl_list[-1]
                neck_px = np.nan
                for idx_h, px_h in reversed(sh_list):
                    if sl2_idx < idx_h < sl1_idx:
                        neck_px = px_h
                        break
                span = sl1_idx - sl2_idx
                rec = t - sl1_idx
                if math.isfinite(neck_px) and 4 <= span <= max_span and 0 < rec <= max_recency + 8:
                    if sl1_px >= sl2_px - 0.5 * atr_t and (neck_px - min(sl1_px, sl2_px)) >= 1.5 * atr_t:
                        if (
                            c_t > neck_px
                            and (float(closes[t - 1]) <= neck_px or float(closes[t - 2]) <= neck_px)
                            and c_t >= float(opens[t])
                        ):
                            db_bo_arr[t] = True

    return pd.DataFrame(
        {
            f"{prefix}_sh1": sh1_arr,
            f"{prefix}_sh1_idx": sh1_idx_arr,
            f"{prefix}_sh2": sh2_arr,
            f"{prefix}_sl1": sl1_arr,
            f"{prefix}_sl1_idx": sl1_idx_arr,
            f"{prefix}_sl2": sl2_arr,
            f"{prefix}_trend": trend_arr,
            f"{prefix}_breakout": breakout_arr,
            f"{prefix}_double_top_warn": dt_warn_arr,
            f"{prefix}_head_shoulders_warn": hs_warn_arr,
            f"{prefix}_double_bottom_bo": db_bo_arr,
            f"{prefix}_dist_sl1_atr": dist_sl1_atr,
            f"{prefix}_dist_sh1_atr": dist_sh1_atr,
        }
    )
