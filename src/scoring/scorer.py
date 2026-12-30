"""定量テクニカル・スコアリングエンジン（短期/中期 100点満点 ＋ セクター/地合いオプション補正）."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.scoring.risk_manager import (
    apply_headwind_rank_cap,
    apply_rank_with_rr_guardrail,
    compute_tp_sl,
)
from src.scoring.style_classifier import classify_style


def _f(val: Any, default: float = np.nan) -> float:
    try:
        v = float(val)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _clip(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


def _build_pillar_reasons_and_summary(
    *,
    h_key: str,
    style_tag: str,
    d_trend: str,
    d_bo: bool,
    high_20d_prev: float,
    close: float,
    open_p: float,
    dist_sl1: float,
    dist_sh1: float,
    higher_short_low: bool,
    ma5: float,
    ma25: float,
    ma75: float,
    ma200: float,
    prev_close: float,
    prev_ma25: float,
    ma25_slope: float,
    dev_ma25: float,
    overheat_dev: float,
    bb_z: float,
    prev_bb_z: float,
    bb_pct_rank: float,
    atr_pct: float,
    rsi14: float,
    is_bull: bool,
    vol_ratio: float,
    up_down_vol: float,
    rs_20d: float,
    dow_pts: float,
    w_dow: float,
    ma_pts: float,
    w_ma: float,
    bb_pts: float,
    w_bb: float,
    vol_pts: float,
    w_vol: float,
    base_score: float,
    option_bonus: float,
    adjusted_score: float,
    adjusted_rank: str,
    rr: float,
    bonus_notes: list[str],
    penalty_notes: list[str],
    hw_cap_msg: str | None,
    adj_rr_cap_msg: str | None,
    guard_notes: list[str],
    params: dict[str, Any],
) -> tuple[dict[str, str], str]:
    """LLM不使用・確定ロジックで各柱の根拠文とランク総評（1〜2文）を生成する."""
    # 1. ダウ理論
    trend_map = {
        "UPTREND": "上昇トレンド",
        "HIGHER_LOW": "安値切り上げ",
        "RANGE": "レンジ圏",
        "DOWNTREND": "下降トレンド",
    }
    d_parts = [trend_map.get(d_trend, d_trend)]
    if d_bo or (np.isfinite(high_20d_prev) and close > high_20d_prev):
        d_parts.append("高値ブレイク")
    elif style_tag == "DIP_BUY" and np.isfinite(dist_sl1) and 0.4 <= dist_sl1 <= 2.4:
        d_parts.append("押し安値付近の好位置")
    elif style_tag == "REVERSAL" and higher_short_low:
        d_parts.append("短期安値切り上げ初動")
    if np.isfinite(dist_sh1) and 0.0 < dist_sh1 < 0.7:
        d_parts.append("上値抵抗線接近")
    elif np.isfinite(dist_sl1) and dist_sl1 < 0.0:
        d_parts.append("押し安値割れ")
    dow_reason = "・".join(d_parts)

    # 2. 移動平均線
    has_ma75 = np.isfinite(ma25) and np.isfinite(ma75)
    has_ma200 = np.isfinite(ma200)
    if (
        style_tag == "REVERSAL"
        and np.isfinite(ma25)
        and np.isfinite(prev_ma25)
        and close > ma25
        and prev_close <= prev_ma25
    ):
        ma_align = "25MA奪還GC"
    elif h_key == "mid" and has_ma200 and np.isfinite(ma75) and close > ma75 > ma200 and np.isfinite(ma5) and ma5 > ma25 > ma75:
        ma_align = "200MA上パーフェクトオーダー"
    elif np.isfinite(ma5) and has_ma75 and ma5 > ma25 > ma75:
        ma_align = "5>25>75MA配列"
    elif has_ma75 and ma25 > ma75:
        ma_align = "25MA>75MA上向き" if ma25_slope > 0.0 else "25MA>75MA推移"
    elif np.isfinite(ma25) and close > ma25:
        ma_align = "25MA上で推移"
    else:
        ma_align = "25MA割れ弱含み"

    if dev_ma25 > overheat_dev:
        ma_pos = f"乖離過熱({dev_ma25:+.1f}%)"
    elif style_tag == "DIP_BUY" and 0.0 <= dev_ma25 <= 4.0 and ma25_slope >= 0.0:
        ma_pos = "25MA上押し目維持"
    else:
        ma_pos = f"25MA乖離{dev_ma25:+.1f}%"
    ma_reason = f"{ma_align}・{ma_pos}"

    # 3. BB・ボラ適性
    if style_tag == "BREAKOUT" and bb_pct_rank <= 45.0 and 0.8 <= bb_z <= 1.9:
        bb_state = f"BBスクイーズ初動({bb_z:+.1f}σ)"
    elif style_tag == "BREAKOUT" and 0.8 <= bb_z <= 1.9:
        bb_state = f"BB{bb_z:+.1f}σ伸び始め"
    elif bb_z > 2.25:
        bb_state = f"BB過熱({bb_z:+.1f}σ)"
    elif style_tag == "DIP_BUY" and prev_bb_z <= -1.5 and bb_z >= -1.4 and close > open_p:
        bb_state = "-2σ付近から反発"
    elif style_tag == "DIP_BUY" and -0.4 <= bb_z <= 1.3 and close >= open_p:
        bb_state = "BB中央反発"
    elif style_tag == "REVERSAL" and prev_bb_z <= -1.4 and bb_z > -1.3 and close > open_p:
        bb_state = "-2σ付近から反発"
    else:
        bb_state = f"BB{bb_z:+.1f}σ"

    bb_parts = [bb_state]
    if style_tag == "DIP_BUY" and atr_pct > 3.8:
        bb_parts.append(f"ボラ過大(ATR {atr_pct:.1f}%)")
    if rsi14 > 70.0:
        bb_parts.append(f"RSI過熱({rsi14:.0f})")
    elif rsi14 < 38.0:
        bb_parts.append(f"RSI弱め({rsi14:.0f})")
    elif (style_tag in ("BREAKOUT", "DIP_BUY") and 45.0 <= rsi14 <= 63.0) or (
        style_tag == "REVERSAL" and 35.0 <= rsi14 <= 56.0
    ):
        bb_parts.append(f"RSI適温({rsi14:.0f})")
    else:
        bb_parts.append(f"RSI {rsi14:.0f}")
    bb_reason = "・".join(bb_parts)

    # 4. 出来高・売買代金需給
    if is_bull and vol_ratio >= 1.35:
        v_parts = [f"出来高急増({vol_ratio:.2f}x)"]
    elif is_bull and vol_ratio >= 1.15:
        v_parts = [f"出来高増({vol_ratio:.2f}x)"]
    elif vol_ratio < 0.85:
        v_parts = [f"出来高薄({vol_ratio:.2f}x)"]
    else:
        v_parts = [f"出来高並({vol_ratio:.2f}x)"]
    if up_down_vol >= 1.15:
        v_parts.append("買い優勢")
    elif up_down_vol < 0.85:
        v_parts.append("売り優勢")
    if np.isfinite(rs_20d) and rs_20d >= 3.0:
        v_parts.append(f"対TOPIX強い({rs_20d:+.1f}%)")
    elif np.isfinite(rs_20d) and rs_20d <= -8.0 and style_tag != "REVERSAL":
        v_parts.append(f"対TOPIX弱い({rs_20d:+.1f}%)")
    vol_reason = "・".join(v_parts)

    pillar_reasons = {
        "dow": dow_reason,
        "ma": ma_reason,
        "bb": bb_reason,
        "volume": vol_reason,
    }

    # 総評文生成
    items = [
        ("ダウ理論", dow_pts, w_dow, dow_reason),
        ("移動平均", ma_pts, w_ma, ma_reason),
        ("BB・ボラ", bb_pts, w_bb, bb_reason),
        ("出来高", vol_pts, w_vol, vol_reason),
    ]
    valid = [x for x in items if x[2] > 0]
    desc = sorted(valid, key=lambda x: x[1] / x[2], reverse=True)
    asc = sorted(valid, key=lambda x: x[1] / x[2])

    strong = [f"{r}({p:.0f}/{m:.0f})" for (_, p, m, r) in desc if (p / m) >= 0.65][:2]
    if not strong and desc:
        _, p, m, r = desc[0]
        strong = [f"{r}({p:.0f}/{m:.0f})"]

    weak_name, weak_pts, weak_max, weak_reason = asc[0] if asc else ("指標", 0.0, 1.0, "低調")
    weak2_name = asc[1][0] if len(asc) >= 2 else "他項目"

    s_min = float(params.get("ranks", {}).get("S_min_score", 78.0))
    s_min_rr = float(params.get("ranks", {}).get("rr_guardrails", {}).get("S_min_rr", 1.5))

    if adjusted_rank == "S":
        strength_part = "・".join(strong)
        extras: list[str] = []
        if bonus_notes:
            extras.append(f"加点({'・'.join(bonus_notes)})")
        if option_bonus > 0:
            extras.append(f"環境追い風({option_bonus:+.1f}pt)")
        extras.append(f"RR 1:{rr:.2f}クリア")
        rank_summary = f"【Sの決め手】{strength_part}。" + "、".join(extras) + "。"
    elif adjusted_rank == "A":
        strength_part = "・".join(strong)
        if bonus_notes:
            strength_part = f"{strength_part}・加点({'・'.join(bonus_notes)})" if strength_part else f"加点({'・'.join(bonus_notes)})"
        if hw_cap_msg:
            bottleneck = hw_cap_msg
        elif adj_rr_cap_msg or (adjusted_score >= s_min and rr < s_min_rr):
            bottleneck = f"総合{adjusted_score:.1f}点はS水準だがRR比 1:{rr:.2f}(<{s_min_rr:.1f})のためA制限"
        else:
            gap = max(0.1, round(s_min - adjusted_score, 1))
            weak_txt = f"{weak_name}({weak_pts:.0f}/{weak_max:.0f}: {weak_reason})"
            if penalty_notes:
                bottleneck = f"S基準({s_min:.0f}点)まであと{gap:.1f}点（減点{'・'.join(penalty_notes)}、{weak_txt}が伸び悩み）"
            else:
                bottleneck = f"S基準({s_min:.0f}点)まであと{gap:.1f}点（{weak_txt}が伸び悩み）"
        rank_summary = f"【Aの理由】{strength_part}が良好。一方、{bottleneck}。"
    else:
        if guard_notes:
            rank_summary = f"【{adjusted_rank}の理由】{guard_notes[-1]}（基本{base_score:.0f}点 / 補正{option_bonus:+.0f}pt）。"
        elif penalty_notes:
            rank_summary = f"【{adjusted_rank}の理由】{'・'.join(penalty_notes)}と{weak_name}({weak_pts:.0f}/{weak_max:.0f})の弱さが重荷。"
        else:
            rank_summary = f"【{adjusted_rank}の理由】{weak_name}({weak_reason})や{weak2_name}が弱く上位基準未達。"

    return pillar_reasons, rank_summary


def score_stock_bar(
    row: Any,
    prev_row: Any | None,
    horizon: str,
    params: dict[str, Any],
    sector_flow_score: float | None = None,
    sector_theme_label: str = "",
    regime_info: dict[str, Any] | None = None,
    asset_type: str = "JP_EQUITY",
    currency: str = "JPY",
) -> dict[str, Any]:
    """1銘柄の1日足データ(row)に対し、厳格にスタイル中立なスコア・スタイル・TP/SLを算出する."""
    h_key = "short" if horizon == "SHORT" else "mid"
    s_cfg = params.get("scoring", {}).get(h_key, {})
    weights = s_cfg.get("weights", {})
    w_dow = float(weights.get("dow_structure", 22.0 if h_key == "short" else 28.0))
    w_ma = float(weights.get("ma_structure", 22.0 if h_key == "short" else 26.0))
    w_bb = float(weights.get("bb_volatility", 20.0 if h_key == "short" else 16.0))
    w_cdl = float(weights.get("candlestick", 0.0))
    w_vol = float(weights.get("volume_flow", 24.0 if h_key == "short" else 22.0))

    overheat_dev = float(s_cfg.get("overheat_dev_ma25_pct", 12.0 if h_key == "short" else 15.0))
    hammer_bon = float(s_cfg.get("hammer_bonus", 5.0 if h_key == "short" else 3.5))
    w_hammer_bon = float(s_cfg.get("weekly_hammer_bonus", 2.0 if h_key == "short" else 4.5))
    engulf_bon = float(s_cfg.get("engulfing_bonus", 5.0 if h_key == "short" else 4.5))
    w_engulf_bon = float(s_cfg.get("weekly_engulfing_bonus", 2.0 if h_key == "short" else 4.5))
    cdl_bon_cap = float(s_cfg.get("cdl_bonus_cap", 6.0))
    db_bo_bon = float(s_cfg.get("double_bottom_bo_bonus", 4.0 if h_key == "short" else 5.0))
    pat_bon_cap = float(s_cfg.get("pattern_bonus_cap", 8.0))
    fk_pen = float(s_cfg.get("falling_knife_penalty", 10.0 if h_key == "short" else 8.0))
    ss_pen = float(s_cfg.get("shooting_star_penalty", 6.0 if h_key == "short" else 4.0))
    dt_pen = float(s_cfg.get("double_top_penalty", 6.0))

    # 1. スタイル分類 (加点減点とは独立)
    style_tag, style_label = classify_style(row, prev_row, params=params)

    close = _f(getattr(row, "close", np.nan))
    open_p = _f(getattr(row, "open", close), close)
    high_p = _f(getattr(row, "high", close), close)
    low_p = _f(getattr(row, "low", close), close)
    atr = _f(getattr(row, "atr14", np.nan), close * 0.025)
    if not np.isfinite(atr) or atr <= 0:
        atr = max(close * 0.025, 1.0)

    ma5 = _f(getattr(row, "ma5", np.nan))
    ma25 = _f(getattr(row, "ma25", np.nan))
    ma75 = _f(getattr(row, "ma75", np.nan))
    ma200 = _f(getattr(row, "ma200", np.nan))
    ma5_slope = _f(getattr(row, "ma5_slope", 0.0), 0.0)
    ma25_slope = _f(getattr(row, "ma25_slope", 0.0), 0.0)
    ma75_slope = _f(getattr(row, "ma75_slope", 0.0), 0.0)
    dev_ma25 = _f(getattr(row, "dev_ma25_pct", 0.0), 0.0)
    prev_close = _f(getattr(prev_row, "close", np.nan)) if prev_row is not None else np.nan
    prev_ma5 = _f(getattr(prev_row, "ma5", np.nan)) if prev_row is not None else np.nan
    prev_ma25 = _f(getattr(prev_row, "ma25", np.nan)) if prev_row is not None else np.nan

    bb_z = _f(getattr(row, "bb_z", 0.0), 0.0)
    prev_bb_z = _f(getattr(prev_row, "bb_z", 0.0), 0.0) if prev_row is not None else 0.0
    bb_pct_rank = _f(getattr(row, "bb_width_pct_rank", 50.0), 50.0)
    rsi14 = _f(getattr(row, "rsi14", 50.0), 50.0)

    vol_ratio = _f(getattr(row, "vol_ratio_20", 1.0), 1.0)
    up_down_vol = _f(getattr(row, "up_down_vol_ratio_20", 1.0), 1.0)
    tr_ratio = _f(getattr(row, "turnover_ratio_5_25", 1.0), 1.0)
    rs_20d = _f(getattr(row, "rs_20d_vs_topix", 0.0), 0.0)
    avg_to_5d = _f(getattr(row, "avg_turnover_5d", 0.0), 0.0)
    high_20d_prev = _f(getattr(row, "high_20d_prev", np.nan))

    # ==================================================================
    # Pillar 1: ダウ理論・節目構造 (normalized 0..1 -> * w_dow)
    # ==================================================================
    d_trend = str(getattr(row, "dow_s_trend" if h_key == "short" else "dow_m_trend", "RANGE"))
    d_bo = bool(getattr(row, "dow_s_breakout" if h_key == "short" else "dow_m_breakout", False))
    dist_sl1 = _f(getattr(row, "dow_s_dist_sl1_atr" if h_key == "short" else "dow_m_dist_sl1_atr", np.nan))
    dist_sh1 = _f(getattr(row, "dow_s_dist_sh1_atr" if h_key == "short" else "dow_m_dist_sh1_atr", np.nan))
    s_sl1 = _f(getattr(row, "dow_s_sl1", np.nan))
    s_sl2 = _f(getattr(row, "dow_s_sl2", np.nan))
    higher_short_low = np.isfinite(s_sl1) and np.isfinite(s_sl2) and s_sl1 > s_sl2
    atr_pct = (atr / close) * 100.0 if close > 0 else 2.5

    p_dow = 0.0
    if style_tag == "BREAKOUT":
        if d_trend == "UPTREND":
            p_dow += 0.45
        elif d_trend == "HIGHER_LOW":
            p_dow += 0.34
        elif d_trend == "RANGE":
            p_dow += 0.22
        else:
            p_dow += 0.08

        if d_bo or (np.isfinite(high_20d_prev) and close > high_20d_prev):
            p_dow += 0.38
        elif np.isfinite(dist_sh1) and -0.8 <= dist_sh1 <= 0.3:
            p_dow += 0.26
        else:
            p_dow += 0.12
    elif style_tag == "DIP_BUY":
        if d_trend == "UPTREND":
            p_dow += 0.45
        elif d_trend == "HIGHER_LOW":
            p_dow += 0.38
        elif d_trend == "RANGE":
            p_dow += 0.24
        else:
            p_dow += 0.12 if higher_short_low else 0.05

        if np.isfinite(dist_sl1):
            if 0.4 <= dist_sl1 <= 2.4:
                p_dow += 0.36
            elif 2.4 < dist_sl1 <= 4.0:
                p_dow += 0.22
            elif dist_sl1 < 0.0:
                p_dow += 0.04
        else:
            p_dow += 0.20

        if np.isfinite(dist_sh1) and dist_sh1 >= 1.8:
            p_dow += 0.19
        elif np.isfinite(dist_sh1) and 0.0 < dist_sh1 < 0.7:
            p_dow -= 0.08
    else:  # REVERSAL (トレンド転換初動の完成度でフラット採点)
        if higher_short_low:
            p_dow += 0.45
        elif d_trend in ("UPTREND", "HIGHER_LOW"):
            p_dow += 0.42
        else:
            p_dow += 0.16
        if d_bo:
            p_dow += 0.32
        elif np.isfinite(dist_sl1) and 0.3 <= dist_sl1 <= 2.0:
            p_dow += 0.22
        if np.isfinite(dist_sh1) and dist_sh1 >= 1.8:
            p_dow += 0.18

    dow_pts = round(_clip(p_dow, 0.0, 1.0) * w_dow, 2)

    # ==================================================================
    # Pillar 2: 移動平均線構造 (normalized 0..1 -> * w_ma)
    # ==================================================================
    p_ma = 0.0
    has_ma75 = np.isfinite(ma25) and np.isfinite(ma75)
    has_ma200 = np.isfinite(ma200)

    if style_tag == "REVERSAL":
        if np.isfinite(ma25) and np.isfinite(prev_ma25) and close > ma25 and prev_close <= prev_ma25:
            p_ma += 0.50  # 25日線奪還ゴールデンクロス
        elif np.isfinite(ma25) and close > ma25 and ma5 > ma25:
            p_ma += 0.42
        elif np.isfinite(ma5) and close > ma5 and ma5_slope > 0.002:
            p_ma += 0.34
        else:
            p_ma += 0.14
        if ma25_slope > -0.002:
            p_ma += 0.20
        if np.isfinite(ma5) and np.isfinite(prev_ma5) and close > ma5 and prev_close <= prev_ma5:
            p_ma += 0.20
    else:
        if np.isfinite(ma5) and has_ma75:
            if ma5 > ma25 > ma75:
                p_ma += 0.42
            elif ma25 > ma75:
                p_ma += 0.34
            elif close > ma25 > ma5:
                p_ma += 0.28
            elif close > ma25:
                p_ma += 0.20
            else:
                p_ma += 0.06

        if h_key == "mid" and has_ma200 and np.isfinite(ma75):
            if close > ma75 > ma200:
                p_ma += 0.18
            elif close > ma200:
                p_ma += 0.10

        if ma25_slope > 0.002:
            p_ma += 0.18
        elif ma25_slope >= -0.001:
            p_ma += 0.10
        if ma75_slope > 0.001:
            p_ma += 0.10

        if style_tag == "DIP_BUY":
            if 0.0 <= dev_ma25 <= 4.0 and ma25_slope >= 0.0:
                p_ma += 0.26  # 25MA上で踏ん張る強い押し目
            elif -2.5 <= dev_ma25 < 0.0 and close > open_p:
                p_ma += 0.18
            if np.isfinite(ma5) and np.isfinite(prev_ma5) and close > ma5 and prev_close <= prev_ma5:
                p_ma += 0.18
        else:  # BREAKOUT
            if 1.5 <= dev_ma25 <= 7.5 and ma5_slope > 0.003:
                p_ma += 0.24
            elif 7.5 < dev_ma25 <= overheat_dev:
                p_ma += 0.10

    # 過熱飛び乗り減点（高値追いのダマシ抑制）
    if dev_ma25 > overheat_dev:
        excess = min(1.0, (dev_ma25 - overheat_dev) / 6.0)
        p_ma -= 0.42 * excess

    ma_pts = round(_clip(p_ma, 0.0, 1.0) * w_ma, 2)

    # ==================================================================
    # Pillar 3: BB・ボラティリティ・過熱適性 (normalized 0..1 -> * w_bb)
    # ==================================================================
    p_bb = 0.0
    if style_tag == "BREAKOUT":
        if bb_pct_rank <= 45.0:
            p_bb += 0.34
        elif bb_pct_rank <= 65.0:
            p_bb += 0.18
        # +0.8σ〜+1.9σ の伸び始めスイートスポット（+2σ超のクライマックス追いかけを抑制）
        if 0.8 <= bb_z <= 1.9:
            p_bb += 0.46
        elif 1.9 < bb_z <= 2.25:
            p_bb += 0.20
        elif bb_z > 2.25:
            p_bb -= 0.15
    elif style_tag == "DIP_BUY":
        if -0.4 <= bb_z <= 1.3 and close >= open_p:
            p_bb += 0.44
        elif prev_bb_z <= -1.5 and bb_z >= -1.4 and close > open_p:
            p_bb += 0.46
        elif -1.0 <= bb_z < -0.4:
            p_bb += 0.24
        # 押し目でボラティリティ過大 (ATR%>3.8%) は振るい落としリスクとして減点
        if atr_pct <= 3.0:
            p_bb += 0.18
        elif atr_pct > 3.8:
            p_bb -= 0.20
    else:  # REVERSAL
        if prev_bb_z <= -1.4 and bb_z > -1.3 and close > open_p:
            p_bb += 0.50
        elif -1.2 <= bb_z <= 0.9 and close > open_p:
            p_bb += 0.42
        if atr_pct <= 3.2:
            p_bb += 0.16

    # RSIスイートスポット（過熱買い抑制）
    if style_tag == "BREAKOUT":
        if 45.0 <= rsi14 <= 63.0:
            p_bb += 0.28
        elif 63.0 < rsi14 <= 68.0:
            p_bb += 0.14
        elif rsi14 > 70.0:
            p_bb -= 0.25
    elif style_tag == "DIP_BUY":
        if 45.0 <= rsi14 <= 62.0:
            p_bb += 0.30
        elif 40.0 <= rsi14 < 45.0:
            p_bb += 0.12
        elif rsi14 < 38.0:
            p_bb -= 0.15  # 弱すぎるナイフ
    else:
        if 35.0 <= rsi14 <= 56.0:
            p_bb += 0.30
        elif rsi14 > 56.0:
            p_bb += 0.18

    bb_pts = round(_clip(p_bb, 0.0, 1.0) * w_bb, 2)

    # ==================================================================
    # Pillar 4: 酒田五法・ローソク足 (v1.2以降は外枠ボーナス/減点ハイブリッドへ移行しw_cdl=0)
    # ==================================================================
    rng = max(high_p - low_p, 1e-6)
    close_pos = (close - low_p) / rng
    is_bull = close > open_p

    if w_cdl > 0.0:
        p_cdl = 0.0
        if bool(getattr(row, "cdl_morning_star", False)):
            p_cdl += 0.55
        if bool(getattr(row, "cdl_engulfing", False)):
            p_cdl += 0.52
        if bool(getattr(row, "cdl_hammer", False)):
            p_cdl += 0.50
        if bool(getattr(row, "cdl_piercing", False)):
            p_cdl += 0.42
        if bool(getattr(row, "cdl_three_soldiers", False)):
            p_cdl += 0.42

        if is_bull and close_pos >= 0.65:
            p_cdl += 0.38
        elif is_bull and close_pos >= 0.45:
            p_cdl += 0.22
        elif not is_bull and close_pos >= 0.62:
            p_cdl += 0.14

        w_bonus = 0.0
        if bool(getattr(row, "cdl_weekly_engulfing", False)):
            w_bonus += 0.48
        if bool(getattr(row, "cdl_weekly_hammer", False)):
            w_bonus += 0.38
        if bool(getattr(row, "cdl_weekly_strong", False)):
            w_bonus += 0.32

        if h_key == "mid":
            p_cdl = 0.45 * min(1.0, p_cdl) + 0.55 * min(1.0, w_bonus)
        else:
            p_cdl = min(1.0, p_cdl + 0.25 * w_bonus)

        cdl_pts = round(_clip(p_cdl, 0.0, 1.0) * w_cdl, 2)
    else:
        cdl_pts = 0.0

    # ==================================================================
    # Pillar 5: 出来高・売買代金需給 (normalized 0..1 -> * w_vol)
    # ==================================================================
    p_vol = 0.0
    if style_tag in ("BREAKOUT", "REVERSAL"):
        if is_bull and vol_ratio >= 1.35:
            p_vol += 0.45
        elif is_bull and vol_ratio >= 1.15:
            p_vol += 0.32
        elif vol_ratio < 0.85:
            p_vol += 0.04  # 出来高不足ブレイクはダマシ警戒
        else:
            p_vol += 0.16
    else:  # DIP_BUY
        if is_bull and vol_ratio >= 1.15:
            p_vol += 0.38
        elif not is_bull and vol_ratio <= 0.85:
            p_vol += 0.22
        else:
            p_vol += 0.16

    if up_down_vol >= 1.40:
        p_vol += 0.30
    elif up_down_vol >= 1.15:
        p_vol += 0.20
    elif up_down_vol < 0.85:
        p_vol -= 0.08

    if tr_ratio >= 1.25:
        p_vol += 0.18
    elif tr_ratio >= 1.05:
        p_vol += 0.10

    if np.isfinite(rs_20d):
        if rs_20d >= 3.0:
            p_vol += 0.22
        elif rs_20d >= 0.0:
            p_vol += 0.12
        elif rs_20d <= -8.0 and style_tag != "REVERSAL":
            p_vol -= 0.10

    vol_pts = round(_clip(p_vol, 0.0, 1.0) * w_vol, 2)

    # ------------------------------------------------------------------
    # 純粋テクニカル基本点 合計 & パターン加点・減点ハイブリッド
    # ------------------------------------------------------------------
    raw_base = dow_pts + ma_pts + bb_pts + cdl_pts + vol_pts

    dow_prefix = "dow_s" if h_key == "short" else "dow_m"
    dow_dt_warn = bool(getattr(row, f"{dow_prefix}_double_top_warn", False))
    dow_hs_warn = bool(getattr(row, f"{dow_prefix}_head_shoulders_warn", False))
    dow_db_bo = bool(getattr(row, f"{dow_prefix}_double_bottom_bo", False))

    bonus_notes: list[str] = []
    pattern_bonus = 0.0
    if w_cdl == 0.0:
        cdl_bonus = 0.0
        if bool(getattr(row, "cdl_hammer", False)) and style_tag != "REVERSAL" and hammer_bon > 0:
            cdl_bonus += hammer_bon
            bonus_notes.append(f"長下ヒゲ反発(+{hammer_bon:g})")
        if bool(getattr(row, "cdl_engulfing", False)) and engulf_bon > 0:
            cdl_bonus += engulf_bon
            bonus_notes.append(f"陽の包み足(+{engulf_bon:g})")
        if bool(getattr(row, "cdl_weekly_hammer", False)) and style_tag != "REVERSAL" and w_hammer_bon > 0:
            cdl_bonus += w_hammer_bon
            bonus_notes.append(f"5日下ヒゲ(+{w_hammer_bon:g})")
        if bool(getattr(row, "cdl_weekly_engulfing", False)) and w_engulf_bon > 0:
            cdl_bonus += w_engulf_bon
            bonus_notes.append(f"5日包み足(+{w_engulf_bon:g})")
        cdl_bonus = min(cdl_bon_cap, cdl_bonus)

        struct_bonus = 0.0
        if dow_db_bo and db_bo_bon > 0:
            struct_bonus += db_bo_bon
            bonus_notes.append(f"二番底/逆三尊ネックライン突破(+{db_bo_bon:g})")
        pattern_bonus = round(min(pat_bon_cap, cdl_bonus + struct_bonus), 1)

    penalties = 0.0
    penalty_notes: list[str] = []
    if bool(getattr(row, "cdl_falling_knife", False)):
        penalties += fk_pen
        penalty_notes.append(f"大陰線安値引け(-{fk_pen:.0f})")
    if bool(getattr(row, "cdl_shooting_star", False)):
        penalties += ss_pen
        penalty_notes.append(f"長上ヒゲ警戒(-{ss_pen:.0f})")
    if (dow_dt_warn or dow_hs_warn) and dt_pen > 0:
        penalties += dt_pen
        if dow_hs_warn:
            penalty_notes.append(f"三尊警戒(-{dt_pen:g})")
        else:
            penalty_notes.append(f"ダブルトップ警戒(-{dt_pen:g})")

    # 流動性足切りチェック (日本株)
    min_liq = float(params.get("liquidity", {}).get("min_avg_turnover_5d_jpy", 100_000_000))
    low_liquidity_flag = asset_type == "JP_EQUITY" and avg_to_5d > 0 and avg_to_5d < min_liq
    if low_liquidity_flag:
        penalties += 8.0
        penalty_notes.append("流動性不足<1億円(-8)")

    base_score = round(_clip(raw_base + pattern_bonus - penalties, 0.0, 100.0), 1)

    # ------------------------------------------------------------------
    # 利確・損切り・RR算出 & RRガードレール
    # ------------------------------------------------------------------
    tp_sl = compute_tp_sl(row, style_tag=style_tag, horizon=horizon, params=params, currency=currency)
    base_rank, base_rr_cap_msg = apply_rank_with_rr_guardrail(
        base_score, tp_sl["risk_reward_ratio"], params=params
    )

    # ------------------------------------------------------------------
    # オプション補正点（旬セクター資金流入 ＋ 地合いレジーム）
    # ------------------------------------------------------------------
    opt_cfg = params.get("option_bonus", {})
    s_max = float(opt_cfg.get("sector_max_bonus", 10.0))
    s_min = float(opt_cfg.get("sector_min_bonus", -5.0))
    if sector_flow_score is not None and np.isfinite(sector_flow_score):
        # 50を中立(0点)とし、75で+8点、85以上で+10点、25以下で-5点
        if sector_flow_score >= 50.0:
            sector_bonus = round(_clip(((sector_flow_score - 50.0) / 35.0) * s_max, 0.0, s_max), 1)
        else:
            sector_bonus = round(_clip(((sector_flow_score - 50.0) / 25.0) * abs(s_min), s_min, 0.0), 1)
    else:
        sector_bonus = 0.0

    # インバースETF(1357.T)等は日本株強気地合い補正を反転または中立にする
    code_str = str(getattr(row, "code", ""))
    if "1357" in code_str:
        regime_bonus = round(-(regime_info or {}).get("regime_bonus", 0.0), 1)
    elif asset_type == "US_EQUITY":
        regime_bonus = 0.0
    else:
        regime_bonus = round(float((regime_info or {}).get("regime_bonus", 0.0)), 1)

    option_bonus = round(sector_bonus + regime_bonus, 1)
    adjusted_score = round(_clip(base_score + option_bonus, 0.0, 100.0), 1)
    adjusted_rank, adj_rr_cap_msg = apply_rank_with_rr_guardrail(
        adjusted_score, tp_sl["risk_reward_ratio"], params=params
    )
    adjusted_rank, hw_cap_msg = apply_headwind_rank_cap(
        adjusted_rank,
        style_tag=style_tag,
        regime_bonus=regime_bonus,
        sector_bonus=sector_bonus,
        asset_type=asset_type,
        code_str=code_str,
        params=params,
    )
    guard_notes = [m for m in (base_rr_cap_msg or adj_rr_cap_msg, hw_cap_msg) if m]

    thin_liq_jpy = float(params.get("liquidity", {}).get("thin_liquidity_jpy", 500_000_000))
    is_thin_liquidity = asset_type in ("JP_EQUITY", "JP_ETF_ETN") and avg_to_5d < thin_liq_jpy

    pillar_reasons, rank_summary = _build_pillar_reasons_and_summary(
        h_key=h_key,
        style_tag=style_tag,
        d_trend=d_trend,
        d_bo=d_bo,
        high_20d_prev=high_20d_prev,
        close=close,
        open_p=open_p,
        dist_sl1=dist_sl1,
        dist_sh1=dist_sh1,
        higher_short_low=higher_short_low,
        ma5=ma5,
        ma25=ma25,
        ma75=ma75,
        ma200=ma200,
        prev_close=prev_close,
        prev_ma25=prev_ma25,
        ma25_slope=ma25_slope,
        dev_ma25=dev_ma25,
        overheat_dev=overheat_dev,
        bb_z=bb_z,
        prev_bb_z=prev_bb_z,
        bb_pct_rank=bb_pct_rank,
        atr_pct=atr_pct,
        rsi14=rsi14,
        is_bull=is_bull,
        vol_ratio=vol_ratio,
        up_down_vol=up_down_vol,
        rs_20d=rs_20d,
        dow_pts=dow_pts,
        w_dow=w_dow,
        ma_pts=ma_pts,
        w_ma=w_ma,
        bb_pts=bb_pts,
        w_bb=w_bb,
        vol_pts=vol_pts,
        w_vol=w_vol,
        base_score=base_score,
        option_bonus=option_bonus,
        adjusted_score=adjusted_score,
        adjusted_rank=adjusted_rank,
        rr=tp_sl["risk_reward_ratio"],
        bonus_notes=bonus_notes,
        penalty_notes=penalty_notes,
        hw_cap_msg=hw_cap_msg,
        adj_rr_cap_msg=adj_rr_cap_msg,
        guard_notes=guard_notes,
        params=params,
    )

    details = {
        "pillars": {
            "dow": dow_pts,
            "dow_max": w_dow,
            "ma": ma_pts,
            "ma_max": w_ma,
            "bb": bb_pts,
            "bb_max": w_bb,
            "candlestick": cdl_pts,
            "candlestick_max": w_cdl,
            "volume": vol_pts,
            "volume_max": w_vol,
        },
        "pillar_reasons": pillar_reasons,
        "rank_summary": rank_summary,
        "metrics": {
            "rsi14": round(rsi14, 1),
            "dev_ma25_pct": round(dev_ma25, 2),
            "bb_z": round(bb_z, 2),
            "vol_ratio_20": round(vol_ratio, 2),
            "up_down_vol_20": round(up_down_vol, 2),
            "atr14": round(atr, 2),
            "atr_pct": round((atr / close) * 100.0, 2) if close > 0 else 0.0,
            "avg_turnover_5d_oku": round(avg_to_5d / 1e8, 2),
            "rs_20d_vs_topix": round(rs_20d, 2) if np.isfinite(rs_20d) else None,
        },
        "dow_trend": d_trend,
        "cdl_label": str(getattr(row, "cdl_label", "通常足")),
        "style_label": style_label,
        "sector_theme_label": sector_theme_label,
        "sector_flow_score": round(sector_flow_score, 1) if sector_flow_score is not None else None,
        "regime_label": (regime_info or {}).get("regime_label", "中立"),
        "regime_reasons": (regime_info or {}).get("reasons", []),
        "pattern_bonus": pattern_bonus,
        "bonuses": bonus_notes,
        "dow_double_top_warn": dow_dt_warn,
        "dow_head_shoulders_warn": dow_hs_warn,
        "dow_double_bottom_bo": dow_db_bo,
        "penalties": penalty_notes,
        "rr_guardrail_note": " / ".join(guard_notes) if guard_notes else None,
        "is_thin_liquidity": is_thin_liquidity,
        "low_liquidity_flag": low_liquidity_flag,
    }

    return {
        "horizon": horizon,
        "base_score": base_score,
        "base_rank": base_rank,
        "option_bonus": option_bonus,
        "sector_bonus": sector_bonus,
        "regime_bonus": regime_bonus,
        "adjusted_score": adjusted_score,
        "adjusted_rank": adjusted_rank,
        "style_tag": style_tag,
        "style_label": style_label,
        "signal_close": close,
        **tp_sl,
        "indicator_details": details,
    }
