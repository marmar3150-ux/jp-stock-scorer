"""ハイブリッド（ダウ理論節目 × ATR上下限）利確(TP)・損切り(SL)・RR算出モジュール."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.features.tick_size import round_to_tick


def _finite(val: Any, default: float = np.nan) -> float:
    try:
        f = float(val)
        return f if np.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def compute_tp_sl(
    row: Any,
    style_tag: str,
    horizon: str,
    params: dict[str, Any],
    currency: str = "JPY",
) -> dict[str, Any]:
    """テクニカル根拠に基づく推奨SL/TPおよびリスクリワード比を算出する.

    見かけのRRを良くするための根拠なきTP引き上げは行わず、直近抵抗線がある場合は
    正直にその手前にTPを置くことで真の優位性（RR比）を計測する。
    """
    h_key = "short" if horizon == "SHORT" else "mid"
    cfg = params.get("risk_management", {}).get(h_key, {})

    sl_buf_atr = float(cfg.get("sl_buffer_atr", 0.30 if h_key == "short" else 0.35))
    sl_min_atr = float(cfg.get("sl_min_atr", 1.10 if h_key == "short" else 1.60))
    sl_max_atr = float(cfg.get("sl_max_atr", 2.40 if h_key == "short" else 3.40))
    sl_max_pct = float(cfg.get("sl_max_pct", 0.08 if h_key == "short" else 0.12))

    tp_res_buf_atr = float(cfg.get("tp_res_buffer_atr", 0.20 if h_key == "short" else 0.25))
    tp_default_atr = float(cfg.get("tp_default_atr", 2.60 if h_key == "short" else 4.50))
    tp_min_atr = float(cfg.get("tp_min_atr", 1.60 if h_key == "short" else 2.50))

    close = _finite(getattr(row, "close", np.nan))
    low_t = _finite(getattr(row, "low", close), close)
    atr = _finite(getattr(row, "atr14", np.nan), close * 0.025)
    if not np.isfinite(atr) or atr <= 0:
        atr = max(close * 0.025, 1.0)

    ma25 = _finite(getattr(row, "ma25", np.nan))
    ma75 = _finite(getattr(row, "ma75", np.nan))
    bb_upper2 = _finite(getattr(row, "bb_upper2", np.nan))
    high_20d_prev = _finite(getattr(row, "high_20d_prev", np.nan))

    if h_key == "short":
        sh1 = _finite(getattr(row, "dow_s_sh1", np.nan))
        sl1 = _finite(getattr(row, "dow_s_sl1", np.nan))
    else:
        sh1 = _finite(getattr(row, "dow_m_sh1", np.nan))
        if not np.isfinite(sh1):
            sh1 = _finite(getattr(row, "dow_s_sh1", np.nan))
        sl1 = _finite(getattr(row, "dow_m_sl1", np.nan))
        if not np.isfinite(sl1):
            sl1 = _finite(getattr(row, "dow_s_sl1", np.nan))

    # ------------------------------------------------------------------
    # 1. 損切りライン (SL) 算出: ダウ理論/構造節目を優先し、ATR上下限でガードレール
    # ------------------------------------------------------------------
    structural_sl = np.nan
    sl_reason = ""

    if style_tag == "BREAKOUT":
        # ブレイクした旧抵抗線(サポレジ転換)またはブレイク足の安値を基準
        cands: list[tuple[float, str]] = []
        if np.isfinite(sh1) and sh1 < close:
            cands.append((sh1 - sl_buf_atr * atr, "ブレイク抵抗線割れ(サポレジ転換否定)"))
        if np.isfinite(high_20d_prev) and high_20d_prev < close:
            cands.append((high_20d_prev - sl_buf_atr * atr, "20日高値ブレイク維持割れ"))
        cands.append((low_t - sl_buf_atr * atr, "ブレイク足安値割れ"))
        if np.isfinite(sl1) and sl1 < close:
            cands.append((sl1 - sl_buf_atr * atr, "直近押し安値(ダウ節目)割れ"))
        # 終値に最も近い現実的な構造サポートをまず選ぶ（その後ATR下限でノイズ刈り防止）
        valid_cands = [(p, r) for p, r in cands if p < close]
        if valid_cands:
            structural_sl, sl_reason = max(valid_cands, key=lambda x: x[0])
    else:
        # 押し目・トレンド転換型: ダウ直近押し安値を第一優先、なければサポートMA/直近安値
        if np.isfinite(sl1) and sl1 < close:
            structural_sl = sl1 - sl_buf_atr * atr
            sl_reason = "ダウ直近押し安値割れ"
        else:
            cands = []
            if np.isfinite(ma25) and close * 0.94 <= ma25 <= close:
                cands.append((ma25 - sl_buf_atr * atr, "25日移動平均サポート割れ"))
            if h_key == "mid" and np.isfinite(ma75) and close * 0.90 <= ma75 <= close:
                cands.append((ma75 - sl_buf_atr * atr, "75日移動平均サポート割れ"))
            cands.append((low_t - 0.5 * atr, "直近安値下抜け"))
            valid_cands = [(p, r) for p, r in cands if p < close]
            if valid_cands:
                structural_sl, sl_reason = max(valid_cands, key=lambda x: x[0])

    if not np.isfinite(structural_sl):
        structural_sl = close - 1.5 * atr
        sl_reason = "ATRボラティリティ基準逆指値"

    # ATR上下限クリップ + 最大パーセント損失キャップ
    floor_sl = max(close - sl_max_atr * atr, close * (1.0 - sl_max_pct))
    ceil_sl = close - sl_min_atr * atr

    if structural_sl > ceil_sl:
        raw_sl = ceil_sl
        sl_reason = f"{sl_reason} (ノイズ刈り防止: {sl_min_atr:.1f}ATR下限適用)"
    elif structural_sl < floor_sl:
        raw_sl = floor_sl
        sl_reason = f"{sl_reason} (最大損失キャップ適用)"
    else:
        raw_sl = structural_sl

    sl_price = round_to_tick(raw_sl, currency=currency, direction="down")
    if sl_price >= close:
        sl_price = round_to_tick(close - sl_min_atr * atr, currency=currency, direction="down")

    # ------------------------------------------------------------------
    # 2. 利確ライン (TP) 算出: 上値抵抗線優先（青天井ブレイク時はATR拡張目標）
    # ------------------------------------------------------------------
    tp_reason = ""
    raw_tp = np.nan

    if style_tag == "BREAKOUT":
        # ブレイク型: 頭上の壁を越えている想定のためATRベースN計算目標（もし更に上に明確なSH1があれば手前考慮）
        target_atr = close + tp_default_atr * atr
        if np.isfinite(sh1) and sh1 > close + tp_min_atr * atr and (sh1 - tp_res_buf_atr * atr) < target_atr:
            raw_tp = sh1 - tp_res_buf_atr * atr
            tp_reason = "上位スイング高値(戻り高値)手前"
        else:
            raw_tp = target_atr
            tp_reason = f"ブレイク拡大目標 (+{tp_default_atr:.1f}ATR)"
    else:
        # 押し目・転換型: 頭上に戻り高値がある場合は正直にその手前を第一目標に設定
        # 近すぎる微小高値(1.0ATR未満)ではなく、明確な上値抵抗線を探す
        sh1_m = _finite(getattr(row, "dow_m_sh1", np.nan))
        res_candidates: list[tuple[float, str]] = []
        if np.isfinite(sh1) and sh1 > close + 0.5 * atr:
            res_candidates.append((sh1 - tp_res_buf_atr * atr, "直近戻り高値(ダウ抵抗線)手前"))
        if np.isfinite(sh1_m) and sh1_m > close + tp_min_atr * atr:
            res_candidates.append((sh1_m - tp_res_buf_atr * atr, "中期戻り高値手前"))
        if np.isfinite(bb_upper2) and bb_upper2 > close + tp_min_atr * atr:
            res_candidates.append((bb_upper2, "ボリンジャーバンド +2σ到達目標"))

        if res_candidates:
            # 最も手前にある明確な抵抗線を目標（現実的な第一関門）として採用
            raw_tp, tp_reason = min(res_candidates, key=lambda x: x[0])
            # 抵抗線が近すぎて極端な異常値にならないよう最低 0.7 ATR だけは確保
            if raw_tp < close + 0.7 * atr:
                raw_tp = close + 0.7 * atr
        else:
            raw_tp = close + tp_default_atr * atr
            tp_reason = f"上値抵抗線クリア目標 (+{tp_default_atr:.1f}ATR)"

    tp_price = round_to_tick(raw_tp, currency=currency, direction="up")
    if tp_price <= close:
        tp_price = round_to_tick(close + tp_min_atr * atr, currency=currency, direction="up")

    risk = max(close - sl_price, 1e-6)
    reward = max(tp_price - close, 0.0)
    rr_ratio = round(reward / risk, 2)

    return {
        "tp_price": tp_price,
        "tp_reason": tp_reason,
        "sl_price": sl_price,
        "sl_reason": sl_reason,
        "risk_reward_ratio": rr_ratio,
        "risk_pct": round((sl_price / close - 1.0) * 100.0, 2),
        "reward_pct": round((tp_price / close - 1.0) * 100.0, 2),
    }


def apply_rank_with_rr_guardrail(
    score: float,
    rr_ratio: float,
    params: dict[str, Any],
) -> tuple[str, str | None]:
    """スコア基準 + リスクリワード比ガードレールで最終ランク(S/A/B/C)を決定する."""
    r_cfg = params.get("ranks", {})
    s_min = float(r_cfg.get("S_min_score", 78.0))
    a_min = float(r_cfg.get("A_min_score", 65.0))
    b_min = float(r_cfg.get("B_min_score", 50.0))

    rr_cfg = r_cfg.get("rr_guardrails", {})
    s_min_rr = float(rr_cfg.get("S_min_rr", 1.5))
    a_min_rr = float(rr_cfg.get("A_min_rr", 1.2))

    if score >= s_min:
        raw_rank = "S"
    elif score >= a_min:
        raw_rank = "A"
    elif score >= b_min:
        raw_rank = "B"
    else:
        raw_rank = "C"

    final_rank = raw_rank
    capped_reason = None

    if raw_rank == "S" and rr_ratio < s_min_rr:
        if rr_ratio >= a_min_rr:
            final_rank = "A"
            capped_reason = f"RR比 {rr_ratio:.2f} < {s_min_rr:.1f} のため S→A 制限"
        else:
            final_rank = "B"
            capped_reason = f"RR比 {rr_ratio:.2f} < {a_min_rr:.1f} のため S→B 制限"
    elif raw_rank == "A" and rr_ratio < a_min_rr:
        final_rank = "B"
        capped_reason = f"RR比 {rr_ratio:.2f} < {a_min_rr:.1f} のため A→B 制限"

    return final_rank, capped_reason


def apply_headwind_rank_cap(
    rank: str,
    style_tag: str,
    regime_bonus: float,
    sector_bonus: float,
    asset_type: str,
    code_str: str,
    params: dict[str, Any],
) -> tuple[str, str | None]:
    """地合い・セクター逆風時に実践ランクへ上限キャップを適用する."""
    hw_cfg = params.get("ranks", {}).get("headwind_caps", {})
    if not hw_cfg.get("enabled", True) or asset_type == "US_EQUITY":
        return rank, None

    order = {"S": 3, "A": 2, "B": 1, "C": 0}

    def _cap(cur_rk: str, max_rk: str) -> str:
        return max_rk if order.get(cur_rk, 0) > order.get(max_rk, 0) else cur_rk

    cur = rank
    reasons: list[str] = []

    s_min_reg = float(hw_cfg.get("s_min_regime_bonus", 0.0))
    s_min_sec = float(hw_cfg.get("s_min_sector_bonus", 0.0))
    if cur == "S" and (regime_bonus < s_min_reg or sector_bonus < s_min_sec):
        cur = _cap(cur, "A")
        reasons.append("地合い/セクター逆風のため実践S→A制限")

    sev_reg = float(hw_cfg.get("severe_caution_regime", -4.0))
    bo_reg = float(hw_cfg.get("breakout_caution_regime", -2.0))
    dip_exempt = float(hw_cfg.get("dip_strong_theme_exempt", 3.0))

    if style_tag == "BREAKOUT":
        if regime_bonus <= sev_reg:
            if cur != "C":
                cur = _cap(cur, "C")
                reasons.append("地合い警戒下の高値ブレイク見送り(C制限)")
        elif regime_bonus <= bo_reg or sector_bonus < 0.0:
            if cur in ("S", "A"):
                cur = _cap(cur, "B")
                reasons.append("逆風下のブレイクダマシ防止(最大B)")
    else:
        if regime_bonus <= sev_reg and sector_bonus < dip_exempt:
            if cur in ("S", "A"):
                cur = _cap(cur, "B")
                reasons.append("地合い警戒かつ強テーマ外のため最大B")

    return cur, (" / ".join(reasons) if reasons else None)

