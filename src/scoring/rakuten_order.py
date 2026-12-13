"""楽天証券スマホアプリ「iSPEED」アルゴ注文・IFO注文レシピ自動生成モジュール."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.features.tick_size import add_ticks, round_to_tick


def build_rakuten_order_recipe(
    row: Any,
    score_res: dict[str, Any],
    params: dict[str, Any],
    asset_type: str = "JP_EQUITY",
    currency: str = "JPY",
) -> dict[str, Any]:
    """スタイル・ローソク足状態・TP/SL・ATRからiSPEED入力用の具体的アルゴ注文レシピを作成する."""
    horizon = score_res["horizon"]
    h_key = "short" if horizon == "SHORT" else "mid"
    rm_cfg = params.get("risk_management", {}).get(h_key, {})

    close = float(score_res["signal_close"])
    high_p = float(getattr(row, "high", close))
    open_p = float(getattr(row, "open", close))
    atr = float(score_res["indicator_details"]["metrics"]["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        atr = max(close * 0.025, 1.0)

    tp = float(score_res["tp_price"])
    sl = float(score_res["sl_price"])
    style_tag = score_res["style_tag"]
    is_bull = close >= open_p
    is_thin = bool(score_res["indicator_details"].get("is_thin_liquidity", False))

    gap_frac = float(params.get("evaluation", {}).get("gap_skip_tp_fraction", 0.40))
    gap_skip_price = round_to_tick(
        close + gap_frac * max(tp - close, atr),
        currency=currency,
        direction="down",
    )

    tr_start_atr = float(rm_cfg.get("trailing_start_atr", 1.5 if h_key == "short" else 2.2))
    tr_width_atr = float(rm_cfg.get("trailing_width_atr", 1.2 if h_key == "short" else 1.8))

    # 米国株の場合
    if asset_type == "US_EQUITY" or currency == "USD":
        tr_start_px = round_to_tick(close + tr_start_atr * atr, currency="USD", direction="up")
        tr_width_px = round(tr_width_atr * atr, 2)
        tr_width_pct = round((tr_width_px / close) * 100.0, 1)
        order_type = "米国株 IFD(トレイリング)注文" if style_tag == "BREAKOUT" else "米国株 IFD(利確/損切)注文"
        return {
            "order_type": order_type,
            "is_ispeed_supported": True,
            "entry_action": f"指値買い ${round(close, 2):.2f} 以下",
            "gap_skip_limit": f"${gap_skip_price:.2f} 超で寄り付いたら見送り",
            "settlement_tp": f"${tp:.2f} (+{score_res['reward_pct']}%)",
            "settlement_sl": f"${sl:.2f} ({score_res['risk_pct']}%)",
            "trailing_start": f"${tr_start_px:.2f} 到達でトレイル開始",
            "trailing_width": f"-${tr_width_px:.2f} (-{tr_width_pct}%)",
            "liquidity_badge": "米国株アルゴ同意書要",
            "guide": "iSPEED米国株のIFD注文で利確または逆指値/トレイリングをセット可能（米国株はIFO非対応のため、約定後に逆指値を設定する運用を推奨）。",
        }

    # 日本株・ETF: ブレイクアウト型 -> IFD（トレイリング）注文
    if style_tag == "BREAKOUT":
        tr_start_px = round_to_tick(close + tr_start_atr * atr, currency="JPY", direction="up")
        tr_width_val = round_to_tick(tr_width_atr * atr, currency="JPY", direction="nearest")
        tr_width_pct = round((tr_width_val / close) * 100.0, 1)
        buy_limit = round_to_tick(close + 0.15 * atr, currency="JPY", direction="nearest")
        badge = "板薄注意: アイスバーグ/スナイパー推奨" if is_thin else "東証(SOR有効)可"
        return {
            "order_type": "IFD（トレイリング）注文",
            "is_ispeed_supported": True,
            "entry_action": f"新規買 指値 {buy_limit:,.0f}円 (または成行)",
            "gap_skip_limit": f"{gap_skip_price:,.0f}円超のGUは見送り",
            "settlement_tp": f"参考利確目標 {tp:,.0f}円 (+{score_res['reward_pct']}%)",
            "settlement_sl": f"初期逆指値 {sl:,.0f}円以下で成行 ({score_res['risk_pct']}%)",
            "trailing_start": f"{tr_start_px:,.0f}円到達でトレイル開始",
            "trailing_width": f"高値から -{tr_width_val:,.0f}円 (-{tr_width_pct}%) で成行決済",
            "liquidity_badge": badge,
            "guide": "iSPEED「アルゴ注文 > IFD(トレイリング)」で初期損切り(SL)と利益追従幅を同時にサーバー監視させ、強い上昇トレンドの利益を最大化します。",
        }

    # 押し目・転換型だが当日の足が陰線・未確認 -> リザーブ注文（反発トリガー待ち）
    if not is_bull and style_tag in ("DIP_BUY", "REVERSAL"):
        trigger_px = add_ticks(high_p, 1, currency="JPY")
        buy_limit = round_to_tick(trigger_px + 0.25 * atr, currency="JPY", direction="up")
        badge = "落ちるナイフ回避・アイスバーグ併用可" if is_thin else "反発確認トリガー待機"
        return {
            "order_type": "リザーブ注文（反発確認→IFO）",
            "is_ispeed_supported": True,
            "entry_action": f"市場価格が {trigger_px:,.0f}円以上に到達で指値 {buy_limit:,.0f}円 発注",
            "gap_skip_limit": f"{gap_skip_price:,.0f}円超のGUは見送り",
            "settlement_tp": f"約定後 利確指値 {tp:,.0f}円 (+{score_res['reward_pct']}%)",
            "settlement_sl": f"約定後 損切逆指値 {sl:,.0f}円 ({score_res['risk_pct']}%)",
            "trailing_start": "—",
            "trailing_width": "—",
            "liquidity_badge": badge,
            "guide": "まだ陰線引けのため翌日続落リスクを回避。iSPEED「リザーブ注文」で本日高値上抜けを確認してからエントリー（または寄付き反発確認後にIFO発注）が安全です。",
        }

    # 押し目・転換型（陽線反発確認済み） -> IFO注文 (一番王道)
    buy_limit = round_to_tick(close - 0.10 * atr, currency="JPY", direction="nearest")
    badge = "板薄注意: アイスバーグ注文推奨" if is_thin else "東証(SOR有効)可"
    return {
        "order_type": "IFO注文（利確＋損切同時）",
        "is_ispeed_supported": True,
        "entry_action": f"新規買 指値 {buy_limit:,.0f}円 〜 {close:,.0f}円",
        "gap_skip_limit": f"{gap_skip_price:,.0f}円超で寄り付いたら見送り",
        "settlement_tp": f"利確指値 {tp:,.0f}円 (+{score_res['reward_pct']}%)",
        "settlement_sl": f"損切逆指値 {sl:,.0f}円以下で成行 ({score_res['risk_pct']}%)",
        "trailing_start": "—",
        "trailing_width": "—",
        "liquidity_badge": badge,
        "guide": "iSPEED「アルゴ注文 > IFO注文」で新規買い約定と同時に利確指値(TP)と損切り逆指値(SL)を自動発注します（スマホを閉じてもサーバー監視）。",
    }
