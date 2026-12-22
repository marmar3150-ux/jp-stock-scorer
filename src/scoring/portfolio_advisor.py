"""仮想ポートフォリオ（非公開）の売り・SL調整アラートおよび推奨買い判定モジュール.

dashboard_builder.py 内のクライアントサイドJSロジック（localStorage）と同一ルールで、
GitHub Secret `PORTFOLIO_JSON`（または gitignored なローカル `data/portfolio_local.json`）を評価し、
非公開の Gmail / Discord / Slack 通知文へ反映するためのレポートを生成する。

プライバシー原則:
- 生の `PORTFOLIO_JSON` や資産額・保有銘柄を標準出力や公開HTMLへ出力しない。
"""

from __future__ import annotations

import base64
import json
import math
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_PORTFOLIO_SETTINGS: dict[str, Any] = {
    "initial_capital": 1_000_000.0,
    "risk_per_trade_pct": 1.5,
    "max_single_pct": 25.0,
    "max_heat_pct": 6.0,
    "use_brake": True,
}

_RANK_ORDER: dict[str, int] = {"S": 3, "A": 2, "B": 1, "C": 0}


def _fmt_price(val: float, currency: str) -> str:
    if currency == "USD":
        return f"${val:.2f}"
    s = f"{val:,.1f}"
    if s.endswith(".0"):
        s = s[:-2]
    return f"{s}円"


def _fmt_jpy(val: float) -> str:
    return f"{round(val):,}円"


def _days_between(d1: str, d2: str) -> int:
    if not d1 or not d2:
        return 0
    try:
        dt1 = datetime.strptime(str(d1)[:10], "%Y-%m-%d")
        dt2 = datetime.strptime(str(d2)[:10], "%Y-%m-%d")
        return max(0, (dt2 - dt1).days)
    except ValueError:
        return 0


def _biz_days_between(d1: str, d2: str) -> int:
    """d1 < d <= d2 の平日(月〜金)営業日数を返す."""
    if not d1 or not d2:
        return 0
    try:
        dt1 = datetime.strptime(str(d1)[:10], "%Y-%m-%d").date()
        dt2 = datetime.strptime(str(d2)[:10], "%Y-%m-%d").date()
    except ValueError:
        return 0
    if dt2 <= dt1:
        return 0
    cnt = 0
    cur = dt1 + timedelta(days=1)
    while cur <= dt2:
        if cur.weekday() < 5:
            cnt += 1
        cur += timedelta(days=1)
    return cnt


def load_portfolio_config(
    env_var: str = "PORTFOLIO_JSON",
    local_path: Path | None = None,
) -> dict[str, Any] | None:
    """環境変数（生JSONまたはBase64 JSON）またはローカルJSONファイルからポートフォリオ設定を読み込む."""
    raw = os.environ.get(env_var, "").strip()
    if not raw and local_path is not None and local_path.exists():
        try:
            raw = local_path.read_text(encoding="utf-8").strip()
        except OSError:
            print("  [WARN] PORTFOLIO_JSON の読み込みに失敗したためスキップします")
            return None

    if not raw:
        return None

    obj: Any = None
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        try:
            decoded = base64.b64decode(raw, validate=True).decode("utf-8")
            obj = json.loads(decoded)
        except Exception:
            print("  [WARN] PORTFOLIO_JSON の解析に失敗したためスキップします")
            return None
    except Exception:
        print("  [WARN] PORTFOLIO_JSON の解析に失敗したためスキップします")
        return None

    if not isinstance(obj, dict):
        print("  [WARN] PORTFOLIO_JSON の形式が不正なためスキップします")
        return None
    if not isinstance(obj.get("positions"), list) and not isinstance(obj.get("settings"), dict):
        print("  [WARN] PORTFOLIO_JSON に有効な settings / positions がないためスキップします")
        return None

    raw_settings = obj.get("settings") if isinstance(obj.get("settings"), dict) else {}
    merged_settings = {**DEFAULT_PORTFOLIO_SETTINGS, **raw_settings}
    merged_settings["initial_capital"] = max(10_000.0, float(merged_settings["initial_capital"] or 1_000_000.0))
    merged_settings["risk_per_trade_pct"] = min(10.0, max(0.2, float(merged_settings["risk_per_trade_pct"] or 1.5)))
    merged_settings["max_single_pct"] = min(100.0, max(5.0, float(merged_settings["max_single_pct"] or 25.0)))
    merged_settings["max_heat_pct"] = min(30.0, max(1.0, float(merged_settings["max_heat_pct"] or 6.0)))
    merged_settings["use_brake"] = bool(merged_settings.get("use_brake", True))

    return {
        "settings": merged_settings,
        "positions": [p for p in (obj.get("positions") or []) if isinstance(p, dict)],
        "closed_trades": [t for t in (obj.get("closed_trades") or []) if isinstance(t, dict)],
    }


def evaluate_sell_alert(
    pos: dict[str, Any],
    sig_item: dict[str, Any] | None,
    fdf: pd.DataFrame | None,
    regime_info: dict[str, Any] | None,
    as_of_date: str,
    cur_px: float,
    pnl_pct: float,
    days_held: int,
) -> dict[str, Any]:
    """保有ポジションの売り・SL調整アラートを6段階優先順位で判定する."""
    entry_date = str(pos.get("entry_date", ""))
    is_same_day_entry = (entry_date == str(as_of_date))
    bar_low = cur_px
    bar_high = cur_px

    if fdf is not None and not fdf.empty:
        last_row = fdf.iloc[-1]
        bar_date = str(last_row.get("date", ""))
        if not is_same_day_entry and entry_date != bar_date:
            low_val = last_row.get("low")
            high_val = last_row.get("high")
            if pd.notna(low_val):
                bar_low = float(low_val)
            if pd.notna(high_val):
                bar_high = float(high_val)

    tp = float(pos.get("tp_price") or 0.0)
    sl = float(pos.get("sl_price") or 0.0)
    horizon = str(pos.get("horizon", "short")).lower()
    currency = str(pos.get("currency", "JPY"))
    entry_price = float(pos.get("entry_price") or 0.0)

    sc: dict[str, Any] | None = None
    if sig_item:
        sc = sig_item.get(horizon) or sig_item.get("short") or sig_item.get("mid")

    if sl > 0 and (cur_px <= sl or bar_low <= sl):
        return {
            "code": "SL_HIT",
            "severity": 5,
            "short_tag": "🚨 損切撤退",
            "badge": "🚨 損切り到達・撤退推奨",
            "note": f"現在値/安値がSL({_fmt_price(sl, currency)})に到達",
        }
    if tp > 0 and (cur_px >= tp or bar_high >= tp):
        return {
            "code": "TP_HIT",
            "severity": 4,
            "short_tag": "🎯 利確売り",
            "badge": "🎯 利確到達・売り推奨",
            "note": f"現在値/高値がTP({_fmt_price(tp, currency)})に到達",
        }
    if horizon == "mid" and not bool(pos.get("breakeven_locked", False)) and pnl_pct >= 4.5:
        digits = 2 if currency == "USD" else 1
        be_px = round(entry_price * 1.002, digits)
        return {
            "code": "BE_LOCK",
            "severity": 3,
            "short_tag": "🔒 SL建値引上げ",
            "badge": "🔒 建値ロック発動・SL引上げ推奨",
            "note": f"含み益{pnl_pct:+.2f}%達成。SLを建値+0.2%({_fmt_price(be_px, currency)})へ引上げ推奨",
        }

    if sc:
        det = sc.get("indicator_details") or sc.get("details") or {}
        cdl = str(det.get("cdl_label") or "")
        reg_b = float((regime_info or {}).get("regime_bonus") or 0.0)
        bad_reasons: list[str] = []
        if "大陰線安値引け" in cdl:
            bad_reasons.append("大陰線安値引け")
        if det.get("dow_head_shoulders_warn"):
            bad_reasons.append("三尊警戒")
        elif det.get("dow_double_top_warn"):
            bad_reasons.append("ダブルトップ警戒")
        if det.get("dow_trend") == "DOWNTREND":
            bad_reasons.append("ダウ下降転換")
        if sc.get("adjusted_rank") == "C" and reg_b < 0:
            bad_reasons.append("弱気地合い×実践C")
        if bad_reasons:
            return {
                "code": "CHART_WARN",
                "severity": 2,
                "short_tag": "⚠️ 売り検討",
                "badge": "⚠️ チャート悪化・縮小/手仕舞い検討",
                "note": "・".join(bad_reasons),
            }

    max_cal_days = 42 if horizon == "mid" else 14
    if days_held >= max_cal_days:
        return {
            "code": "TIME_EXIT",
            "severity": 1,
            "short_tag": "⏱️ 期限見直し",
            "badge": "⏱️ 保有期間超過・入替検討",
            "note": f"保有{days_held}日経過(目安{max_cal_days}日)。資金効率見直し検討",
        }

    to_tp = f"{(tp / cur_px - 1.0) * 100.0:+.2f}%" if (tp > 0 and cur_px > 0) else "—"
    to_sl = f"{(sl / cur_px - 1.0) * 100.0:+.2f}%" if (sl > 0 and cur_px > 0) else "—"
    return {
        "code": "HOLD",
        "severity": 0,
        "short_tag": "✅ 保有継続",
        "badge": "✅ 保有継続",
        "note": f"TPまで{to_tp} ／ SLまで{to_sl}",
    }


def eval_portfolio_adjustment(
    item: dict[str, Any],
    sc: dict[str, Any],
    pf_metrics: dict[str, Any],
    regime_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """残高×地合い・総リスク(Heat)・同一テーマ重複のブレーキ減点とPFランクを算出する."""
    s = pf_metrics["settings"]
    reg = float((regime_info or {}).get("regime_bonus") or 0.0)
    base_adj_score = float(sc.get("adjusted_score") or 0.0)
    base_adj_rank = str(sc.get("adjusted_rank") or sc.get("base_rank") or "C")
    penalty = 0
    reasons: list[str] = []
    blocked = False
    cap_rank = base_adj_rank
    brake_level = "none"

    if s.get("use_brake", True):
        invested_pct = float(pf_metrics["invested_pct"])
        heat_pct = float(pf_metrics["heat_pct"])
        max_heat_pct = float(s["max_heat_pct"])

        if reg <= -2.0 and invested_pct >= 30.0:
            penalty += 8
            reasons.append(f"地合い弱気×投資比率{invested_pct:.0f}%: 新規リスク抑制(-8pt)")
            brake_level = "warn"
        elif reg <= 0.0 and invested_pct >= 50.0:
            penalty += 6
            reasons.append("地合い中立以下×余力低下: キャッシュ温存(-6pt)")
            brake_level = "warn"
        elif invested_pct >= 75.0:
            penalty += 5
            reasons.append("現金余力25%未満: 買付枠逼迫(-5pt)")
            brake_level = "warn"

        if heat_pct >= max_heat_pct:
            penalty += 12
            reasons.append(f"総リスク上限({max_heat_pct}%)到達: 新規見送り推奨(-12pt)")
            blocked = True
            brake_level = "block"
            if _RANK_ORDER.get(cap_rank, 0) > _RANK_ORDER["B"]:
                cap_rank = "B"

        held_themes: dict[str, str] = pf_metrics["held_themes"]
        code = str(item.get("code", ""))
        overlap_theme = next(
            (th for th in (item.get("themes") or []) if th in held_themes and held_themes[th] != code),
            None,
        )
        if overlap_theme:
            penalty += 3
            reasons.append(f"同一テーマ「{overlap_theme}」保有中(-3pt)")
            if brake_level == "none":
                brake_level = "info"

    pf_score = max(0.0, min(100.0, base_adj_score - penalty))
    pf_rank = "S" if pf_score >= 78 else "A" if pf_score >= 66 else "B" if pf_score >= 52 else "C"
    if _RANK_ORDER.get(pf_rank, 0) > _RANK_ORDER.get(cap_rank, 0):
        pf_rank = cap_rank

    return {
        "penalty": penalty,
        "reasons": reasons,
        "pf_score": round(pf_score, 1),
        "pf_rank": pf_rank,
        "blocked": blocked,
        "brake_level": brake_level,
    }


def calc_recommended_size(
    item: dict[str, Any],
    sc: dict[str, Any],
    pf_metrics: dict[str, Any],
    regime_info: dict[str, Any] | None,
) -> dict[str, Any]:
    """1R固定リスク基準の推奨株数（日本株単元/かぶミニ、米国株1株単位）を算出する."""
    s = pf_metrics["settings"]
    currency = str(item.get("currency", "JPY"))
    fx = float(pf_metrics["fx"]) if currency == "USD" else 1.0
    close = float(item.get("close") or 0.0)
    sl = float(sc.get("sl_price") or 0.0)
    if close <= 0:
        return {
            "shares": 0,
            "kabu_mini": 0,
            "default_shares": 1,
            "cost_jpy": 0.0,
            "risk_jpy": 0.0,
            "risk_pct": 0.0,
            "size_short": "価格なし",
            "label": "価格データなし",
        }

    total_equity = float(pf_metrics["total_equity_jpy"])
    cash_jpy = float(pf_metrics["cash_jpy"])
    current_heat_jpy = float(pf_metrics["current_heat_jpy"])
    risk_per_share = max(close - sl, close * 0.005)
    reg = float((regime_info or {}).get("regime_bonus") or 0.0)
    reg_scale = 0.7 if (reg < 0 and s.get("use_brake", True)) else 1.0

    risk_budget_jpy = total_equity * (float(s["risk_per_trade_pct"]) / 100.0) * reg_scale
    rem_heat_jpy = max(0.0, total_equity * (float(s["max_heat_pct"]) / 100.0) - current_heat_jpy)
    eff_risk_jpy = min(risk_budget_jpy, rem_heat_jpy)
    max_single_jpy = total_equity * (float(s["max_single_pct"]) / 100.0)
    eff_budget_jpy = min(max_single_jpy, max(0.0, cash_jpy))

    if eff_risk_jpy <= 0 or eff_budget_jpy <= 0:
        return {
            "shares": 0,
            "kabu_mini": 0,
            "default_shares": 1,
            "cost_jpy": 0.0,
            "risk_jpy": 0.0,
            "risk_pct": 0.0,
            "size_short": "0株(枠上限)",
            "label": "⚠️ 余力または総リスク枠が上限のため新規0株推奨",
        }

    by_risk = eff_risk_jpy / (risk_per_share * fx)
    by_cash = eff_budget_jpy / (close * fx)
    raw_shares = max(0, math.floor(min(by_risk, by_cash)))

    if currency == "USD":
        cost_jpy = raw_shares * close * fx
        risk_jpy = raw_shares * risk_per_share * fx
        risk_pct = (risk_jpy / total_equity) * 100.0
        if raw_shares >= 1:
            size_short = f"{raw_shares}株(約{_fmt_jpy(cost_jpy)})"
            lbl = f"推奨: {raw_shares}株 (約{_fmt_jpy(cost_jpy)} / SL時 -{_fmt_jpy(risk_jpy)}={risk_pct:.1f}%)"
        else:
            size_short = "0株(枠不足)"
            lbl = f"余力・リスク枠不足（1株 約{_fmt_jpy(close * fx)}）"
        return {
            "shares": raw_shares,
            "kabu_mini": raw_shares,
            "default_shares": max(1, raw_shares),
            "cost_jpy": cost_jpy,
            "risk_jpy": risk_jpy,
            "risk_pct": risk_pct,
            "size_short": size_short,
            "label": lbl,
        }

    lot_shares = (raw_shares // 100) * 100
    if lot_shares >= 100:
        cost_jpy = lot_shares * close
        risk_jpy = lot_shares * risk_per_share
        risk_pct = (risk_jpy / total_equity) * 100.0
        note = " ※弱気0.7x抑制" if reg_scale < 1.0 else ""
        return {
            "shares": lot_shares,
            "kabu_mini": raw_shares,
            "default_shares": lot_shares,
            "cost_jpy": cost_jpy,
            "risk_jpy": risk_jpy,
            "risk_pct": risk_pct,
            "size_short": f"{lot_shares}株(約{_fmt_jpy(cost_jpy)})",
            "label": f"推奨: {lot_shares}株 ({_fmt_jpy(cost_jpy)} / SL時 -{_fmt_jpy(risk_jpy)}={risk_pct:.1f}%){note}",
        }

    if raw_shares >= 1:
        cost_jpy = raw_shares * close
        risk_jpy = raw_shares * risk_per_share
        risk_pct = (risk_jpy / total_equity) * 100.0
        return {
            "shares": 0,
            "kabu_mini": raw_shares,
            "default_shares": raw_shares,
            "cost_jpy": cost_jpy,
            "risk_jpy": risk_jpy,
            "risk_pct": risk_pct,
            "size_short": f"ミニ{raw_shares}株(約{_fmt_jpy(cost_jpy)})",
            "label": f"単元超過（かぶミニ目安: {raw_shares}株 / 約{_fmt_jpy(cost_jpy)} / SL時 -{_fmt_jpy(risk_jpy)}={risk_pct:.1f}%）",
        }

    return {
        "shares": 0,
        "kabu_mini": 0,
        "default_shares": 1,
        "cost_jpy": 0.0,
        "risk_jpy": 0.0,
        "risk_pct": 0.0,
        "size_short": "0株(株価高め)",
        "label": "予算・リスク枠に対して株価が高め（見送り推奨）",
    }


def evaluate_portfolio_for_notification(
    pf_cfg: dict[str, Any],
    latest_signals_map: dict[str, dict[str, Any]],
    feature_dfs: dict[str, pd.DataFrame],
    regime_info: dict[str, Any] | None,
    as_of_date: str,
    usd_jpy_rate: float = 155.0,
) -> dict[str, Any]:
    """非公開通知向けに保有ポジションの売り/SLアラートと残高反映の推奨買い候補を算出する."""
    settings = {**DEFAULT_PORTFOLIO_SETTINGS, **(pf_cfg.get("settings") or {})}
    fx = float(usd_jpy_rate) if (usd_jpy_rate and usd_jpy_rate > 50.0) else 155.0
    realized_pnl_jpy = sum(float(t.get("pnl_jpy") or 0.0) for t in (pf_cfg.get("closed_trades") or []))

    invested_cost_jpy = 0.0
    invested_market_jpy = 0.0
    current_heat_jpy = 0.0
    held_codes: set[str] = set()
    held_themes: dict[str, str] = {}
    evaluated_positions: list[dict[str, Any]] = []

    for pos in (pf_cfg.get("positions") or []):
        code = str(pos.get("code") or "").strip()
        if not code:
            continue
        shares = float(pos.get("shares") or 0.0)
        entry_price = float(pos.get("entry_price") or 0.0)
        if shares <= 0 or entry_price <= 0:
            continue

        sig_item = latest_signals_map.get(code)
        currency = str(pos.get("currency") or (sig_item.get("currency") if sig_item else "JPY"))
        rate = fx if currency == "USD" else 1.0
        cur_px = float(sig_item["close"]) if (sig_item and sig_item.get("close") is not None) else entry_price
        cost_jpy = entry_price * shares * rate
        mkt_jpy = cur_px * shares * rate
        pnl_jpy = mkt_jpy - cost_jpy
        pnl_pct = ((cur_px / entry_price - 1.0) * 100.0) if entry_price > 0 else 0.0
        sl_price = float(pos.get("sl_price") or 0.0)
        sl_risk_per_share = max(0.0, entry_price - sl_price)
        heat_jpy = sl_risk_per_share * shares * rate
        days_held = _days_between(str(pos.get("entry_date", "")), as_of_date)
        biz_days_held = _biz_days_between(str(pos.get("entry_date", "")), as_of_date)
        pos_horizon = str(pos.get("horizon", "short")).lower()
        pos_sc = (sig_item.get(pos_horizon) or sig_item.get("short") or sig_item.get("mid")) if sig_item else None
        live_score = float(pos_sc.get("adjusted_score")) if (pos_sc and pos_sc.get("adjusted_score") is not None) else None
        live_rank = str(pos_sc.get("adjusted_rank") or pos_sc.get("base_rank") or "") if pos_sc else ""

        pos_norm = {**pos, "code": code, "currency": currency, "entry_price": entry_price, "shares": shares}
        alert = evaluate_sell_alert(
            pos=pos_norm,
            sig_item=sig_item,
            fdf=feature_dfs.get(code),
            regime_info=regime_info,
            as_of_date=as_of_date,
            cur_px=cur_px,
            pnl_pct=pnl_pct,
            days_held=days_held,
        )

        invested_cost_jpy += cost_jpy
        invested_market_jpy += mkt_jpy
        current_heat_jpy += heat_jpy
        held_codes.add(code)

        themes = list((sig_item.get("themes") if sig_item else None) or (pos.get("themes") or []))
        for th in themes:
            if th not in held_themes:
                held_themes[str(th)] = code

        evaluated_positions.append(
            {
                "pos_id": str(pos.get("id") or f"idx_{len(evaluated_positions)}_{code}"),
                "code": code,
                "name": str((sig_item.get("name") if sig_item else None) or pos.get("name") or code),
                "currency": currency,
                "horizon": pos_horizon,
                "shares": int(round(shares)),
                "entry_price": entry_price,
                "cur_px": cur_px,
                "cur_px_str": _fmt_price(cur_px, currency),
                "mkt_jpy": round(mkt_jpy),
                "heat_jpy": round(heat_jpy),
                "pnl_jpy": round(pnl_jpy),
                "pnl_pct": round(pnl_pct, 2),
                "days_held": days_held,
                "biz_days_held": biz_days_held,
                "themes": themes,
                "live_score": live_score,
                "live_rank": live_rank,
                "sell_alert": alert,
            }
        )

    unrealized_pnl_jpy = invested_market_jpy - invested_cost_jpy
    cash_jpy = float(settings["initial_capital"]) + realized_pnl_jpy - invested_cost_jpy
    total_equity_jpy = max(1.0, cash_jpy + invested_market_jpy)
    invested_pct = (invested_market_jpy / total_equity_jpy) * 100.0
    cash_pct = (cash_jpy / total_equity_jpy) * 100.0
    heat_pct = (current_heat_jpy / total_equity_jpy) * 100.0
    max_heat_pct = float(settings["max_heat_pct"])
    reg = float((regime_info or {}).get("regime_bonus") or 0.0)

    blocked_by_heat = bool(settings.get("use_brake", True) and heat_pct >= max_heat_pct)
    if not settings.get("use_brake", True):
        brake_short = "ブレーキOFF"
    elif blocked_by_heat:
        brake_short = "総リスク上限到達(見送り)"
    elif reg <= -2.0 and invested_pct >= 30.0:
        brake_short = "弱気×余力低下(-8pt/0.7x)"
    elif reg <= 0.0 and invested_pct >= 50.0:
        brake_short = "中立以下×余力低下(-6pt)"
    elif invested_pct >= 75.0:
        brake_short = "余力25%未満(-5pt)"
    else:
        brake_short = "良好"

    pf_metrics: dict[str, Any] = {
        "settings": settings,
        "fx": fx,
        "realized_pnl_jpy": round(realized_pnl_jpy),
        "invested_cost_jpy": round(invested_cost_jpy),
        "invested_market_jpy": round(invested_market_jpy),
        "unrealized_pnl_jpy": round(unrealized_pnl_jpy),
        "cash_jpy": round(cash_jpy),
        "total_equity_jpy": round(total_equity_jpy),
        "invested_pct": round(invested_pct, 1),
        "cash_pct": round(cash_pct, 1),
        "current_heat_jpy": round(current_heat_jpy),
        "heat_pct": round(heat_pct, 1),
        "max_heat_pct": max_heat_pct,
        "held_codes": held_codes,
        "held_themes": held_themes,
        "blocked_by_heat": blocked_by_heat,
        "brake_short": brake_short,
    }

    sell_alerts = [p for p in evaluated_positions if p["sell_alert"]["severity"] >= 1]
    sell_alerts.sort(key=lambda p: (-p["sell_alert"]["severity"], p["pnl_pct"]))
    urgent_sell_count = sum(1 for p in sell_alerts if p["sell_alert"]["severity"] >= 2)

    def _collect_buys(horizon_key: str) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        for code, item in latest_signals_map.items():
            if code in held_codes:
                continue
            sc = item.get(horizon_key)
            if not sc:
                continue
            adj = eval_portfolio_adjustment(item, sc, pf_metrics, regime_info)
            if adj["blocked"] or adj["pf_rank"] not in ("S", "A"):
                continue
            sz = calc_recommended_size(item, sc, pf_metrics, regime_info)
            currency = str(item.get("currency", "JPY"))
            can_buy = (sz["shares"] >= 1) if currency == "USD" else (sz["shares"] >= 100 or sz["kabu_mini"] >= 1)
            if not can_buy:
                continue
            cands.append(
                {
                    "code": code,
                    "name": str(item.get("name") or code),
                    "is_watchlist": bool(item.get("is_watchlist", False)),
                    "horizon": horizon_key,
                    "pf_score": adj["pf_score"],
                    "pf_rank": adj["pf_rank"],
                    "penalty": adj["penalty"],
                    "base_adj_score": round(float(sc.get("adjusted_score") or 0.0), 1),
                    "risk_reward_ratio": round(float(sc.get("risk_reward_ratio") or 0.0), 2),
                    "size_short": sz["size_short"],
                    "size_label": sz["label"],
                    "rakuten_order_type": str(sc.get("rakuten_order_type") or ""),
                }
            )
        cands.sort(key=lambda x: (x["pf_score"], x["base_adj_score"], 1 if x["is_watchlist"] else 0), reverse=True)
        return cands[:5]

    sw_short = find_switch_proposals(evaluated_positions, latest_signals_map, pf_metrics, regime_info, "short")
    sw_mid = find_switch_proposals(evaluated_positions, latest_signals_map, pf_metrics, regime_info, "mid")

    return {
        **pf_metrics,
        "position_count": len(evaluated_positions),
        "sell_alerts": sell_alerts,
        "urgent_sell_count": urgent_sell_count,
        "switch_proposals_short": sw_short,
        "switch_proposals_mid": sw_mid,
        "switch_count": len(sw_short) + len(sw_mid),
        "buy_candidates_short": _collect_buys("short"),
        "buy_candidates_mid": _collect_buys("mid"),
    }


def find_switch_proposals(
    evaluated_positions: list[dict[str, Any]],
    latest_signals_map: dict[str, dict[str, Any]],
    pf_metrics: dict[str, Any],
    regime_info: dict[str, Any] | None,
    horizon_key: str = "short",
    max_proposals: int = 3,
) -> list[dict[str, Any]]:
    """案1（バランス型）の銘柄入れ替え提案を算出する.

    発動条件（すべて必須）:
      1. 余力/Heat枠が逼迫し、新規実践S(RR>=1.8)をそのまま買えない状態
      2. 保有株が3営業日以上経過・SL/TP未到達・現在チャート実践B以下
      3. スコア差 (新規実践S - 保有株) >= +20.0pt
      4. 入替後の仮想状態（売却代金回収・Heat解放・テーマ更新）で新規Sが実行可能
    """
    if not evaluated_positions:
        return []

    held_codes = set(pf_metrics.get("held_codes") or set())
    total_equity = float(pf_metrics.get("total_equity_jpy") or 1.0)
    cash_pct = float(pf_metrics.get("cash_pct") or 0.0)

    # 1. 枠逼迫でそのまま買えない強S候補を収集
    constrained_buys: list[tuple[float, float, str, dict[str, Any], dict[str, Any]]] = []
    for code, item in latest_signals_map.items():
        if code in held_codes:
            continue
        sc = item.get(horizon_key)
        if not sc:
            continue
        adj_rk = str(sc.get("adjusted_rank") or sc.get("base_rank") or "C")
        rr = float(sc.get("risk_reward_ratio") or 0.0)
        if adj_rk != "S" or rr < 1.8:
            continue
        adj_now = eval_portfolio_adjustment(item, sc, pf_metrics, regime_info)
        sz_now = calc_recommended_size(item, sc, pf_metrics, regime_info)
        currency = str(item.get("currency", "JPY"))
        can_buy_now = (sz_now["shares"] >= 1) if currency == "USD" else (sz_now["shares"] >= 100 or sz_now["kabu_mini"] >= 1)
        is_constrained = (
            bool(adj_now["blocked"])
            or adj_now["pf_rank"] != "S"
            or (not can_buy_now)
            or (cash_pct < 25.0 and currency != "USD" and sz_now["shares"] < 100)
        )
        if not is_constrained:
            continue
        constrained_buys.append((float(sc.get("adjusted_score") or 0.0), rr, code, item, sc))

    if not constrained_buys:
        return []
    constrained_buys.sort(key=lambda x: (x[0], x[1]), reverse=True)

    # 2. 売却対象となる保有株（3営業日以上・SL/TP未到達・現在実践B/C）
    victims: list[dict[str, Any]] = []
    for p in evaluated_positions:
        if int(p.get("biz_days_held") or 0) < 3:
            continue
        al_code = str((p.get("sell_alert") or {}).get("code") or "")
        if al_code in ("SL_HIT", "TP_HIT"):
            continue
        sig_item = latest_signals_map.get(str(p.get("code") or ""))
        if not sig_item:
            continue
        p_hz = str(p.get("horizon") or horizon_key).lower()
        sell_sc = sig_item.get(p_hz) or sig_item.get(horizon_key)
        if not sell_sc:
            continue
        sell_rk = str(sell_sc.get("adjusted_rank") or sell_sc.get("base_rank") or "")
        if sell_rk not in ("B", "C"):
            continue
        sell_score = float(sell_sc.get("adjusted_score") or 0.0)
        victims.append({**p, "_sell_rank": sell_rk, "_sell_score": sell_score})

    if not victims:
        return []
    victims.sort(key=lambda x: x["_sell_score"])

    used_pos_ids: set[str] = set()
    used_buy_codes: set[str] = set()
    proposals: list[dict[str, Any]] = []

    for buy_score, buy_rr, buy_code, buy_item, buy_sc in constrained_buys:
        if buy_code in used_buy_codes:
            continue
        for v in victims:
            vid = str(v["pos_id"])
            if vid in used_pos_ids:
                continue
            score_gap = buy_score - float(v["_sell_score"])
            if score_gap < 20.0:
                continue

            # 3. 仮想売却後の残高・Heat・テーマで再判定
            freed_mkt = float(v.get("mkt_jpy") or 0.0)
            freed_heat = float(v.get("heat_jpy") or 0.0)
            new_cash = float(pf_metrics.get("cash_jpy") or 0.0) + freed_mkt
            new_inv = max(0.0, float(pf_metrics.get("invested_market_jpy") or 0.0) - freed_mkt)
            new_heat = max(0.0, float(pf_metrics.get("current_heat_jpy") or 0.0) - freed_heat)
            new_themes: dict[str, str] = {}
            for op in evaluated_positions:
                if str(op["pos_id"]) == vid:
                    continue
                for th in (op.get("themes") or []):
                    if th not in new_themes:
                        new_themes[str(th)] = str(op["code"])

            post_metrics: dict[str, Any] = {
                **pf_metrics,
                "cash_jpy": new_cash,
                "cash_pct": (new_cash / total_equity) * 100.0,
                "invested_market_jpy": new_inv,
                "invested_pct": (new_inv / total_equity) * 100.0,
                "current_heat_jpy": new_heat,
                "heat_pct": (new_heat / total_equity) * 100.0,
                "held_themes": new_themes,
            }
            post_adj = eval_portfolio_adjustment(buy_item, buy_sc, post_metrics, regime_info)
            if post_adj["blocked"] or post_adj["pf_rank"] != "S":
                continue
            post_sz = calc_recommended_size(buy_item, buy_sc, post_metrics, regime_info)
            currency = str(buy_item.get("currency", "JPY"))
            can_buy_after = (
                (post_sz["shares"] >= 1)
                if currency == "USD"
                else (post_sz["shares"] >= 100 or post_sz["kabu_mini"] >= 1)
            )
            if not can_buy_after:
                continue

            used_pos_ids.add(vid)
            used_buy_codes.add(buy_code)
            proposals.append(
                {
                    "horizon": horizon_key,
                    "sell_pos_id": vid,
                    "sell_code": str(v["code"]),
                    "sell_name": str(v["name"]),
                    "sell_shares": int(v["shares"]),
                    "sell_cur_px_str": str(v["cur_px_str"]),
                    "sell_pnl_pct": round(float(v["pnl_pct"]), 2),
                    "sell_biz_days": int(v["biz_days_held"]),
                    "sell_rank": str(v["_sell_rank"]),
                    "sell_score": round(float(v["_sell_score"]), 1),
                    "buy_code": buy_code,
                    "buy_name": str(buy_item.get("name") or buy_code),
                    "buy_is_watchlist": bool(buy_item.get("is_watchlist", False)),
                    "buy_score": round(buy_score, 1),
                    "buy_rr": round(buy_rr, 2),
                    "score_gap": round(score_gap, 1),
                    "post_pf_rank": post_adj["pf_rank"],
                    "post_pf_score": post_adj["pf_score"],
                    "post_size_short": post_sz["size_short"],
                    "post_size_label": post_sz["label"],
                }
            )
            break
        if len(proposals) >= max_proposals:
            break

    return proposals
