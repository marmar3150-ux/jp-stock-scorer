"""Discord / Slack / Gmail / 標準テキスト通知ヘルパー（スマホプッシュ通知用）."""

from __future__ import annotations

import json
import os
import smtplib
import ssl
import urllib.request
from email.message import EmailMessage
from typing import Any


def build_push_summary_text(
    as_of_date: str,
    regime_info: dict[str, Any],
    emerging_themes: list[dict[str, Any]],
    top_themes: list[dict[str, Any]],
    top_signals_short: list[dict[str, Any]],
    top_signals_mid: list[dict[str, Any]],
    dashboard_url: str = "",
    event_flash: list[dict[str, Any]] | None = None,
    portfolio_report: dict[str, Any] | None = None,
) -> str:
    """スマホ通知で一目で把握できる簡潔なサマリー文面を生成する."""
    reg_label = regime_info.get("regime_label", "中立")
    reg_bonus = regime_info.get("regime_bonus", 0.0)
    urgent_cnt = int((portfolio_report or {}).get("urgent_sell_count") or 0)
    sw_s = list((portfolio_report or {}).get("switch_proposals_short") or [])[:2]
    sw_m = list((portfolio_report or {}).get("switch_proposals_mid") or [])[:2]
    sw_all = sw_s + sw_m
    sw_cnt = int((portfolio_report or {}).get("switch_count") or len(sw_all))

    if urgent_cnt > 0 and sw_cnt > 0:
        header = f"🚨【要対応・売り{urgent_cnt}件/入替{sw_cnt}件】日本株スイング定時分析 ({as_of_date})"
    elif urgent_cnt > 0:
        header = f"🚨【要対応・売りアラート{urgent_cnt}件】日本株スイング定時分析 ({as_of_date})"
    elif sw_cnt > 0:
        header = f"🔄【銘柄入替提案{sw_cnt}件】日本株スイング定時分析 ({as_of_date})"
    else:
        header = f"📊 **日本株スイング定時分析 ({as_of_date})**"

    lines = [
        header,
        f"地合い: **{reg_label}** ({reg_bonus:+.1f}pt)",
        "",
    ]

    if portfolio_report is not None:
        cash_pct = float(portfolio_report.get("cash_pct") or 0.0)
        inv_pct = float(portfolio_report.get("invested_pct") or 0.0)
        heat_pct = float(portfolio_report.get("heat_pct") or 0.0)
        max_heat_pct = float(portfolio_report.get("max_heat_pct") or 6.0)
        brake_short = str(portfolio_report.get("brake_short") or "良好")
        pos_cnt = int(portfolio_report.get("position_count") or 0)
        sell_alerts = list(portfolio_report.get("sell_alerts") or [])

        lines.append("💼 **保有ポートフォリオ 売り・SL調整アラート**")
        lines.append(
            f"余力: {cash_pct:.0f}% / 投資比率: {inv_pct:.0f}% / "
            f"総リスク: {heat_pct:.1f}%/{max_heat_pct:.1f}% ({brake_short})"
        )
        if sell_alerts:
            for item in sell_alerts[:8]:
                al = item["sell_alert"]
                hz_jp = "中期" if item.get("horizon") == "mid" else "短期"
                lines.append(
                    f"・[{al['short_tag']}] {item['code']} {item['name']} "
                    f"({item['shares']}株/{hz_jp}) | 現在{item['cur_px_str']} "
                    f"({item['pnl_pct']:+.1f}%) | {al['note']}"
                )
        elif pos_cnt > 0:
            lines.append(f"・保有{pos_cnt}銘柄すべて継続（売り・SL調整アラートなし）")
        else:
            lines.append("・保有ポジションなし（新規買い待機中）")

        if sw_all:
            lines.append("")
            lines.append("🔄 **銘柄入れ替え提案（案1・枠逼迫時）**")
            for sw in sw_all:
                hz_jp = "中期" if sw.get("horizon") == "mid" else "短期"
                star = "★" if sw.get("buy_is_watchlist") else ""
                lines.append(
                    f"・[🔄入替・{hz_jp}] 売:{sw['sell_code']} {sw['sell_name']}"
                    f"(保有{sw['sell_biz_days']}営業日/実践{sw['sell_rank']} {sw['sell_score']:.0f}点/{sw['sell_pnl_pct']:+.1f}%) "
                    f"→ 買:{star}{sw['buy_code']} {sw['buy_name']}"
                    f"(実践S {sw['buy_score']:.0f}点/差+{sw['score_gap']:.0f}/RR {sw['buy_rr']:.2f}/{sw['post_size_short']})"
                )

        buys_s = list(portfolio_report.get("buy_candidates_short") or [])[:3]
        buys_m = list(portfolio_report.get("buy_candidates_mid") or [])[:2]
        if portfolio_report.get("blocked_by_heat"):
            lines.append("")
            lines.append("🟢 **ポートフォリオ基準 推奨買い（残高ブレーキ・株数反映）**")
            lines.append("・総リスク上限到達のため新規買い見送り推奨")
        elif buys_s or buys_m:
            lines.append("")
            lines.append("🟢 **ポートフォリオ基準 推奨買い（残高ブレーキ・株数反映）**")
            for b in buys_s + buys_m:
                star = "★" if b.get("is_watchlist") else ""
                hz_jp = "中期" if b.get("horizon") == "mid" else "短期"
                pen_tag = f"(PF-{b['penalty']})" if b.get("penalty", 0) > 0 else ""
                lines.append(
                    f"・[🟢買い推奨・{hz_jp}PF{b['pf_rank']}] {star}{b['code']} {b['name']} | "
                    f"{b['size_short']} | PF{b['pf_score']:.0f}点{pen_tag} | RR {b['risk_reward_ratio']:.2f}"
                )
        lines.append("")

    if emerging_themes:
        em_names = ", ".join(
            f"{t['group_name']}({t['flow_score']:.0f}pt / 5日{t['flow_delta_5d']:+.0f})"
            for t in emerging_themes[:3]
        )
        lines.append(f"🔥 **初動急浮上テーマ**: {em_names}")

    if top_themes:
        top_names = ", ".join(f"{t['group_name']}({t['flow_score']:.0f})" for t in top_themes[:3])
        lines.append(f"💰 **資金流入TOP3**: {top_names}")

    if event_flash:
        ev_items = [e for e in event_flash if e.get("tier", 3) <= 2][:2] or event_flash[:1]
        if ev_items:
            lines.append("")
            lines.append("🚀 **イベント初動・PTS速報 (T+2目安)**")
            for ev in ev_items:
                pp_str = ", ".join(
                    f"{p['code']}({p['name']} PTS上限{p['pts_max_price']:,.0f}円)"
                    for p in ev.get("pure_plays", [])[:2]
                    if p.get("pts_max_price") is not None
                )
                lines.append(f"・[{ev['tier_label']}] {ev['catalyst_name']} → {pp_str}")

    lines.append("")
    lines.append("⚡ **短期 実践推奨シグナル (逆風キャップ後 S/A)**")
    if top_signals_short:
        for s in top_signals_short[:5]:
            star = "★" if s.get("is_watchlist") else ""
            adj_rk = s.get("adjusted_rank", s["base_rank"])
            rk_str = f"{adj_rk}" if adj_rk == s["base_rank"] else f"{s['base_rank']}→{adj_rk}"
            lines.append(
                f"・{star}[実践{rk_str}] {s['code']} {s['stock_name']} | "
                f"基本{s['base_score']:.0f}(補正{s['option_bonus']:+.0f}) | "
                f"{s['style_label']} | RR {s['risk_reward_ratio']:.2f} | {s['rakuten_order_type']}"
            )
            if s.get("rank_summary"):
                lines.append(f"  └ {s['rank_summary']}")
    else:
        lines.append("・該当なし（地合い・逆風制限により見送り推奨）")

    lines.append("")
    lines.append("📈 **中期 実践推奨シグナル (逆風キャップ後 S/A)**")
    if top_signals_mid:
        for s in top_signals_mid[:5]:
            star = "★" if s.get("is_watchlist") else ""
            adj_rk = s.get("adjusted_rank", s["base_rank"])
            rk_str = f"{adj_rk}" if adj_rk == s["base_rank"] else f"{s['base_rank']}→{adj_rk}"
            lines.append(
                f"・{star}[実践{rk_str}] {s['code']} {s['stock_name']} | "
                f"基本{s['base_score']:.0f}(補正{s['option_bonus']:+.0f}) | "
                f"{s['style_label']} | RR {s['risk_reward_ratio']:.2f}"
            )
            if s.get("rank_summary"):
                lines.append(f"  └ {s['rank_summary']}")
    else:
        lines.append("・該当なし（地合い・逆風制限により見送り推奨）")

    if dashboard_url:
        lines.extend(["", f"📱 ダッシュボード: {dashboard_url}"])
    return "\n".join(lines)


def send_gmail_if_configured(text: str, subject: str | None = None) -> bool:
    """環境変数 GMAIL_ADDRESS と GMAIL_APP_PASSWORD が設定されていればGmail送信する."""
    gmail_addr = os.environ.get("GMAIL_ADDRESS", "").strip()
    gmail_pass = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "").strip()
    gmail_to = os.environ.get("GMAIL_TO_ADDRESS", "").strip() or gmail_addr
    if not gmail_addr or not gmail_pass:
        return False

    clean_text = text.replace("**", "")
    if subject:
        subj = subject.replace("**", "").strip()
    else:
        first_line = next((ln.strip() for ln in clean_text.splitlines() if ln.strip()), "")
        subj = (first_line[:120] if first_line else "日本株スイング定時分析レポート")

    msg = EmailMessage()
    msg["Subject"] = subj
    msg["From"] = gmail_addr
    msg["To"] = gmail_to
    msg.set_content(clean_text)

    ctx = ssl.create_default_context()
    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=15, context=ctx) as smtp:
        smtp.login(gmail_addr, gmail_pass)
        smtp.send_message(msg)
    return True


def send_webhook_if_configured(text: str) -> bool:
    """環境変数 DISCORD_WEBHOOK_URL / SLACK_WEBHOOK_URL / GMAIL_* があれば送信する."""
    discord_url = os.environ.get("DISCORD_WEBHOOK_URL", "").strip()
    slack_url = os.environ.get("SLACK_WEBHOOK_URL", "").strip()
    sent = False

    try:
        if send_gmail_if_configured(text):
            sent = True
    except Exception as exc:
        print(f"  [WARN] 通知送信失敗(Gmail): {exc}")

    if discord_url:
        try:
            payload = json.dumps({"content": text[:1950]}).encode("utf-8")
            req = urllib.request.Request(
                discord_url,
                data=payload,
                headers={"Content-Type": "application/json", "User-Agent": "jp-stock-scorer/1.0"},
            )
            with urllib.request.urlopen(req, timeout=10):
                sent = True
        except Exception as exc:
            print(f"  [WARN] 通知送信失敗(Discord): {exc}")

    if slack_url:
        try:
            payload = json.dumps({"text": text[:3900]}).encode("utf-8")
            req = urllib.request.Request(
                slack_url,
                data=payload,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=10):
                sent = True
        except Exception as exc:
            print(f"  [WARN] 通知送信失敗(Slack): {exc}")

    return sent
