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
) -> str:
    """スマホ通知で一目で把握できる簡潔なサマリー文面を生成する."""
    reg_label = regime_info.get("regime_label", "中立")
    reg_bonus = regime_info.get("regime_bonus", 0.0)
    lines = [
        f"📊 **日本株スイング定時分析 ({as_of_date})**",
        f"地合い: **{reg_label}** ({reg_bonus:+.1f}pt)",
        "",
    ]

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
