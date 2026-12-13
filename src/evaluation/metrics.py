"""検証集計メトリクス（勝率・PF・平均R倍数・MFE/MAE）算出モジュール."""

from __future__ import annotations

from typing import Any

import numpy as np


RESOLVED_STATUSES = ("WIN_TP", "LOSS_SL", "TIME_EXIT", "AMBIGUOUS")


def summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """シグナル検証結果のリストからパフォーマンス統計を集計する."""
    total = len(rows)
    skipped = sum(1 for r in rows if r.get("status") == "SKIPPED_GAP")
    pending = sum(1 for r in rows if r.get("status") == "PENDING" or r.get("status") is None)
    resolved = [r for r in rows if r.get("status") in RESOLVED_STATUSES and r.get("return_pct") is not None]

    n_res = len(resolved)
    if n_res == 0:
        return {
            "total": total,
            "resolved": 0,
            "pending": pending,
            "skipped_gap": skipped,
            "win_rate": 0.0,
            "tp_rate": 0.0,
            "avg_return_pct": 0.0,
            "profit_factor": 0.0,
            "avg_r": 0.0,
            "avg_holding_days": 0.0,
            "avg_mfe_pct": 0.0,
            "avg_mae_pct": 0.0,
        }

    rets = [float(r["return_pct"]) for r in resolved]
    r_mults = [float(r["r_multiple"]) for r in resolved if r.get("r_multiple") is not None]
    holds = [int(r["holding_days"]) for r in resolved if r.get("holding_days") is not None]
    mfes = [float(r["mfe_pct"]) for r in resolved if r.get("mfe_pct") is not None]
    maes = [float(r["mae_pct"]) for r in resolved if r.get("mae_pct") is not None]

    wins = sum(1 for x in rets if x > 0)
    tp_hits = sum(1 for r in resolved if r.get("status") == "WIN_TP")
    gross_profit = sum(x for x in rets if x > 0)
    gross_loss = abs(sum(x for x in rets if x < 0))
    pf = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    return {
        "total": total,
        "resolved": n_res,
        "pending": pending,
        "skipped_gap": skipped,
        "win_rate": round(wins / n_res * 100.0, 1),
        "tp_rate": round(tp_hits / n_res * 100.0, 1),
        "avg_return_pct": round(float(np.mean(rets)), 2),
        "profit_factor": pf,
        "avg_r": round(float(np.mean(r_mults)), 2) if r_mults else 0.0,
        "avg_holding_days": round(float(np.mean(holds)), 1) if holds else 0.0,
        "avg_mfe_pct": round(float(np.mean(mfes)), 2) if mfes else 0.0,
        "avg_mae_pct": round(float(np.mean(maes)), 2) if maes else 0.0,
    }


def build_verification_tables(
    all_rows: list[dict[str, Any]],
    horizon: str | None = None,
) -> dict[str, Any]:
    """ランク別・スタイル別・オプション補正別の集計テーブルを構築する."""
    filtered = [r for r in all_rows if (horizon is None or r.get("horizon") == horizon)]
    jp_only = [r for r in filtered if r.get("asset_type") == "JP_EQUITY"]
    source = jp_only if jp_only else filtered

    by_rank = {}
    for rk in ("S", "A", "B", "C"):
        by_rank[rk] = summarize_group([r for r in source if r.get("base_rank") == rk])

    by_adj_rank = {}
    for rk in ("S", "A", "B", "C"):
        by_adj_rank[rk] = summarize_group([r for r in source if r.get("adjusted_rank") == rk])

    by_style = {}
    for st in ("DIP_BUY", "REVERSAL", "BREAKOUT"):
        by_style[st] = summarize_group([r for r in source if r.get("style_tag") == st])

    # S/Aランク内でのスタイル比較
    by_sa_style = {}
    sa_rows = [r for r in source if r.get("base_rank") in ("S", "A")]
    for st in ("DIP_BUY", "REVERSAL", "BREAKOUT"):
        by_sa_style[st] = summarize_group([r for r in sa_rows if r.get("style_tag") == st])

    # 旬テーマ/地合い追い風効果の検証 (S/A/B 対象)
    sab_rows = [r for r in source if r.get("base_rank") in ("S", "A", "B")]
    by_option = {
        "TAILWIND": summarize_group([r for r in sab_rows if float(r.get("option_bonus", 0.0)) >= 4.0]),
        "NEUTRAL": summarize_group([r for r in sab_rows if -1.0 <= float(r.get("option_bonus", 0.0)) < 4.0]),
        "HEADWIND": summarize_group([r for r in sab_rows if float(r.get("option_bonus", 0.0)) < -1.0]),
    }

    return {
        "overall": summarize_group(source),
        "by_rank": by_rank,
        "by_adj_rank": by_adj_rank,
        "by_style": by_style,
        "by_sa_style": by_sa_style,
        "by_option": by_option,
    }
