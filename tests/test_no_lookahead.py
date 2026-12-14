"""ゼロ・ルックアヘッド（未来データ混入防止）および評価ロジックの単体テスト."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from src.evaluation.forward_checker import evaluate_signal_against_future
from src.features.pipeline import build_stock_features
from src.features.sector_flow import compute_market_regime_series
from src.features.tick_size import round_to_tick
from src.reporting.notifier import send_gmail_if_configured
from src.runtime import load_all_configs
from src.scoring.rakuten_order import build_rakuten_order_recipe
from src.scoring.risk_manager import apply_headwind_rank_cap
from src.scoring.scorer import score_stock_bar
from src.storage.repository import StockRepository


def _make_synthetic_ohlcv(n: int = 240, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2025-01-06", periods=n).strftime("%Y-%m-%d").tolist()
    price = 2500.0
    rows = []
    for i, d in enumerate(dates):
        drift = 0.0012 if (i % 40) < 25 else -0.0018
        ret = drift + rng.normal(0.0, 0.018)
        open_p = price * (1.0 + rng.normal(0.0, 0.004))
        close_p = max(100.0, price * (1.0 + ret))
        high_p = max(open_p, close_p) * (1.0 + abs(rng.normal(0.0, 0.01)))
        low_p = min(open_p, close_p) * (1.0 - abs(rng.normal(0.0, 0.01)))
        vol = float(rng.integers(300_000, 1_800_000))
        rows.append(
            {
                "date": d,
                "open": round(open_p, 1),
                "high": round(high_p, 1),
                "low": round(low_p, 1),
                "close": round(close_p, 1),
                "volume": vol,
                "turnover": round(close_p * vol, 1),
            }
        )
        price = close_p
    return pd.DataFrame(rows)


def test_strict_no_lookahead_prefix_invariance():
    """時刻 t までの部分系列での指標・ダウ節目・スコア・TP/SLが、全期間計算の t 行目と完全一致することを検証."""
    params, _, _, _ = load_all_configs()
    df = _make_synthetic_ohlcv(n=220, seed=101)
    bench = _make_synthetic_ohlcv(n=220, seed=202)

    bench_full = build_stock_features(bench, params=params)
    full_feat = build_stock_features(df, params=params, benchmark_df=bench_full)

    check_cols = [
        "ma5", "ma25", "ma75", "bb_mid", "bb_std", "bb_z", "bb_width_pct_rank",
        "atr14", "rsi14", "vol_ratio_20", "up_down_vol_ratio_20",
        "dow_s_sh1", "dow_s_sl1", "dow_s_trend", "dow_s_breakout",
        "dow_m_sh1", "dow_m_sl1", "dow_m_trend",
        "cdl_hammer", "cdl_engulfing", "cdl_falling_knife", "rs_20d_vs_topix",
    ]

    for t in (110, 145, 180, 210):
        cutoff_date = str(df.iloc[t]["date"])
        bench_trunc = build_stock_features(
            bench[bench["date"] <= cutoff_date].reset_index(drop=True), params=params
        )
        trunc_feat = build_stock_features(
            df.iloc[: t + 1].reset_index(drop=True),
            params=params,
            benchmark_df=bench_trunc,
        )

        row_full = full_feat.iloc[t]
        row_trunc = trunc_feat.iloc[-1]

        for col in check_cols:
            vf, vt = row_full[col], row_trunc[col]
            if isinstance(vf, (bool, np.bool_, str)):
                assert vf == vt, f"Mismatch at t={t}, col={col}: {vf} != {vt}"
            elif pd.isna(vf) and pd.isna(vt):
                continue
            else:
                assert float(vt) == pytest.approx(float(vf), rel=1e-9, abs=1e-9), (
                    f"Lookahead leak at t={t}, col={col}: trunc={vt} != full={vf}"
                )

        # スコア・TP/SL・楽天注文レシピの一致確認
        for horizon in ("SHORT", "MID"):
            sc_full = score_stock_bar(row_full, full_feat.iloc[t - 1], horizon=horizon, params=params)
            sc_trunc = score_stock_bar(row_trunc, trunc_feat.iloc[-2], horizon=horizon, params=params)
            assert sc_full["base_score"] == sc_trunc["base_score"]
            assert sc_full["style_tag"] == sc_trunc["style_tag"]
            assert sc_full["tp_price"] == sc_trunc["tp_price"]
            assert sc_full["sl_price"] == sc_trunc["sl_price"]
            rec_full = build_rakuten_order_recipe(row_full, sc_full, params=params)
            rec_trunc = build_rakuten_order_recipe(row_trunc, sc_trunc, params=params)
            assert rec_full == rec_trunc


def test_market_regime_us_timezone_no_lookahead():
    """日本株当日引け時点で未来の米国市場引けを参照しない（us_date < jp_date）ことを検証."""
    params, _, _, _ = load_all_configs()
    jp_df = _make_synthetic_ohlcv(n=120, seed=11)
    sox_df = _make_synthetic_ohlcv(n=120, seed=22)

    jp_feat = build_stock_features(jp_df, params)
    sox_feat = build_stock_features(sox_df, params)

    regime_full = compute_market_regime_series({"1306.T": jp_feat, "^SOX": sox_feat}, params)

    t_cut = 80
    cutoff_date = str(jp_df.iloc[t_cut]["date"])
    # 同日日付までの米国データすら使えない（us_date < jp_date）ため、cutoff_date以後の米国データを削っても一致
    sox_trunc = build_stock_features(sox_df[sox_df["date"] < cutoff_date].reset_index(drop=True), params)
    jp_trunc = build_stock_features(jp_df.iloc[: t_cut + 1].reset_index(drop=True), params)
    regime_trunc = compute_market_regime_series({"1306.T": jp_trunc, "^SOX": sox_trunc}, params)

    assert regime_full[cutoff_date]["regime_bonus"] == regime_trunc[cutoff_date]["regime_bonus"]


def test_forward_evaluation_rules():
    """翌日始値エントリー・同日衝突保守判定・ギャップ見送り・期限決済・保有中を検証."""
    params, _, _, _ = load_all_configs()
    base_df = pd.DataFrame(
        [
            {"date": "2026-01-05", "open": 990, "high": 1010, "low": 980, "close": 1000, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-06", "open": 1005, "high": 1020, "low": 995, "close": 1015, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-07", "open": 1015, "high": 1085, "low": 1010, "close": 1080, "volume": 1000, "turnover": 1e6},
        ]
    )
    # 1. WIN_TP
    ev_win = evaluate_signal_against_future(base_df, 0, 1000.0, 1080.0, 950.0, "SHORT", params)
    assert ev_win["status"] == "WIN_TP"
    assert ev_win["actual_entry_open"] == 1005.0
    assert ev_win["holding_days"] == 2
    assert ev_win["return_pct"] > 0

    # 2. 同日衝突 -> 保守的に LOSS_SL
    conflict_df = base_df.copy()
    conflict_df.loc[1, "high"] = 1100.0
    conflict_df.loc[1, "low"] = 940.0
    ev_conf = evaluate_signal_against_future(conflict_df, 0, 1000.0, 1080.0, 950.0, "SHORT", params)
    assert ev_conf["status"] == "LOSS_SL"

    # 3. 翌日大幅GU -> SKIPPED_GAP
    gap_df = base_df.copy()
    gap_df.loc[1, "open"] = 1050.0  # TP幅(80円)の40%=32円超 (1032円以上) で見送り
    ev_gap = evaluate_signal_against_future(gap_df, 0, 1000.0, 1080.0, 950.0, "SHORT", params)
    assert ev_gap["status"] == "SKIPPED_GAP"

    # 4. 最終日 -> PENDING
    ev_pend = evaluate_signal_against_future(base_df, 2, 1080.0, 1150.0, 1020.0, "SHORT", params)
    assert ev_pend["status"] == "PENDING"


def test_tse_tick_size_rounding():
    assert round_to_tick(2456.4, "JPY", "nearest") == 2456.0
    assert round_to_tick(3512.0, "JPY", "up") == 3515.0
    assert round_to_tick(3512.0, "JPY", "down") == 3510.0
    assert round_to_tick(12344.0, "JPY", "down") == 12340.0
    assert round_to_tick(36360.0, "JPY", "up") == 36400.0
    assert round_to_tick(121.644, "USD", "nearest") == 121.64


def test_headwind_rank_cap_rules():
    """逆風時に実践ランク(adjusted_rank)へキャップが正しくかかることを検証."""
    params, _, _, _ = load_all_configs()

    # 1. 地合い・セクター共に0以上ならS維持
    rk, note = apply_headwind_rank_cap("S", "BREAKOUT", 0.0, 0.0, "JP_EQUITY", "7011.T", params)
    assert rk == "S"
    assert note is None

    # 2. ブレイクアウト型で地合い-2.0以下なら最大Bに制限
    rk_bo, note_bo = apply_headwind_rank_cap("S", "BREAKOUT", -2.5, 2.0, "JP_EQUITY", "7011.T", params)
    assert rk_bo == "B"
    assert note_bo is not None

    # 3. ブレイクアウト型で地合い-4.0以下ならCに制限
    rk_bo_sev, _ = apply_headwind_rank_cap("A", "BREAKOUT", -4.0, 3.0, "JP_EQUITY", "7011.T", params)
    assert rk_bo_sev == "C"

    # 4. 押し目型でも地合い-4.0以下かつ強テーマ(+3未満)なら最大Bに制限、強テーマ(+3以上)ならA維持
    rk_dip_weak, _ = apply_headwind_rank_cap("S", "DIP_BUY", -4.0, 1.0, "JP_EQUITY", "7011.T", params)
    assert rk_dip_weak == "B"
    rk_dip_strong, _ = apply_headwind_rank_cap("S", "DIP_BUY", -4.0, 3.5, "JP_EQUITY", "7011.T", params)
    assert rk_dip_strong == "A"


def test_causal_breakeven_no_same_bar_optimism():
    """MID建値引き上げが同足で楽観判定されず、翌営業日(k+1)以降に有効化されることを検証."""
    params, _, _, _ = load_all_configs()
    # Entry open=1000, SL=920, TP=1150, MID breakeven trigger=+4.5% (1045) -> lock=+0.2% (1002)
    # Day k=0 (2026-01-06): entry=1000, high=1050 (+5% >= +4.5%到達) かつ low=980 (>920) -> 継続し終了後にSLを1002へ引き上げ
    # Case A: 同日(2026-01-06)内にlow=915なら、引き上げ前SL(920)でLOSS_SLになること（同足楽観禁止）
    df_same_bar_loss = pd.DataFrame(
        [
            {"date": "2026-01-05", "open": 990, "high": 1005, "low": 980, "close": 1000, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-06", "open": 1000, "high": 1055, "low": 915, "close": 930, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-07", "open": 935, "high": 950, "low": 930, "close": 945, "volume": 1000, "turnover": 1e6},
        ]
    )
    ev_loss = evaluate_signal_against_future(df_same_bar_loss, 0, 1000.0, 1150.0, 920.0, "MID", params)
    assert ev_loss["status"] == "LOSS_SL"
    assert ev_loss["holding_days"] == 1

    # Case B: Day1でhigh=1050到達・生存後、Day2でlow=1000に押した場合、引き上げ済み建値(1002 >= entry 1000)でTIME_EXIT
    df_next_bar_be = pd.DataFrame(
        [
            {"date": "2026-01-05", "open": 990, "high": 1005, "low": 980, "close": 1000, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-06", "open": 1000, "high": 1050, "low": 990, "close": 1030, "volume": 1000, "turnover": 1e6},
            {"date": "2026-01-07", "open": 1030, "high": 1035, "low": 1000, "close": 1005, "volume": 1000, "turnover": 1e6},
        ]
    )
    ev_be = evaluate_signal_against_future(df_next_bar_be, 0, 1000.0, 1150.0, 920.0, "MID", params)
    assert ev_be["status"] == "TIME_EXIT"
    assert ev_be["holding_days"] == 2
    assert ev_be["exit_price"] >= 1000.0
    assert ev_be["return_pct"] > 0



def test_latest_daily_signals_cross_timezone_watchlist(tmp_path) -> None:
    """東京市場の最新日に米国監視銘柄の直近確定日(時差ズレ)が欠落せず取得できること."""
    repo = StockRepository(tmp_path / "test.sqlite3")
    cfg_hash = repo.register_config_snapshot("version: test\n")
    repo.sync_universe(
        [
            {
                "code": "7203.T",
                "name": "トヨタ",
                "asset_type": "JP_EQUITY",
                "market": "東P",
                "sector_name": "輸送用機器",
                "is_watchlist": 1,
                "currency": "JPY",
            },
            {
                "code": "NVDA",
                "name": "NVIDIA",
                "asset_type": "US_EQUITY",
                "market": "米国",
                "sector_name": "半導体",
                "is_watchlist": 1,
                "currency": "USD",
            },
            {
                "code": "OLD.T",
                "name": "旧データ",
                "asset_type": "JP_EQUITY",
                "market": "東P",
                "sector_name": "情報",
                "is_watchlist": 0,
                "currency": "JPY",
            },
        ],
        {},
    )

    def _mk_sig(code: str, dt: str, score: float) -> tuple[dict, None]:
        return (
            {
                "signal_date": dt,
                "code": code,
                "horizon": "SHORT",
                "config_hash": cfg_hash,
                "base_score": score,
                "base_rank": "A",
                "option_bonus": 0.0,
                "sector_bonus": 0.0,
                "regime_bonus": 0.0,
                "adjusted_score": score,
                "adjusted_rank": "A",
                "style_tag": "DIP_BUY",
                "signal_close": 1000.0,
                "tp_price": 1100.0,
                "tp_reason": "test",
                "sl_price": 950.0,
                "sl_reason": "test",
                "risk_reward_ratio": 2.0,
                "rakuten_order_type": "IFO",
                "rakuten_order": {"summary": "test"},
                "indicator_details": {"pillars": {}},
                "is_backtest": 0,
            },
            None,
        )

    repo.upsert_signals_with_evaluations(
        [
            _mk_sig("7203.T", "2026-12-14", 82.0),
            _mk_sig("NVDA", "2026-12-11", 78.0),
            _mk_sig("OLD.T", "2026-11-30", 90.0),
        ]
    )

    rows = repo.get_latest_daily_signals(horizon="SHORT", config_hash=cfg_hash)
    codes = {r["code"] for r in rows}
    assert "7203.T" in codes
    assert "NVDA" in codes
    assert "OLD.T" not in codes


def test_gmail_notifier_smtp_mock(monkeypatch) -> None:
    """Gmail SMTP通知の環境変数判定と送信処理(SMTP_SSLモック)が正しく動作すること."""
    monkeypatch.delenv("GMAIL_ADDRESS", raising=False)
    monkeypatch.delenv("GMAIL_APP_PASSWORD", raising=False)
    monkeypatch.delenv("GMAIL_TO_ADDRESS", raising=False)
    assert send_gmail_if_configured("test body") is False

    monkeypatch.setenv("GMAIL_ADDRESS", "sender@gmail.com")
    monkeypatch.setenv("GMAIL_APP_PASSWORD", "abcd efgh ijkl mnop")
    monkeypatch.setenv("GMAIL_TO_ADDRESS", "dest@example.com")

    mock_srv = MagicMock()
    with patch("smtplib.SMTP_SSL") as mock_smtp_cls:
        mock_smtp_cls.return_value.__enter__.return_value = mock_srv
        ok = send_gmail_if_configured("**本文テスト**\nhttps://example.com", subject="テスト件名")

    assert ok is True
    mock_smtp_cls.assert_called_once()
    call_args = mock_smtp_cls.call_args
    assert call_args.args == ("smtp.gmail.com", 465)
    assert call_args.kwargs.get("timeout") == 15
    assert call_args.kwargs.get("context") is not None
    mock_srv.login.assert_called_once_with("sender@gmail.com", "abcdefghijklmnop")
    mock_srv.send_message.assert_called_once()
    sent_msg = mock_srv.send_message.call_args[0][0]
    assert "sender@gmail.com" in sent_msg["From"]
    assert "dest@example.com" in sent_msg["To"]
    assert "テスト件名" in sent_msg["Subject"]
    assert "**" not in sent_msg.get_content()
