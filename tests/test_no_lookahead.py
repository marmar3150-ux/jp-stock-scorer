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
        "dow_s_double_top_warn", "dow_s_head_shoulders_warn", "dow_s_double_bottom_bo",
        "dow_m_sh1", "dow_m_sl1", "dow_m_trend", "dow_m_breakout",
        "dow_m_double_top_warn", "dow_m_head_shoulders_warn", "dow_m_double_bottom_bo",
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


def test_v12_curated_hybrid_and_dow_pattern_scoring() -> None:
    """v1.2.0厳選ローソク足ハイブリッド(転換下ヒゲ除外)・包み足・上限・ダウ構造加減点を検証."""
    params, _, _, _ = load_all_configs()

    def _base_row(**overrides) -> pd.Series:
        base = {
            "date": "2026-12-10",
            "open": 1000.0,
            "high": 1025.0,
            "low": 995.0,
            "close": 1020.0,
            "atr14": 25.0,
            "ma5": 1005.0,
            "ma25": 1000.0,
            "ma75": 980.0,
            "ma200": 950.0,
            "ma5_slope": 0.002,
            "ma25_slope": 0.002,
            "ma75_slope": 0.001,
            "dev_ma25_pct": 2.0,
            "bb_mid": 1000.0,
            "bb_upper2": 1080.0,
            "bb_z": 0.5,
            "bb_width_pct_rank": 40.0,
            "rsi14": 54.0,
            "vol_ratio_20": 1.25,
            "up_down_vol_ratio_20": 1.25,
            "turnover_ratio_5_25": 1.1,
            "rs_20d_vs_topix": 1.5,
            "avg_turnover_5d": 1_000_000_000.0,
            "high_20d_prev": 1050.0,
            "dow_s_trend": "UPTREND",
            "dow_m_trend": "UPTREND",
            "dow_s_breakout": False,
            "dow_s_sh1": 1060.0,
            "dow_s_sl1": 970.0,
            "dow_s_sl2": 940.0,
            "dow_m_sh1": 1090.0,
            "dow_m_sl1": 950.0,
            "dow_m_sl2": 910.0,
            "dow_s_dist_sl1_atr": 2.0,
            "dow_s_dist_sh1_atr": 1.6,
            "dow_m_dist_sl1_atr": 2.8,
            "dow_m_dist_sh1_atr": 2.8,
            "dow_s_double_top_warn": False,
            "dow_s_double_bottom_bo": False,
            "dow_m_double_top_warn": False,
            "dow_m_double_bottom_bo": False,
            "cdl_hammer": False,
            "cdl_weekly_hammer": False,
            "cdl_engulfing": False,
            "cdl_weekly_engulfing": False,
            "cdl_falling_knife": False,
            "cdl_shooting_star": False,
            "cdl_label": "通常足",
        }
        base.update(overrides)
        return pd.Series(base)

    prev = _base_row(close=1002.0, ma5=1004.0, ma25=1000.0, bb_z=0.1)

    # 1. DIP_BUY: hammer applies +5.0pt (SHORT)
    r_plain = _base_row()
    sc_plain = score_stock_bar(r_plain, prev, "SHORT", params)
    assert sc_plain["style_tag"] == "DIP_BUY"
    assert sc_plain["indicator_details"]["pattern_bonus"] == 0.0

    sc_ham = score_stock_bar(_base_row(cdl_hammer=True), prev, "SHORT", params)
    assert sc_ham["style_tag"] == "DIP_BUY"
    assert sc_ham["indicator_details"]["pattern_bonus"] == 5.0
    assert any("長下ヒゲ反発" in b for b in sc_ham["indicator_details"]["bonuses"])

    # 2. REVERSAL: hammer bonus MUST be excluded, while engulfing applies
    r_rev = _base_row(
        close=960.0, open=950.0, ma5=965.0, ma25=1000.0, ma75=1050.0,
        ma25_slope=-0.005, ma75_slope=-0.003, dev_ma25_pct=-4.0,
        dow_s_trend="DOWNTREND", dow_m_trend="DOWNTREND",
        cdl_hammer=True,
    )
    sc_rev = score_stock_bar(r_rev, prev, "SHORT", params)
    assert sc_rev["style_tag"] == "REVERSAL"
    assert sc_rev["indicator_details"]["pattern_bonus"] == 0.0

    r_rev_eng = r_rev.copy()
    r_rev_eng["cdl_engulfing"] = True
    sc_rev_eng = score_stock_bar(r_rev_eng, prev, "SHORT", params)
    assert sc_rev_eng["style_tag"] == "REVERSAL"
    assert sc_rev_eng["indicator_details"]["pattern_bonus"] == 5.0
    assert any("陽の包み足" in b for b in sc_rev_eng["indicator_details"]["bonuses"])

    # 3. Candlestick bonus cap at 6.0 (hammer + engulfing + weekly_hammer = 12 -> capped at 6.0)
    sc_cap = score_stock_bar(
        _base_row(cdl_hammer=True, cdl_engulfing=True, cdl_weekly_hammer=True),
        prev, "SHORT", params,
    )
    assert sc_cap["indicator_details"]["pattern_bonus"] == 6.0

    # 4. Dow double-top warning penalty (-6.0 SHORT)
    sc_dt = score_stock_bar(_base_row(dow_s_double_top_warn=True), prev, "SHORT", params)
    assert any("ダブルトップ警戒" in p for p in sc_dt["indicator_details"]["penalties"])
    assert sc_dt["base_score"] == pytest.approx(max(0.0, sc_plain["base_score"] - 6.0), abs=0.2)

    # 5. Dow double-bottom / inverse H&S neckline breakout bonus (+5.0 MID)
    sc_mid_plain = score_stock_bar(r_plain, prev, "MID", params)
    sc_mid_db = score_stock_bar(_base_row(dow_m_double_bottom_bo=True), prev, "MID", params)
    assert sc_mid_db["indicator_details"]["pattern_bonus"] == 5.0
    assert any("二番底/逆三尊ネックライン突破" in b for b in sc_mid_db["indicator_details"]["bonuses"])
    assert sc_mid_db["base_score"] == pytest.approx(min(100.0, sc_mid_plain["base_score"] + 5.0), abs=0.2)


def test_dashboard_tpsl_only_chart() -> None:
    """ダッシュボードのチャートがTP/SL全体のみに一本化され、切替ボタンが削除されていること."""
    from src.reporting.dashboard_builder import render_dashboard_html

    dummy_payload = {
        "meta": {"as_of_date": "2026-12-18", "regime": {}, "counts": {}},
        "macro": [],
        "themes": [],
        "sector_etfs": [],
        "event_flash": [],
        "signals": [],
        "verification": {"short": {}, "mid": {}, "recent_resolved": [], "pending_sample": []},
    }
    html = render_dashboard_html(dummy_payload)
    assert "拡大(15本)" not in html
    assert "cr-btn" not in html
    assert "TP/SL・BB±2σ全体" in html
    assert "テクニカル4本柱内訳" in html
    assert "md-summary" in html
    assert "rank_summary" in html
    assert "かんたん用語ミニ辞典" in html
    assert "プロフィットファクター" in html
    assert "tab-portfolio" in html
    assert "pf-sell-actions" in html
    assert "pf-buy-actions" in html
    assert "md-pf-box" in html
    assert "jp_stock_scorer_pf_v1" in html
    assert "calcRecommendedSize" in html
    assert "evalPortfolioAdjustment" in html
    assert "pf-global-alert" in html
    assert 'data-filter="PF_BUY"' in html
    assert 'data-filter="PF_SELL"' in html
    assert "getSignalActionTag" in html
    assert "pf-notify-btn" in html
    assert "PORTFOLIO_JSON" in html
    assert "md-sd-box" in html
    assert "buildSupplyDemandBadges" in html
    assert "Phase 2a" in html
    assert "pf-switch-card" in html
    assert "findSwitchProposals" in html
    assert "executeVirtualSwitch" in html
    assert "classifyBreakoutSubBadge" in html
    assert "実体ブレイク" in html
    assert "高値圏・加速" in html
    assert "高値陰線" in html

    import re
    import shutil
    import subprocess

    if shutil.which("node"):
        m = re.search(r"function classifyBreakoutSubBadge\(item, sc\)\s*\{[\s\S]*?\n    \}", html)
        assert m is not None
        js_code = (
            m.group(0)
            + """
const basePrev = Array.from({length: 20}, () => ({o: 95, h: 100, l: 90, c: 96}));
const rTrue = classifyBreakoutSubBadge({bars: [...basePrev, {o: 99, h: 105, l: 98, c: 103, sh1: 101}]}, {style_tag: "BREAKOUT"});
const rBear = classifyBreakoutSubBadge({bars: [...basePrev, {o: 106, h: 107, l: 101, c: 102, sh1: 100}]}, {style_tag: "BREAKOUT"});
const rAccel = classifyBreakoutSubBadge({bars: [...basePrev, {o: 96, h: 99, l: 95, c: 98, sh1: 100}]}, {style_tag: "BREAKOUT"});
const rDip = classifyBreakoutSubBadge({bars: [...basePrev, {o: 96, h: 99, l: 95, c: 98, sh1: 100}]}, {style_tag: "DIP_BUY"});
const rSh1 = classifyBreakoutSubBadge({bars: [...basePrev, {o: 95, h: 99, l: 94, c: 98, sh1: 97}]}, {style_tag: "BREAKOUT"});
if (!rTrue || rTrue.kind !== "TRUE_BO") throw new Error("Expected TRUE_BO");
if (!rSh1 || rSh1.kind !== "TRUE_BO") throw new Error("Expected TRUE_BO for SH1");
if (!rBear || rBear.kind !== "BEAR_BO") throw new Error("Expected BEAR_BO");
if (!rAccel || rAccel.kind !== "ACCEL_BO") throw new Error("Expected ACCEL_BO");
if (rDip !== null) throw new Error("Expected null for DIP_BUY");
"""
        )
        res = subprocess.run(["node", "-e", js_code], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr



def test_v121_head_shoulders_and_rank_summary() -> None:
    """三尊警戒の二重減点防止、自動総評(Sの決め手/Aの理由)、および通知文出力を検証."""
    from src.reporting.notifier import build_push_summary_text

    params, _, _, _ = load_all_configs()

    def _row(**overrides) -> pd.Series:
        base = {
            "date": "2026-12-18",
            "open": 1000.0,
            "high": 1030.0,
            "low": 998.0,
            "close": 1028.0,
            "atr14": 25.0,
            "ma5": 1012.0,
            "ma25": 990.0,
            "ma75": 950.0,
            "ma200": 900.0,
            "ma5_slope": 0.005,
            "ma25_slope": 0.004,
            "ma75_slope": 0.002,
            "dev_ma25_pct": 3.8,
            "bb_mid": 995.0,
            "bb_upper2": 1060.0,
            "bb_z": 1.4,
            "bb_width_pct_rank": 35.0,
            "rsi14": 58.0,
            "vol_ratio_20": 1.55,
            "up_down_vol_ratio_20": 1.5,
            "turnover_ratio_5_25": 1.35,
            "rs_20d_vs_topix": 5.0,
            "avg_turnover_5d": 1_500_000_000.0,
            "high_20d_prev": 1020.0,
            "dow_s_trend": "UPTREND",
            "dow_m_trend": "UPTREND",
            "dow_s_breakout": True,
            "dow_s_sh1": 1018.0,
            "dow_s_sl1": 970.0,
            "dow_s_sl2": 930.0,
            "dow_m_sh1": 1150.0,
            "dow_m_sl1": 940.0,
            "dow_m_sl2": 900.0,
            "dow_s_dist_sl1_atr": 2.3,
            "dow_s_dist_sh1_atr": -0.4,
            "dow_m_dist_sl1_atr": 3.5,
            "dow_m_dist_sh1_atr": 4.9,
            "dow_s_double_top_warn": False,
            "dow_s_head_shoulders_warn": False,
            "dow_s_double_bottom_bo": False,
            "dow_m_double_top_warn": False,
            "dow_m_head_shoulders_warn": False,
            "dow_m_double_bottom_bo": False,
            "cdl_hammer": False,
            "cdl_weekly_hammer": False,
            "cdl_engulfing": True,
            "cdl_weekly_engulfing": False,
            "cdl_falling_knife": False,
            "cdl_shooting_star": False,
            "cdl_label": "陽の包み足",
        }
        base.update(overrides)
        return pd.Series(base)

    prev = _row(close=1005.0, ma5=1006.0, ma25=988.0, bb_z=0.5)
    reg_bull = {"regime_bonus": 3.0, "regime_label": "強気", "reasons": []}

    # 1. Strong S-rank produces 【Sの決め手】 + all 4 pillar_reasons
    sc_s = score_stock_bar(_row(), prev, "SHORT", params, sector_flow_score=75.0, regime_info=reg_bull)
    assert sc_s["adjusted_rank"] == "S"
    det_s = sc_s["indicator_details"]
    assert "【Sの決め手】" in det_s["rank_summary"]
    assert set(det_s["pillar_reasons"].keys()) == {"dow", "ma", "bb", "volume"}

    # 2. Both double_top_warn and head_shoulders_warn True -> single -6.0 penalty labeled 三尊警戒(-6)
    sc_plain_nopen = score_stock_bar(_row(cdl_engulfing=False), prev, "SHORT", params, sector_flow_score=75.0, regime_info=reg_bull)
    sc_hs = score_stock_bar(
        _row(cdl_engulfing=False, dow_s_double_top_warn=True, dow_s_head_shoulders_warn=True),
        prev, "SHORT", params, sector_flow_score=75.0, regime_info=reg_bull,
    )
    assert any(p == "三尊警戒(-6)" for p in sc_hs["indicator_details"]["penalties"])
    assert not any("ダブルトップ警戒" in p for p in sc_hs["indicator_details"]["penalties"])
    assert sc_hs["base_score"] == pytest.approx(max(0.0, sc_plain_nopen["base_score"] - 6.0), abs=0.2)

    # 3a. RR guardrail caps DIP_BUY S -> A and rank_summary explains RR bottleneck
    sc_a_rr = score_stock_bar(
        _row(
            dow_s_breakout=False, dow_s_sh1=1120.0, dow_s_dist_sh1_atr=3.68,
            bb_upper2=1150.0, high_20d_prev=1120.0, bb_z=0.5, dev_ma25_pct=1.0,
        ),
        prev, "SHORT", params, sector_flow_score=65.0, regime_info=reg_bull,
    )
    assert sc_a_rr["style_tag"] == "DIP_BUY"
    assert sc_a_rr["adjusted_rank"] == "A"
    assert "RR比" in sc_a_rr["indicator_details"]["rank_summary"]

    # 3b. Headwind caps DIP_BUY S -> A (when RR >= 1.5) and rank_summary explains 逆風
    reg_bear = {"regime_bonus": -2.0, "regime_label": "弱気", "reasons": []}
    sc_a = score_stock_bar(
        _row(
            dow_s_breakout=False, dow_s_sh1=1145.0, dow_s_dist_sh1_atr=4.68,
            bb_upper2=1160.0, high_20d_prev=1145.0, bb_z=0.5, dev_ma25_pct=1.0,
        ),
        prev, "SHORT", params, sector_flow_score=65.0, regime_info=reg_bear,
    )
    assert sc_a["style_tag"] == "DIP_BUY"
    assert sc_a["adjusted_rank"] == "A"
    assert "【Aの理由】" in sc_a["indicator_details"]["rank_summary"]
    assert "逆風" in sc_a["indicator_details"]["rank_summary"]

    # 4. Push notification includes └ rank_summary
    txt = build_push_summary_text(
        as_of_date="2026-12-18",
        regime_info=reg_bull,
        emerging_themes=[],
        top_themes=[],
        top_signals_short=[{
            "code": "7203.T",
            "stock_name": "トヨタ",
            "is_watchlist": True,
            "base_rank": "S",
            "adjusted_rank": "S",
            "base_score": sc_s["base_score"],
            "option_bonus": sc_s["option_bonus"],
            "style_label": sc_s["style_label"],
            "risk_reward_ratio": sc_s["risk_reward_ratio"],
            "rakuten_order_type": "IFD（トレイリング）注文",
            "rank_summary": det_s["rank_summary"],
        }],
        top_signals_mid=[],
    )
    assert f"└ {det_s['rank_summary']}" in txt


def test_portfolio_advisor_sell_and_buy_notifications(monkeypatch) -> None:
    """仮想PFの売り/SL調整アラート5段階、当日エントリー除外、ブレーキ・1R株数、通知文生成を検証."""
    import base64
    import json

    from src.reporting.notifier import build_push_summary_text
    from src.scoring.portfolio_advisor import (
        eval_portfolio_adjustment,
        evaluate_portfolio_for_notification,
        load_portfolio_config,
    )

    # 1. load_portfolio_config: raw JSON, base64 JSON, invalid JSON
    sample_cfg = {
        "settings": {
            "initial_capital": 1_000_000,
            "risk_per_trade_pct": 1.5,
            "max_single_pct": 25,
            "max_heat_pct": 6.0,
            "use_brake": True,
        },
        "positions": [],
        "closed_trades": [],
    }
    raw_json = json.dumps(sample_cfg)
    monkeypatch.setenv("TEST_PF_JSON", raw_json)
    assert load_portfolio_config("TEST_PF_JSON") is not None

    b64_json = base64.b64encode(raw_json.encode("utf-8")).decode("ascii")
    monkeypatch.setenv("TEST_PF_JSON", b64_json)
    assert load_portfolio_config("TEST_PF_JSON") is not None

    monkeypatch.setenv("TEST_PF_JSON", "{invalid json")
    assert load_portfolio_config("TEST_PF_JSON") is None

    # 2. All 5 sell alert severities + same-day entry ignoring intraday low
    as_of = "2026-12-21"
    feature_dfs = {
        "1001.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1010.0, "low": 940.0, "close": 980.0}]),
        "1002.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1120.0, "low": 995.0, "close": 1080.0}]),
        "1003.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1060.0, "low": 995.0, "close": 1050.0}]),
        "1004.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1015.0, "low": 990.0, "close": 1005.0}]),
        "1005.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1015.0, "low": 990.0, "close": 1005.0}]),
        "1006.T": pd.DataFrame([{"date": as_of, "open": 1000.0, "high": 1010.0, "low": 940.0, "close": 985.0}]),
    }

    def _sig(code: str, name: str, close: float, adj_score: float, adj_rank: str, sl: float, themes: list[str], det: dict | None = None) -> dict:
        sc = {
            "adjusted_score": adj_score,
            "adjusted_rank": adj_rank,
            "base_rank": adj_rank,
            "sl_price": sl,
            "risk_reward_ratio": 2.1,
            "rakuten_order_type": "IFO注文",
            "indicator_details": det or {"cdl_label": "小陽線", "dow_trend": "UPTREND"},
        }
        return {
            "code": code,
            "name": name,
            "currency": "JPY",
            "is_watchlist": True,
            "themes": themes,
            "close": close,
            "short": sc,
            "mid": sc,
        }

    latest_signals = {
        "1001.T": _sig("1001.T", "損切株", 980.0, 55.0, "B", 950.0, ["半導体"]),
        "1002.T": _sig("1002.T", "利確株", 1080.0, 72.0, "A", 950.0, ["防衛"]),
        "1003.T": _sig("1003.T", "建値株", 1050.0, 70.0, "A", 950.0, ["銀行"]),
        "1004.T": _sig(
            "1004.T", "三尊警戒株", 1005.0, 50.0, "C", 900.0, ["旅行"],
            det={"cdl_label": "大陰線安値引け", "dow_trend": "UPTREND", "dow_head_shoulders_warn": True},
        ),
        "1005.T": _sig("1005.T", "期限株", 1005.0, 62.0, "B", 900.0, ["電線"]),
        "1006.T": _sig("1006.T", "当日買株", 985.0, 70.0, "A", 950.0, ["海運"]),
        "2001.T": _sig("2001.T", "買い候補単元", 1000.0, 84.0, "S", 950.0, ["データセンター"]),
        "2002.T": _sig("2002.T", "買い候補ミニ", 6000.0, 82.0, "S", 5700.0, ["半導体"]),
    }

    pf_cfg = {
        "settings": {
            "initial_capital": 2_000_000,
            "risk_per_trade_pct": 1.5,
            "max_single_pct": 25,
            "max_heat_pct": 15.0,
            "use_brake": True,
        },
        "positions": [
            {"code": "1001.T", "name": "損切株", "horizon": "short", "shares": 100, "entry_price": 1000.0, "entry_date": "2026-12-15", "tp_price": 1100.0, "sl_price": 950.0},
            {"code": "1002.T", "name": "利確株", "horizon": "short", "shares": 100, "entry_price": 1000.0, "entry_date": "2026-12-15", "tp_price": 1100.0, "sl_price": 950.0},
            {"code": "1003.T", "name": "建値株", "horizon": "mid", "shares": 100, "entry_price": 1000.0, "entry_date": "2026-12-10", "tp_price": 1200.0, "sl_price": 950.0, "breakeven_locked": False},
            {"code": "1004.T", "name": "三尊警戒株", "horizon": "short", "shares": 100, "entry_price": 1000.0, "entry_date": "2026-12-18", "tp_price": 1200.0, "sl_price": 900.0},
            {"code": "1005.T", "name": "期限株", "horizon": "short", "shares": 100, "entry_price": 1000.0, "entry_date": "2026-12-01", "tp_price": 1200.0, "sl_price": 900.0},
            {"code": "1006.T", "name": "当日買株", "horizon": "short", "shares": 100, "entry_price": 990.0, "entry_date": as_of, "tp_price": 1100.0, "sl_price": 950.0},
        ],
        "closed_trades": [],
    }
    reg_neutral = {"regime_bonus": 1.0, "regime_label": "中立", "reasons": []}
    report = evaluate_portfolio_for_notification(
        pf_cfg=pf_cfg,
        latest_signals_map=latest_signals,
        feature_dfs=feature_dfs,
        regime_info=reg_neutral,
        as_of_date=as_of,
    )
    codes_to_alert = {p["code"]: p["sell_alert"]["code"] for p in report["sell_alerts"]}
    assert codes_to_alert == {
        "1001.T": "SL_HIT",
        "1002.T": "TP_HIT",
        "1003.T": "BE_LOCK",
        "1004.T": "CHART_WARN",
        "1005.T": "TIME_EXIT",
    }
    assert "1006.T" not in codes_to_alert  # same-day entry ignores intraday low=940
    assert report["urgent_sell_count"] == 4
    assert [p["code"] for p in report["buy_candidates_short"]] == ["2001.T", "2002.T"]
    assert report["buy_candidates_short"][0]["size_short"].startswith("500株") or "株(" in report["buy_candidates_short"][0]["size_short"]
    assert report["buy_candidates_short"][1]["size_short"].startswith("ミニ")

    # 3. Cash x regime brake (-8pt), theme overlap (-3pt), heat cap (-12pt, blocked=True)
    pf_brake_metrics = {
        "settings": {"use_brake": True, "max_heat_pct": 6.0},
        "invested_pct": 40.0,
        "heat_pct": 6.5,
        "held_themes": {"半導体": "1001.T"},
    }
    adj_brk = eval_portfolio_adjustment(
        latest_signals["2002.T"], latest_signals["2002.T"]["short"], pf_brake_metrics, {"regime_bonus": -2.5}
    )
    assert adj_brk["penalty"] == 23  # 8 (bear+invested) + 12 (heat cap) + 3 (theme overlap)
    assert adj_brk["blocked"] is True
    assert adj_brk["pf_rank"] == "B"

    # 4. Notification text output (with & without portfolio_report)
    msg_pub = build_push_summary_text(as_of, reg_neutral, [], [], [], [])
    assert msg_pub.startswith("📊 **日本株スイング定時分析")

    msg_pf = build_push_summary_text(as_of, reg_neutral, [], [], [], [], portfolio_report=report)
    assert msg_pf.startswith("🚨【要対応・売りアラート4件】")
    assert "🚨 損切撤退" in msg_pf
    assert "🎯 利確売り" in msg_pf
    assert "🔒 SL建値引上げ" in msg_pf
    assert "🟢買い推奨" in msg_pf


def test_phase2a_jpx_parsers_and_storage(tmp_path) -> None:
    """Phase 2a JPX各パーサ、閾値消失のクリア、旧スキーマ自動移行、DB集計を検証."""
    import sqlite3

    from src.fetcher.supply_demand import (
        _normalize_jpx_code,
        parse_earnings_rows,
        parse_mtall_text,
        parse_mtdaily_rows,
        parse_short_positions_rows,
    )
    from src.storage.repository import StockRepository

    # 1. Code normalization (4-char, 5-char TSE check digit, alpha codes)
    assert _normalize_jpx_code("7203") == "7203.T"
    assert _normalize_jpx_code(7203.0) == "7203.T"
    assert _normalize_jpx_code("38580") == "3858.T"
    assert _normalize_jpx_code("278A0") == "278A.T"
    assert _normalize_jpx_code("ABC") is None

    # 2. mtall.pdf text parser (real JPX row samples, 1-share units)
    mtall_sample = (
        "B トヨタ自動車\u3000普通株式 プライム 貸 72030 JP3633400001 株数 Shs. "
        "1,021,200 ▲ 73,700 0.0% 7,802,700 ▲ 103,400 0.1% 277,200\n"
        "B ユビキタスＡＩ\u3000普通株式 スタンダード 制 38580 JP3952840001 株数 Shs. "
        "48,300 46,100 0.5% 1,280,900 36,200 12.2% 48,300\n"
    )
    mg = parse_mtall_text(mtall_sample, {"7203.T", "3858.T"}, "2026-12-18")
    assert mg["7203.T"]["margin_sell"] == 1_021_200.0
    assert mg["7203.T"]["margin_buy"] == 7_802_700.0
    assert mg["7203.T"]["credit_ratio"] == pytest.approx(7.64, abs=0.01)
    assert mg["3858.T"]["margin_sell"] == 48_300.0
    assert mg["3858.T"]["margin_buy"] == 1_280_900.0
    assert mg["3858.T"]["credit_ratio"] == pytest.approx(26.52, abs=0.01)

    # 3. mtdaily.xlsx row parser (dynamic header + flag)
    mtdaily_rows = [
        ["", "", "", "", "市場", "銘柄種別", "コード", "新証券コード", "売残高", "前日比", "上場比", "買残高"],
        ["B", "規", "", "ユビキタスＡＩ", "スタンダード", "制", "38580", "JP3952840001", 50000, 1700, 0.5, 1300000],
    ]
    md = parse_mtdaily_rows(mtdaily_rows, {"3858.T"}, "2026-12-21")
    assert md["3858.T"]["margin_flag"] == "規"
    assert md["3858.T"]["margin_buy"] == 1_300_000.0
    assert md["3858.T"]["credit_ratio"] == pytest.approx(26.0, abs=0.01)

    # 4. Short_Positions.xls parser (decimal fraction -> % + disappearance clearing)
    short_rows = [
        ["", "計算年月日", "銘柄コード", "銘柄名", "", "商号・名称・氏名", "", "", "", "", "空売り残高割合", "空売り残高数量", "", "", "", "備考"],
        ["", "Date of Calculation", "Code of Stock", "", "", "Name of Short Seller", "", "", "", "", "Ratio", "Shares", "", "", "", "Notes"],
        ["", 46374.0, 7203.0, "トヨタ", "", "Seller A", "", "", "", "", 0.0132, 100000.0, "", "", "", ""],
        ["", 46374.0, 7203.0, "トヨタ", "", "Seller B", "", "", "", "", 0.0080, 50000.0, "", "", "", ""],
        ["", 46375.0, 7203.0, "トヨタ", "", "Seller B", "", "", "", "", "0.5%未満", 0.0, "", "", "", "Below the threshold"],
    ]
    filings = parse_short_positions_rows(short_rows, {"7203.T"})
    assert len(filings) == 3
    assert filings[0]["ratio_pct"] == pytest.approx(1.32)
    assert filings[2]["ratio_pct"] == 0.0

    # 5. kessan*.xlsx parser
    earn_rows = [
        ["決算発表予定日", "コード", "会社名", "", "", "", "", "種別"],
        [46379, "7203", "トヨタ", "", "", "", "", "第３四半期"],
    ]
    er = parse_earnings_rows(earn_rows, {"7203.T"}, "2026-12-21T00:00:00+00:00")
    assert er[0]["announcement_date"] == "2026-12-23"
    assert er[0]["fiscal_period"] == "第３四半期"

    # 6. Legacy DB migration + repository upsert/aggregation
    db_path = tmp_path / "phase2a.db"
    con = sqlite3.connect(db_path)
    con.execute(
        """
        CREATE TABLE supply_demand_weekly (
            code TEXT NOT NULL,
            date TEXT NOT NULL,
            margin_buy REAL,
            margin_sell REAL,
            credit_ratio REAL,
            inst_short_ratio REAL,
            PRIMARY KEY (code, date)
        )
        """
    )
    con.commit()
    con.close()

    repo = StockRepository(db_path)
    repo.sync_universe(
        [{"code": "7203.T", "name": "トヨタ", "asset_type": "JP_EQUITY", "market": "東P", "sector_name": "自動車", "is_watchlist": True, "currency": "JPY"}],
        {},
    )
    # Seller B cleared to 0.0 on newer calc_date -> aggregated should only count Seller A (1.32%, count=1)
    repo.upsert_inst_short_positions(filings)
    agg = repo.get_aggregated_inst_shorts("2026-12-21")
    assert agg["7203.T"]["inst_short_ratio"] == pytest.approx(1.32)
    assert agg["7203.T"]["inst_short_count"] == 1

    repo.upsert_supply_demand_weekly([
        {
            "code": "7203.T",
            "date": "2026-12-21",
            "margin_buy": mg["7203.T"]["margin_buy"],
            "margin_sell": mg["7203.T"]["margin_sell"],
            "credit_ratio": mg["7203.T"]["credit_ratio"],
            "inst_short_ratio": agg["7203.T"]["inst_short_ratio"],
            "inst_short_count": agg["7203.T"]["inst_short_count"],
            "margin_flag": "日",
            "margin_date": "2026-12-18",
            "short_date": agg["7203.T"]["short_date"],
        }
    ])
    sd_latest = repo.get_latest_supply_demand_map()
    assert sd_latest["7203.T"]["margin_flag"] == "日"
    assert sd_latest["7203.T"]["inst_short_count"] == 1

    repo.upsert_earnings_schedule(er)
    em = repo.get_next_earnings_map("2026-12-21")
    assert em["7203.T"]["next_earnings_date"] == "2026-12-23"
    assert repo.get_next_earnings_map("2026-12-24") == {}


def test_portfolio_switching_proposals_and_gmail() -> None:
    """案1スイッチング提案の発動条件（3営業日以上・B以下・新規S/RR1.8/差20pt・枠逼迫）とGmail文面を検証."""
    from src.reporting.notifier import build_push_summary_text
    from src.scoring.portfolio_advisor import evaluate_portfolio_for_notification

    as_of = "2026-12-22"  # Tuesday (3+ biz days since 2026-12-16 Wed = Thu, Fri, Mon, Tue = 4 biz days)

    def _sig(code: str, name: str, close: float, adj_score: float, adj_rank: str, sl: float, rr: float, themes: list[str]) -> dict:
        sc = {
            "adjusted_score": adj_score,
            "adjusted_rank": adj_rank,
            "base_rank": adj_rank,
            "sl_price": sl,
            "risk_reward_ratio": rr,
            "rakuten_order_type": "IFO注文",
            "indicator_details": {"cdl_label": "小陽線", "dow_trend": "UPTREND"},
        }
        return {
            "code": code,
            "name": name,
            "currency": "JPY",
            "is_watchlist": True,
            "themes": themes,
            "close": close,
            "short": sc,
            "mid": sc,
        }

    # Total capital = 1,000,000; 3 held positions cost 900,000 (cash = 100,000 = 10% < 25%, heat = 6.0% >= 6.0%!)
    # Pos A: 4 biz days held, deteriorated to B (60pt) -> ELIGIBLE VICTIM (frees 300k & 2.0% heat)
    # Pos B: 1 biz day held (2026-12-21 -> 2026-12-22), B (55pt) -> PROTECTED (<3 biz days)
    # Pos C: 7 biz days held, still A (74pt) -> PROTECTED (rank A, not B/C)
    # New Buy S: 86pt, RR=2.1 (gap=26 >= 20), close=1000, sl=960 -> BLOCKED before swap, feasible S after selling Pos A!
    latest_signals = {
        "1001.T": _sig("1001.T", "停滞株A", 1000.0, 60.0, "B", 933.3, 1.4, ["鉄鋼"]),
        "1002.T": _sig("1002.T", "直後株B", 1000.0, 55.0, "B", 933.3, 1.4, ["海運"]),
        "1003.T": _sig("1003.T", "好調株C", 1000.0, 74.0, "A", 933.3, 1.8, ["銀行"]),
        "2001.T": _sig("2001.T", "本命S", 1000.0, 86.0, "S", 960.0, 2.1, ["半導体"]),
        "2002.T": _sig("2002.T", "低RRS", 1000.0, 90.0, "S", 960.0, 1.5, ["防衛"]),  # RR < 1.8 -> excluded
    }
    pf_cfg = {
        "settings": {
            "initial_capital": 1_000_000,
            "risk_per_trade_pct": 1.5,
            "max_single_pct": 50,
            "max_heat_pct": 6.0,
            "use_brake": True,
        },
        "positions": [
            {"id": "pA", "code": "1001.T", "name": "停滞株A", "horizon": "short", "shares": 300, "entry_price": 1000.0, "entry_date": "2026-12-16", "tp_price": 1200.0, "sl_price": 933.3},
            {"id": "pB", "code": "1002.T", "name": "直後株B", "horizon": "short", "shares": 300, "entry_price": 1000.0, "entry_date": "2026-12-21", "tp_price": 1200.0, "sl_price": 933.3},
            {"id": "pC", "code": "1003.T", "name": "好調株C", "horizon": "short", "shares": 300, "entry_price": 1000.0, "entry_date": "2026-12-11", "tp_price": 1200.0, "sl_price": 933.3},
        ],
        "closed_trades": [],
    }
    reg_bull = {"regime_bonus": 2.0, "regime_label": "良好", "reasons": []}
    report = evaluate_portfolio_for_notification(
        pf_cfg=pf_cfg,
        latest_signals_map=latest_signals,
        feature_dfs={},
        regime_info=reg_bull,
        as_of_date=as_of,
    )
    assert report["blocked_by_heat"] is True
    assert len(report["switch_proposals_short"]) == 1
    sw = report["switch_proposals_short"][0]
    assert sw["sell_code"] == "1001.T"
    assert sw["buy_code"] == "2001.T"
    assert sw["score_gap"] == pytest.approx(26.0)
    assert sw["post_pf_rank"] == "S"
    assert "株(" in sw["post_size_short"]

    # Gmail text when switch exists WITHOUT urgent sells
    msg_sw = build_push_summary_text(as_of, reg_bull, [], [], [], [], portfolio_report=report)
    assert msg_sw.startswith("🔄【銘柄入替提案")
    assert "銘柄入れ替え提案（案1・枠逼迫時）" in msg_sw
    assert "売:1001.T 停滞株A" in msg_sw
    assert "買:★2001.T 本命S" in msg_sw

    # Gmail text when BOTH urgent sell and switch exist
    report_both = {**report, "urgent_sell_count": 1}
    msg_both = build_push_summary_text(as_of, reg_bull, [], [], [], [], portfolio_report=report_both)
    assert msg_both.startswith("🚨【要対応・売り1件/入替")


def test_plan_c_bugfixes_glitch_guard_mid_breakout_and_cooldown() -> None:
    """プランC純粋バグ修正3点(因果異常値ガード・MID dow_m_breakout・adjusted_rankクールダウン)を検証."""
    from pathlib import Path
    from types import SimpleNamespace

    from src.features.indicators import sanitize_ohlcv_causal

    params, _, _, _ = load_all_configs()

    # 1. 2日間 -90% ノイズ (382.7 -> 37.64 -> 37.14 -> 389.2) をフラット補完 & 厳格因果(前方一致)
    seq_glitch = [380.0, 381.0, 382.7, 37.64, 37.14, 389.2, 383.0]
    dates_g = pd.bdate_range("2026-03-25", periods=len(seq_glitch)).strftime("%Y-%m-%d").tolist()
    df_glitch = pd.DataFrame(
        [
            {
                "date": d,
                "open": p,
                "high": p * 1.005,
                "low": p * 0.995,
                "close": p,
                "volume": 1000.0 * (10.0 if p < 50.0 else 1.0),
                "turnover": p * 1000.0 * (10.0 if p < 50.0 else 1.0),
            }
            for d, p in zip(dates_g, seq_glitch)
        ]
    )
    san_full = sanitize_ohlcv_causal(df_glitch)
    assert san_full["close"].tolist() == pytest.approx([380.0, 381.0, 382.7, 382.7, 382.7, 389.2, 383.0])
    for t in range(len(df_glitch)):
        san_trunc = sanitize_ohlcv_causal(df_glitch.iloc[: t + 1].copy())
        assert float(san_trunc.iloc[-1]["close"]) == pytest.approx(float(san_full.iloc[t]["close"]))

    # 2. 永続的な未調整1:3分割 (5405 -> 1836 -> 1881 -> 1848 -> 1892 -> 1850) は max_glitch_bars=3 超過後に移行
    seq_split = [5405.0, 1836.0, 1881.0, 1848.0, 1892.0, 1850.0]
    dates_s = pd.bdate_range("2024-12-27", periods=len(seq_split)).strftime("%Y-%m-%d").tolist()
    df_split = pd.DataFrame(
        [
            {"date": d, "open": p, "high": p, "low": p, "close": p, "volume": 1000.0, "turnover": p * 1000.0}
            for d, p in zip(dates_s, seq_split)
        ]
    )
    san_split = sanitize_ohlcv_causal(df_split)
    assert san_split["close"].tolist() == pytest.approx([5405.0, 5405.0, 5405.0, 5405.0, 1892.0, 1850.0])

    # 3. 2日間 -90% ノイズを混入させた系列で build_stock_features の ret_20d に異常値が出ないこと
    syn = _make_synthetic_ohlcv(n=120, seed=77)
    base_px = float(syn.loc[80, "close"])
    for idx in (81, 82):
        for col in ("open", "high", "low", "close"):
            syn.loc[idx, col] = round(base_px * 0.1, 2)
        syn.loc[idx, "volume"] = float(syn.loc[idx, "volume"]) * 10.0
        syn.loc[idx, "turnover"] = syn.loc[idx, "close"] * syn.loc[idx, "volume"]
    feat_clean = build_stock_features(syn, params=params)
    r20_vals = feat_clean["ret_20d"].dropna()
    assert float(r20_vals.min()) > -50.0
    assert float(r20_vals.max()) < 100.0

    # 4. scorer.py: MIDは dow_m_breakout、SHORTは dow_s_breakout を参照すること
    def _mk_row(dow_s_bo: bool, dow_m_bo: bool) -> SimpleNamespace:
        return SimpleNamespace(
            date="2026-12-28",
            open=1000.0,
            high=1060.0,
            low=995.0,
            close=1050.0,
            ma5=1020.0,
            ma25=1000.0,
            ma75=960.0,
            ma5_slope=0.02,
            ma25_slope=0.015,
            ma75_slope=0.01,
            dev_ma25_pct=5.0,
            atr14=20.0,
            bb_mid=1005.0,
            bb_upper2=1065.0,
            bb_z=1.55,
            bb_width_pct_rank=40.0,
            rsi14=62.0,
            vol_ratio_20=1.6,
            up_down_vol_ratio_20=1.4,
            turnover_ratio_5_25=1.3,
            rs_20d_vs_topix=3.0,
            avg_turnover_5d=1_000_000_000.0,
            high_20d_prev=1100.0,  # close(1050) < high_20d_prev にして d_bo のみで差が出る状態にする
            dow_s_trend="UPTREND",
            dow_m_trend="UPTREND",
            dow_s_breakout=dow_s_bo,
            dow_m_breakout=dow_m_bo,
            dow_s_dist_sl1_atr=1.5,
            dow_m_dist_sl1_atr=2.0,
            dow_s_dist_sh1_atr=1.2,
            dow_m_dist_sh1_atr=1.2,
            dow_s_sl1=1020.0,
            dow_s_sl2=990.0,
            dow_m_sl1=1010.0,
            dow_m_sl2=970.0,
            dow_s_sh1=1090.0,
            dow_m_sh1=1090.0,
            dow_s_double_top_warn=False,
            dow_m_double_top_warn=False,
            dow_s_head_shoulders_warn=False,
            dow_m_head_shoulders_warn=False,
            dow_s_double_bottom_bo=False,
            dow_m_double_bottom_bo=False,
            cdl_label="通常足",
            cdl_hammer=False,
            cdl_engulfing=False,
            cdl_falling_knife=False,
            cdl_shooting_star=False,
            cdl_weekly_hammer=False,
            cdl_weekly_engulfing=False,
        )

    sc_m_s_only = score_stock_bar(_mk_row(True, False), None, horizon="MID", params=params)
    sc_m_m_only = score_stock_bar(_mk_row(False, True), None, horizon="MID", params=params)
    assert sc_m_s_only["style_tag"] == "BREAKOUT"
    assert sc_m_m_only["style_tag"] == "BREAKOUT"
    assert sc_m_m_only["indicator_details"]["pillars"]["dow"] > sc_m_s_only["indicator_details"]["pillars"]["dow"]

    sc_s_s_only = score_stock_bar(_mk_row(True, False), None, horizon="SHORT", params=params)
    sc_s_m_only = score_stock_bar(_mk_row(False, True), None, horizon="SHORT", params=params)
    assert sc_s_s_only["style_tag"] == "BREAKOUT"
    assert sc_s_m_only["style_tag"] == "BREAKOUT"
    assert sc_s_s_only["indicator_details"]["pillars"]["dow"] > sc_s_m_only["indicator_details"]["pillars"]["dow"]

    # 5. run_backtest.py のクールダウンキーが adjusted_rank になっていること
    bt_src = Path("run_backtest.py").read_text(encoding="utf-8")
    assert 'rk_key = (horizon, sc["adjusted_rank"])' in bt_src
    assert 'rk_key = (horizon, sc["base_rank"])' not in bt_src
