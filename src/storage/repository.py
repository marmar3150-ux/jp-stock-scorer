"""SQLite永続化・リポジトリ層."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


SCHEMA_PATH = Path(__file__).parent / "schema.sql"


class StockRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        with self.connect() as conn:
            conn.executescript(schema_sql)
            cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(supply_demand_weekly)").fetchall()
            }
            migrations = [
                ("inst_short_count", "INTEGER DEFAULT 0"),
                ("margin_flag", "TEXT DEFAULT ''"),
                ("margin_date", "TEXT DEFAULT ''"),
                ("short_date", "TEXT DEFAULT ''"),
            ]
            for col_name, col_def in migrations:
                if col_name not in cols:
                    conn.execute(f"ALTER TABLE supply_demand_weekly ADD COLUMN {col_name} {col_def}")

    # ------------------------------------------------------------------
    # Config Snapshots
    # ------------------------------------------------------------------
    def register_config_snapshot(self, yaml_content: str) -> str:
        config_hash = hashlib.sha256(yaml_content.encode("utf-8")).hexdigest()[:16]
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO config_snapshots (config_hash, created_at, yaml_content)
                VALUES (?, ?, ?)
                """,
                (config_hash, now_iso, yaml_content),
            )
        return config_hash

    # ------------------------------------------------------------------
    # Stocks & Themes
    # ------------------------------------------------------------------
    def sync_universe(
        self,
        stocks_list: list[dict[str, Any]],
        themes_map: dict[str, list[str]],
    ) -> None:
        with self.connect() as conn:
            conn.execute("UPDATE stocks SET is_active = 0")
            for item in stocks_list:
                conn.execute(
                    """
                    INSERT INTO stocks (
                        code, name, asset_type, market, sector_name,
                        is_watchlist, currency, is_active
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(code) DO UPDATE SET
                        name = excluded.name,
                        asset_type = excluded.asset_type,
                        market = excluded.market,
                        sector_name = excluded.sector_name,
                        is_watchlist = excluded.is_watchlist,
                        currency = excluded.currency,
                        is_active = 1
                    """,
                    (
                        item["code"],
                        item["name"],
                        item["asset_type"],
                        item.get("market", "東P"),
                        item.get("sector_name", ""),
                        1 if item.get("is_watchlist", False) else 0,
                        item.get("currency", "JPY"),
                    ),
                )

            conn.execute("DELETE FROM stock_themes")
            valid_codes = {item["code"] for item in stocks_list}
            theme_rows: list[tuple[str, str]] = []
            for theme_name, codes in themes_map.items():
                for c in codes:
                    if c in valid_codes:
                        theme_rows.append((theme_name, c))
            conn.executemany(
                "INSERT OR IGNORE INTO stock_themes (theme_name, code) VALUES (?, ?)",
                theme_rows,
            )

    def get_active_stocks(self, asset_types: Iterable[str] | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if asset_types:
                types = list(asset_types)
                placeholders = ",".join("?" for _ in types)
                rows = conn.execute(
                    f"SELECT * FROM stocks WHERE is_active = 1 AND asset_type IN ({placeholders}) ORDER BY code",
                    types,
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM stocks WHERE is_active = 1 ORDER BY code"
                ).fetchall()
            return [dict(r) for r in rows]

    def get_stock_themes_map(self) -> dict[str, list[str]]:
        """code -> [theme_name, ...] の辞書を返す."""
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT code, theme_name FROM stock_themes ORDER BY theme_name"
            ).fetchall()
        out: dict[str, list[str]] = {}
        for r in rows:
            out.setdefault(r["code"], []).append(r["theme_name"])
        return out

    # ------------------------------------------------------------------
    # Daily Prices
    # ------------------------------------------------------------------
    def upsert_daily_prices(self, code: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        records = [
            (
                code,
                str(row.date),
                float(row.open),
                float(row.high),
                float(row.low),
                float(row.close),
                float(row.volume),
                float(row.turnover),
            )
            for row in df.itertuples(index=False)
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO daily_prices (code, date, open, high, low, close, volume, turnover)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code, date) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume,
                    turnover = excluded.turnover
                """,
                records,
            )
        return len(records)

    def load_prices(self, code: str) -> pd.DataFrame:
        with self.connect() as conn:
            df = pd.read_sql_query(
                """
                SELECT date, open, high, low, close, volume, turnover
                FROM daily_prices
                WHERE code = ?
                ORDER BY date ASC
                """,
                conn,
                params=(code,),
            )
        return df

    def load_all_prices_dict(self, codes: Iterable[str] | None = None) -> dict[str, pd.DataFrame]:
        with self.connect() as conn:
            if codes is not None:
                code_list = list(codes)
                if not code_list:
                    return {}
                placeholders = ",".join("?" for _ in code_list)
                df = pd.read_sql_query(
                    f"""
                    SELECT code, date, open, high, low, close, volume, turnover
                    FROM daily_prices
                    WHERE code IN ({placeholders})
                    ORDER BY code ASC, date ASC
                    """,
                    conn,
                    params=code_list,
                )
            else:
                df = pd.read_sql_query(
                    """
                    SELECT code, date, open, high, low, close, volume, turnover
                    FROM daily_prices
                    ORDER BY code ASC, date ASC
                    """,
                    conn,
                )
        out: dict[str, pd.DataFrame] = {}
        if df.empty:
            return out
        for code, grp in df.groupby("code", sort=False):
            out[str(code)] = grp.drop(columns=["code"]).reset_index(drop=True)
        return out

    # ------------------------------------------------------------------
    # Sector / Theme Daily Flows
    # ------------------------------------------------------------------
    def upsert_sector_flows(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        tuples = [
            (
                r["date"],
                r["group_type"],
                r["group_name"],
                float(r["flow_score"]),
                float(r.get("flow_delta_5d", 0.0)),
                1 if r.get("is_emerging", False) else 0,
                float(r.get("turnover_ratio_5_25", 1.0)),
                float(r.get("rel_return_5d", 0.0)),
                float(r.get("rel_return_20d", 0.0)),
                float(r.get("above_ma25_ratio", 0.0)),
                int(r.get("stock_count", 0)),
            )
            for r in rows
        ]
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO sector_theme_daily_flows (
                    date, group_type, group_name, flow_score, flow_delta_5d,
                    is_emerging, turnover_ratio_5_25, rel_return_5d,
                    rel_return_20d, above_ma25_ratio, stock_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(date, group_type, group_name) DO UPDATE SET
                    flow_score = excluded.flow_score,
                    flow_delta_5d = excluded.flow_delta_5d,
                    is_emerging = excluded.is_emerging,
                    turnover_ratio_5_25 = excluded.turnover_ratio_5_25,
                    rel_return_5d = excluded.rel_return_5d,
                    rel_return_20d = excluded.rel_return_20d,
                    above_ma25_ratio = excluded.above_ma25_ratio,
                    stock_count = excluded.stock_count
                """,
                tuples,
            )
        return len(tuples)

    def get_latest_sector_flows(self, target_date: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if target_date is None:
                row = conn.execute(
                    "SELECT MAX(date) AS max_d FROM sector_theme_daily_flows"
                ).fetchone()
                if not row or not row["max_d"]:
                    return []
                target_date = row["max_d"]
            rows = conn.execute(
                """
                SELECT * FROM sector_theme_daily_flows
                WHERE date = ?
                ORDER BY flow_score DESC, flow_delta_5d DESC
                """,
                (target_date,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Signals & Evaluations
    # ------------------------------------------------------------------
    def clear_backtest_signals(self, config_hash: str) -> None:
        with self.connect() as conn:
            conn.execute(
                "DELETE FROM signal_logs WHERE is_backtest = 1 AND config_hash = ?",
                (config_hash,),
            )

    def upsert_signals_with_evaluations(
        self,
        records: list[tuple[dict[str, Any], dict[str, Any] | None]],
    ) -> int:
        """シグナルと検証結果をトランザクション一括保存する."""
        if not records:
            return 0
        sig_tuples = [
            (
                sig["signal_date"],
                sig["code"],
                sig["horizon"],
                sig["config_hash"],
                float(sig["base_score"]),
                sig["base_rank"],
                float(sig["option_bonus"]),
                float(sig["sector_bonus"]),
                float(sig["regime_bonus"]),
                float(sig["adjusted_score"]),
                sig["adjusted_rank"],
                sig["style_tag"],
                float(sig["signal_close"]),
                float(sig["tp_price"]),
                sig["tp_reason"],
                float(sig["sl_price"]),
                sig["sl_reason"],
                float(sig["risk_reward_ratio"]),
                sig["rakuten_order_type"],
                json.dumps(sig["rakuten_order"], ensure_ascii=False),
                json.dumps(sig["indicator_details"], ensure_ascii=False),
                int(sig.get("is_backtest", 0)),
            )
            for sig, _ in records
        ]
        hashes = sorted({sig["config_hash"] for sig, _ in records})
        with self.connect() as conn:
            conn.executemany(
                """
                INSERT INTO signal_logs (
                    signal_date, code, horizon, config_hash,
                    base_score, base_rank, option_bonus, sector_bonus, regime_bonus,
                    adjusted_score, adjusted_rank, style_tag, signal_close,
                    tp_price, tp_reason, sl_price, sl_reason, risk_reward_ratio,
                    rakuten_order_type, rakuten_order_json, indicator_details_json,
                    is_backtest
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signal_date, code, horizon, config_hash) DO UPDATE SET
                    base_score = excluded.base_score,
                    base_rank = excluded.base_rank,
                    option_bonus = excluded.option_bonus,
                    sector_bonus = excluded.sector_bonus,
                    regime_bonus = excluded.regime_bonus,
                    adjusted_score = excluded.adjusted_score,
                    adjusted_rank = excluded.adjusted_rank,
                    style_tag = excluded.style_tag,
                    signal_close = excluded.signal_close,
                    tp_price = excluded.tp_price,
                    tp_reason = excluded.tp_reason,
                    sl_price = excluded.sl_price,
                    sl_reason = excluded.sl_reason,
                    risk_reward_ratio = excluded.risk_reward_ratio,
                    rakuten_order_type = excluded.rakuten_order_type,
                    rakuten_order_json = excluded.rakuten_order_json,
                    indicator_details_json = excluded.indicator_details_json,
                    is_backtest = excluded.is_backtest
                """,
                sig_tuples,
            )

            placeholders = ",".join("?" for _ in hashes)
            id_rows = conn.execute(
                f"""
                SELECT signal_id, signal_date, code, horizon, config_hash
                FROM signal_logs
                WHERE config_hash IN ({placeholders})
                """,
                hashes,
            ).fetchall()
            id_map = {
                (r["signal_date"], r["code"], r["horizon"], r["config_hash"]): r["signal_id"]
                for r in id_rows
            }

            eval_tuples = []
            for sig, ev in records:
                if ev is None:
                    continue
                sig_id = id_map.get(
                    (sig["signal_date"], sig["code"], sig["horizon"], sig["config_hash"])
                )
                if sig_id is None:
                    continue
                eval_tuples.append(
                    (
                        sig_id,
                        ev.get("actual_entry_date"),
                        ev.get("actual_entry_open"),
                        ev["status"],
                        ev.get("exit_date"),
                        ev.get("exit_price"),
                        int(ev.get("holding_days", 0)),
                        ev.get("return_pct"),
                        ev.get("r_multiple"),
                        ev.get("ret_5d_pct"),
                        ev.get("ret_10d_pct"),
                        ev.get("ret_20d_pct"),
                        ev.get("mfe_pct"),
                        ev.get("mae_pct"),
                    )
                )

            if eval_tuples:
                conn.executemany(
                    """
                    INSERT INTO signal_evaluations (
                        signal_id, actual_entry_date, actual_entry_open, status,
                        exit_date, exit_price, holding_days, return_pct, r_multiple,
                        ret_5d_pct, ret_10d_pct, ret_20d_pct, mfe_pct, mae_pct
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(signal_id) DO UPDATE SET
                        actual_entry_date = excluded.actual_entry_date,
                        actual_entry_open = excluded.actual_entry_open,
                        status = excluded.status,
                        exit_date = excluded.exit_date,
                        exit_price = excluded.exit_price,
                        holding_days = excluded.holding_days,
                        return_pct = excluded.return_pct,
                        r_multiple = excluded.r_multiple,
                        ret_5d_pct = excluded.ret_5d_pct,
                        ret_10d_pct = excluded.ret_10d_pct,
                        ret_20d_pct = excluded.ret_20d_pct,
                        mfe_pct = excluded.mfe_pct,
                        mae_pct = excluded.mae_pct
                    """,
                    eval_tuples,
                )
        return len(records)

    def get_pending_signals(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT s.*, e.status AS eval_status
                FROM signal_logs s
                LEFT JOIN signal_evaluations e ON s.signal_id = e.signal_id
                WHERE e.signal_id IS NULL OR e.status = 'PENDING'
                ORDER BY s.signal_date ASC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def update_evaluation(self, signal_id: int, ev: dict[str, Any]) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO signal_evaluations (
                    signal_id, actual_entry_date, actual_entry_open, status,
                    exit_date, exit_price, holding_days, return_pct, r_multiple,
                    ret_5d_pct, ret_10d_pct, ret_20d_pct, mfe_pct, mae_pct
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(signal_id) DO UPDATE SET
                    actual_entry_date = excluded.actual_entry_date,
                    actual_entry_open = excluded.actual_entry_open,
                    status = excluded.status,
                    exit_date = excluded.exit_date,
                    exit_price = excluded.exit_price,
                    holding_days = excluded.holding_days,
                    return_pct = excluded.return_pct,
                    r_multiple = excluded.r_multiple,
                    ret_5d_pct = excluded.ret_5d_pct,
                    ret_10d_pct = excluded.ret_10d_pct,
                    ret_20d_pct = excluded.ret_20d_pct,
                    mfe_pct = excluded.mfe_pct,
                    mae_pct = excluded.mae_pct
                """,
                (
                    signal_id,
                    ev.get("actual_entry_date"),
                    ev.get("actual_entry_open"),
                    ev["status"],
                    ev.get("exit_date"),
                    ev.get("exit_price"),
                    int(ev.get("holding_days", 0)),
                    ev.get("return_pct"),
                    ev.get("r_multiple"),
                    ev.get("ret_5d_pct"),
                    ev.get("ret_10d_pct"),
                    ev.get("ret_20d_pct"),
                    ev.get("mfe_pct"),
                    ev.get("mae_pct"),
                ),
            )

    def get_all_evaluated_signals(self, config_hash: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as conn:
            q = """
                SELECT s.*, st.name AS stock_name, st.asset_type, st.market, st.sector_name,
                       st.is_watchlist, st.currency,
                       e.actual_entry_date, e.actual_entry_open, e.status,
                       e.exit_date, e.exit_price, e.holding_days,
                       e.return_pct, e.r_multiple, e.ret_5d_pct, e.ret_10d_pct, e.ret_20d_pct,
                       e.mfe_pct, e.mae_pct
                FROM signal_logs s
                JOIN stocks st ON s.code = st.code
                LEFT JOIN signal_evaluations e ON s.signal_id = e.signal_id
            """
            params: tuple[Any, ...] = ()
            if config_hash:
                q += " WHERE s.config_hash = ?"
                params = (config_hash,)
            q += " ORDER BY s.signal_date DESC, s.adjusted_score DESC"
            rows = conn.execute(q, params).fetchall()
            return [dict(r) for r in rows]

    def get_latest_daily_signals(
        self,
        horizon: str | None = None,
        config_hash: str | None = None,
    ) -> list[dict[str, Any]]:
        with self.connect() as conn:
            use_bt: int | None = 0
            if config_hash:
                row = conn.execute(
                    "SELECT MAX(signal_date) AS max_d FROM signal_logs WHERE is_backtest = 0 AND config_hash = ?",
                    (config_hash,),
                ).fetchone()
                target_date = row["max_d"] if row else None
                if not target_date:
                    use_bt = None
                    row2 = conn.execute(
                        "SELECT MAX(signal_date) AS max_d FROM signal_logs WHERE config_hash = ?",
                        (config_hash,),
                    ).fetchone()
                    target_date = row2["max_d"] if row2 else None
            else:
                row = conn.execute(
                    "SELECT MAX(signal_date) AS max_d FROM signal_logs WHERE is_backtest = 0"
                ).fetchone()
                target_date = row["max_d"] if row else None
                if not target_date:
                    use_bt = None
                    row2 = conn.execute("SELECT MAX(signal_date) AS max_d FROM signal_logs").fetchone()
                    target_date = row2["max_d"] if row2 else None
            if not target_date:
                return []

            sub_where = ["signal_date >= date(?, '-10 days')"]
            sub_params: list[Any] = [target_date]
            if use_bt is not None:
                sub_where.append("is_backtest = ?")
                sub_params.append(use_bt)
            if config_hash:
                sub_where.append("config_hash = ?")
                sub_params.append(config_hash)
            if horizon:
                sub_where.append("horizon = ?")
                sub_params.append(horizon)

            q = f"""
                WITH latest_per_key AS (
                    SELECT code, horizon, MAX(signal_date) AS max_d
                    FROM signal_logs
                    WHERE {' AND '.join(sub_where)}
                    GROUP BY code, horizon
                )
                SELECT s.*, st.name AS stock_name, st.asset_type, st.market, st.sector_name,
                       st.is_watchlist, st.currency, e.status
                FROM signal_logs s
                JOIN latest_per_key l
                  ON s.code = l.code AND s.horizon = l.horizon AND s.signal_date = l.max_d
                JOIN stocks st ON s.code = st.code
                LEFT JOIN signal_evaluations e ON s.signal_id = e.signal_id
                WHERE 1=1
            """
            params: list[Any] = list(sub_params)
            if use_bt is not None:
                q += " AND s.is_backtest = ?"
                params.append(use_bt)
            if config_hash:
                q += " AND s.config_hash = ?"
                params.append(config_hash)
            if horizon:
                q += " AND s.horizon = ?"
                params.append(horizon)
            q += " ORDER BY s.adjusted_score DESC, s.base_score DESC"
            rows = conn.execute(q, params).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Phase 2a: JPX Supply/Demand & Earnings Schedule (Observe-Only)
    # ------------------------------------------------------------------
    def upsert_inst_short_positions(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.connect() as conn:
            valid_codes = {
                str(r["code"]) for r in conn.execute("SELECT code FROM stocks").fetchall()
            }
            tuples = [
                (
                    str(r["code"]),
                    str(r["seller_name"]),
                    str(r["calc_date"]),
                    float(r["ratio_pct"]),
                    float(r.get("shares") or 0.0),
                )
                for r in rows
                if str(r.get("code")) in valid_codes
            ]
            if not tuples:
                return 0
            conn.executemany(
                """
                INSERT INTO inst_short_positions (code, seller_name, calc_date, ratio_pct, shares)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(code, seller_name) DO UPDATE SET
                    calc_date = excluded.calc_date,
                    ratio_pct = excluded.ratio_pct,
                    shares = excluded.shares
                WHERE excluded.calc_date >= inst_short_positions.calc_date
                """,
                tuples,
            )
            return len(tuples)

    def get_aggregated_inst_shorts(
        self,
        as_of_date: str,
        lookback_days: int = 90,
    ) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT code,
                       ROUND(SUM(ratio_pct), 2) AS inst_short_ratio,
                       COUNT(*) AS inst_short_count,
                       MAX(calc_date) AS short_date
                FROM inst_short_positions
                WHERE ratio_pct >= 0.5
                  AND calc_date >= date(?, ?)
                GROUP BY code
                """,
                (as_of_date, f"-{int(lookback_days)} days"),
            ).fetchall()
            return {
                str(r["code"]): {
                    "inst_short_ratio": float(r["inst_short_ratio"] or 0.0),
                    "inst_short_count": int(r["inst_short_count"] or 0),
                    "short_date": str(r["short_date"] or ""),
                }
                for r in rows
            }

    def upsert_supply_demand_weekly(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.connect() as conn:
            valid_codes = {
                str(r["code"]) for r in conn.execute("SELECT code FROM stocks").fetchall()
            }
            tuples = [
                (
                    str(r["code"]),
                    str(r["date"]),
                    r.get("margin_buy"),
                    r.get("margin_sell"),
                    r.get("credit_ratio"),
                    r.get("inst_short_ratio"),
                    int(r.get("inst_short_count") or 0),
                    str(r.get("margin_flag") or ""),
                    str(r.get("margin_date") or ""),
                    str(r.get("short_date") or ""),
                )
                for r in rows
                if str(r.get("code")) in valid_codes
            ]
            if not tuples:
                return 0
            conn.executemany(
                """
                INSERT INTO supply_demand_weekly (
                    code, date, margin_buy, margin_sell, credit_ratio,
                    inst_short_ratio, inst_short_count, margin_flag, margin_date, short_date
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(code, date) DO UPDATE SET
                    margin_buy = COALESCE(excluded.margin_buy, supply_demand_weekly.margin_buy),
                    margin_sell = COALESCE(excluded.margin_sell, supply_demand_weekly.margin_sell),
                    credit_ratio = COALESCE(excluded.credit_ratio, supply_demand_weekly.credit_ratio),
                    inst_short_ratio = excluded.inst_short_ratio,
                    inst_short_count = excluded.inst_short_count,
                    margin_flag = CASE WHEN excluded.margin_flag != '' THEN excluded.margin_flag ELSE supply_demand_weekly.margin_flag END,
                    margin_date = CASE WHEN excluded.margin_date != '' THEN excluded.margin_date ELSE supply_demand_weekly.margin_date END,
                    short_date = CASE WHEN excluded.short_date != '' THEN excluded.short_date ELSE supply_demand_weekly.short_date END
                """,
                tuples,
            )
            return len(tuples)

    def get_latest_supply_demand_map(self) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                WITH latest_sd AS (
                    SELECT code, MAX(date) AS max_d
                    FROM supply_demand_weekly
                    GROUP BY code
                )
                SELECT s.*
                FROM supply_demand_weekly s
                JOIN latest_sd l
                  ON s.code = l.code AND s.date = l.max_d
                """
            ).fetchall()
            return {str(r["code"]): dict(r) for r in rows}

    def upsert_earnings_schedule(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.connect() as conn:
            valid_codes = {
                str(r["code"]) for r in conn.execute("SELECT code FROM stocks").fetchall()
            }
            tuples = [
                (
                    str(r["code"]),
                    str(r["announcement_date"]),
                    str(r.get("fiscal_period") or ""),
                    str(r.get("updated_at") or ""),
                )
                for r in rows
                if str(r.get("code")) in valid_codes
            ]
            if not tuples:
                return 0
            conn.executemany(
                """
                INSERT INTO earnings_schedule (code, announcement_date, fiscal_period, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(code, announcement_date) DO UPDATE SET
                    fiscal_period = excluded.fiscal_period,
                    updated_at = excluded.updated_at
                """,
                tuples,
            )
            return len(tuples)

    def get_next_earnings_map(self, as_of_date: str) -> dict[str, dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                WITH next_e AS (
                    SELECT code, MIN(announcement_date) AS min_d
                    FROM earnings_schedule
                    WHERE announcement_date >= ?
                    GROUP BY code
                )
                SELECT e.code, e.announcement_date, e.fiscal_period
                FROM earnings_schedule e
                JOIN next_e n
                  ON e.code = n.code AND e.announcement_date = n.min_d
                """,
                (as_of_date,),
            ).fetchall()
            return {
                str(r["code"]): {
                    "next_earnings_date": str(r["announcement_date"]),
                    "earnings_period": str(r["fiscal_period"] or ""),
                }
                for r in rows
            }
