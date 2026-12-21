-- 日本株「テクニカル定量スコアリング＆精度検証」SQLiteスキーマ

PRAGMA foreign_keys = ON;

-- 1. 銘柄・指数マスタ
CREATE TABLE IF NOT EXISTS stocks (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    asset_type TEXT NOT NULL,          -- JP_EQUITY / JP_ETF_ETN / US_EQUITY / SECTOR_ETF / MACRO_INDEX
    market TEXT NOT NULL,              -- 東P / 東S / 東G / 米国 / INDEX
    sector_name TEXT DEFAULT '',       -- 東証17/33業種区分
    is_watchlist INTEGER DEFAULT 0,    -- ユーザー監視銘柄フラグ (1/0)
    currency TEXT DEFAULT 'JPY',       -- JPY / USD / PTS
    is_active INTEGER DEFAULT 1
);

-- 2. テーマ紐づけ (多対多)
CREATE TABLE IF NOT EXISTS stock_themes (
    theme_name TEXT NOT NULL,
    code TEXT NOT NULL,
    PRIMARY KEY (theme_name, code),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE
);

-- 3. 日足株価 (分割調整済み・配当非調整の通常チャート価格)
CREATE TABLE IF NOT EXISTS daily_prices (
    code TEXT NOT NULL,
    date TEXT NOT NULL,                -- YYYY-MM-DD (取引所現地日付)
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    turnover REAL NOT NULL,            -- close * volume
    PRIMARY KEY (code, date),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_daily_prices_date ON daily_prices(date);

-- 4. セクター・テーマ資金流入日次ログ
CREATE TABLE IF NOT EXISTS sector_theme_daily_flows (
    date TEXT NOT NULL,
    group_type TEXT NOT NULL,          -- THEME / SECTOR_ETF
    group_name TEXT NOT NULL,
    flow_score REAL NOT NULL,          -- 0-100
    flow_delta_5d REAL DEFAULT 0.0,
    is_emerging INTEGER DEFAULT 0,     -- 初動急浮上アラート (1/0)
    turnover_ratio_5_25 REAL DEFAULT 1.0,
    rel_return_5d REAL DEFAULT 0.0,
    rel_return_20d REAL DEFAULT 0.0,
    above_ma25_ratio REAL DEFAULT 0.0,
    stock_count INTEGER DEFAULT 0,
    PRIMARY KEY (date, group_type, group_name)
);

CREATE INDEX IF NOT EXISTS idx_sector_flows_date ON sector_theme_daily_flows(date);

-- 5. Phase 2a: JPX信用残・機関空売り残高データ (観測・参考表示モード)
CREATE TABLE IF NOT EXISTS supply_demand_weekly (
    code TEXT NOT NULL,
    date TEXT NOT NULL,
    margin_buy REAL,
    margin_sell REAL,
    credit_ratio REAL,
    inst_short_ratio REAL,
    inst_short_count INTEGER DEFAULT 0,
    margin_flag TEXT DEFAULT '',
    margin_date TEXT DEFAULT '',
    short_date TEXT DEFAULT '',
    PRIMARY KEY (code, date),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE
);

-- 5b. Phase 2a: 機関投資家空売り残高の報告者別最新スナップショット
CREATE TABLE IF NOT EXISTS inst_short_positions (
    code TEXT NOT NULL,
    seller_name TEXT NOT NULL,
    calc_date TEXT NOT NULL,
    ratio_pct REAL NOT NULL,
    shares REAL DEFAULT 0.0,
    PRIMARY KEY (code, seller_name),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE
);

-- 5c. Phase 2a: JPX 決算発表予定日スケジュール
CREATE TABLE IF NOT EXISTS earnings_schedule (
    code TEXT NOT NULL,
    announcement_date TEXT NOT NULL,
    fiscal_period TEXT DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (code, announcement_date),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_earnings_date ON earnings_schedule(announcement_date);

-- 6. 設定ファイルスナップショット (チューニング前後の成績比較用)
CREATE TABLE IF NOT EXISTS config_snapshots (
    config_hash TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    yaml_content TEXT NOT NULL
);

-- 7. 日次・バックテスト シグナル判定ログ
CREATE TABLE IF NOT EXISTS signal_logs (
    signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    signal_date TEXT NOT NULL,
    code TEXT NOT NULL,
    horizon TEXT NOT NULL,             -- SHORT / MID
    config_hash TEXT NOT NULL,
    base_score REAL NOT NULL,          -- 純粋テクニカル基本点 (0-100)
    base_rank TEXT NOT NULL,           -- S / A / B / C
    option_bonus REAL NOT NULL,        -- セクター+地合いオプション点
    sector_bonus REAL NOT NULL,
    regime_bonus REAL NOT NULL,
    adjusted_score REAL NOT NULL,      -- 基本点 + オプション補正 (0-100クリップ)
    adjusted_rank TEXT NOT NULL,
    style_tag TEXT NOT NULL,           -- DIP_BUY / REVERSAL / BREAKOUT
    signal_close REAL NOT NULL,
    tp_price REAL NOT NULL,
    tp_reason TEXT NOT NULL,
    sl_price REAL NOT NULL,
    sl_reason TEXT NOT NULL,
    risk_reward_ratio REAL NOT NULL,
    rakuten_order_type TEXT NOT NULL,
    rakuten_order_json TEXT NOT NULL,
    indicator_details_json TEXT NOT NULL,
    is_backtest INTEGER DEFAULT 0,     -- 0: 日次運用シグナル / 1: バックテスト生成
    UNIQUE (signal_date, code, horizon, config_hash),
    FOREIGN KEY (code) REFERENCES stocks(code) ON DELETE CASCADE,
    FOREIGN KEY (config_hash) REFERENCES config_snapshots(config_hash)
);

CREATE INDEX IF NOT EXISTS idx_signal_logs_date_horizon ON signal_logs(signal_date, horizon);
CREATE INDEX IF NOT EXISTS idx_signal_logs_code ON signal_logs(code);

-- 8. フォワード答え合わせ・バックテスト検証結果
CREATE TABLE IF NOT EXISTS signal_evaluations (
    signal_id INTEGER PRIMARY KEY,
    actual_entry_date TEXT,
    actual_entry_open REAL,
    status TEXT NOT NULL,              -- PENDING / WIN_TP / LOSS_SL / TIME_EXIT / SKIPPED_GAP / AMBIGUOUS
    exit_date TEXT,
    exit_price REAL,
    holding_days INTEGER DEFAULT 0,
    return_pct REAL,
    r_multiple REAL,
    ret_5d_pct REAL,
    ret_10d_pct REAL,
    ret_20d_pct REAL,
    mfe_pct REAL,                      -- 最大含み益 (%)
    mae_pct REAL,                      -- 最大含み損 (%)
    FOREIGN KEY (signal_id) REFERENCES signal_logs(signal_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_signal_eval_status ON signal_evaluations(status);
