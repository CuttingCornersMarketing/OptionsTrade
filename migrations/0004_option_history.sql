-- Option quotes collected live, because no free source sells them after the fact. Append-only.

CREATE TABLE IF NOT EXISTS option_quotes_collected (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_date TEXT NOT NULL,
    slot TEXT NOT NULL,                 -- entry (after the open) | exit (before the close)
    captured_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    opt_right TEXT NOT NULL,            -- C | P
    delta_group TEXT NOT NULL,          -- d50 | d30
    contract TEXT NOT NULL,
    expiration TEXT NOT NULL,
    strike REAL NOT NULL,
    spot REAL,
    bid REAL, ask REAL, iv REAL, delta REAL, volume INTEGER, open_interest INTEGER,
    quote_ts TEXT,
    feed TEXT NOT NULL,
    UNIQUE (session_date, slot, ticker, opt_right, delta_group)
);

CREATE TABLE IF NOT EXISTS option_surface_daily (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_date TEXT NOT NULL,
    slot TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    ticker TEXT NOT NULL,
    spot REAL,
    atm_iv REAL,                        -- nearest eligible expiration
    iv30 REAL,                          -- interpolated to 30 days in total variance
    skew_25d REAL,                      -- IV(25-delta put) - IV(25-delta call), expiration nearest 30 days
    term_slope REAL,                    -- iv30 - atm_iv
    implied_move_pct REAL,              -- at-the-money straddle mid / spot, nearest expiration
    put_call_volume REAL, put_call_oi REAL,
    total_volume INTEGER, total_oi INTEGER,
    feed TEXT NOT NULL,
    UNIQUE (session_date, slot, ticker)
);

CREATE TABLE IF NOT EXISTS option_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL REFERENCES prediction_journal(prediction_id),
    opt_right TEXT NOT NULL,
    delta_group TEXT NOT NULL,
    evaluated_at TEXT NOT NULL,
    status TEXT NOT NULL,               -- evaluated | missing
    reason TEXT,
    contract TEXT,
    entry_ask REAL, entry_quote_ts TEXT,
    exit_bid REAL, exit_quote_ts TEXT,
    return_pct REAL,                    -- bought at the ask, sold at the bid, after commissions
    iv_change REAL,
    feed TEXT,
    rule TEXT NOT NULL,
    UNIQUE (prediction_id, opt_right, delta_group)
);

CREATE TRIGGER IF NOT EXISTS optq_no_update BEFORE UPDATE ON option_quotes_collected
BEGIN SELECT RAISE(ABORT, 'option_quotes_collected is append-only'); END;
CREATE TRIGGER IF NOT EXISTS optq_no_delete BEFORE DELETE ON option_quotes_collected
BEGIN SELECT RAISE(ABORT, 'option_quotes_collected is append-only'); END;
CREATE TRIGGER IF NOT EXISTS opts_no_update BEFORE UPDATE ON option_surface_daily
BEGIN SELECT RAISE(ABORT, 'option_surface_daily is append-only'); END;
CREATE TRIGGER IF NOT EXISTS opts_no_delete BEFORE DELETE ON option_surface_daily
BEGIN SELECT RAISE(ABORT, 'option_surface_daily is append-only'); END;
CREATE TRIGGER IF NOT EXISTS opto_no_update BEFORE UPDATE ON option_outcomes
BEGIN SELECT RAISE(ABORT, 'option_outcomes is append-only'); END;
CREATE TRIGGER IF NOT EXISTS opto_no_delete BEFORE DELETE ON option_outcomes
BEGIN SELECT RAISE(ABORT, 'option_outcomes is append-only'); END;
