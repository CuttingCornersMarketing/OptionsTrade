-- Historical option quotes imported from a provider (for contract-level backtests).
CREATE TABLE IF NOT EXISTS hist_option_quotes (
    symbol TEXT NOT NULL,            -- OCC contract symbol
    underlying TEXT NOT NULL,
    expiration TEXT NOT NULL,
    strike REAL NOT NULL,
    right TEXT NOT NULL,             -- C | P
    quote_ts TEXT NOT NULL,          -- UTC ISO timestamp of the quote
    bid REAL, ask REAL,
    bid_size INTEGER, ask_size INTEGER,
    volume INTEGER, open_interest INTEGER,
    iv REAL, delta REAL,
    source TEXT NOT NULL,
    PRIMARY KEY (symbol, quote_ts)
);
CREATE INDEX IF NOT EXISTS ix_hoq_under_ts ON hist_option_quotes(underlying, quote_ts);

CREATE TABLE IF NOT EXISTS index_membership (
    symbol TEXT NOT NULL,
    index_name TEXT NOT NULL,        -- e.g. SP500, NDX
    start_date TEXT NOT NULL,
    end_date TEXT,                   -- NULL = still a member
    PRIMARY KEY (symbol, index_name, start_date)
);
