-- On-demand research: instrument catalog, request queue, finished reports, manual prediction links, watchlist.

CREATE TABLE IF NOT EXISTS instruments (
    instrument_id TEXT PRIMARY KEY,     -- US:<exchange>:<symbol> | FX:<BASEQUOTE> | IDX:<code> | UK:LSE:<symbol>
    symbol TEXT NOT NULL,
    name TEXT NOT NULL,
    instrument_type TEXT NOT NULL,      -- stock | etf | adr | index | forex | other
    exchange TEXT NOT NULL,
    country TEXT NOT NULL,
    currency TEXT NOT NULL,             -- USD, GBP, GBX (pence), or the quote currency of a pair
    optionable INTEGER NOT NULL DEFAULT 0,
    active INTEGER NOT NULL DEFAULT 1,
    supported TEXT NOT NULL,            -- model | data_only | unsupported
    coverage_note TEXT,
    proxy_symbol TEXT,                  -- e.g. SPY for the S&P 500 index
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_instruments_symbol ON instruments(symbol);

CREATE TABLE IF NOT EXISTS research_requests (
    request_id TEXT PRIMARY KEY,
    instrument_id TEXT NOT NULL,
    origin TEXT NOT NULL,               -- manual_search | watchlist | experiment
    horizon TEXT NOT NULL,              -- session_open_to_close | all
    dedupe_key TEXT NOT NULL,
    requested_at TEXT NOT NULL,
    status TEXT NOT NULL,               -- queued | running | done | failed
    started_at TEXT,
    finished_at TEXT,
    progress TEXT NOT NULL DEFAULT '[]',
    research_id TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS ix_requests_key ON research_requests(dedupe_key, status);
CREATE INDEX IF NOT EXISTS ix_requests_status ON research_requests(status, requested_at);

CREATE TABLE IF NOT EXISTS research_reports (
    research_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    created_at TEXT NOT NULL,
    session_date TEXT,
    data_cutoff TEXT,
    model_version TEXT,
    classification TEXT,                -- CALL | PUT | NO TRADE | BULLISH | BEARISH | NEUTRAL | INSUFFICIENT VALIDATED DATA
    body TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_research_instrument ON research_reports(instrument_id, created_at);
CREATE TRIGGER IF NOT EXISTS research_reports_no_update BEFORE UPDATE ON research_reports
BEGIN SELECT RAISE(ABORT, 'research_reports is append-only'); END;
CREATE TRIGGER IF NOT EXISTS research_reports_no_delete BEFORE DELETE ON research_reports
BEGIN SELECT RAISE(ABORT, 'research_reports is append-only'); END;

CREATE TABLE IF NOT EXISTS manual_predictions (
    prediction_id TEXT PRIMARY KEY,     -- prediction_journal.prediction_id (kind='manual')
    research_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    origin TEXT NOT NULL,
    instrument_id TEXT NOT NULL,
    searched_at TEXT NOT NULL,
    learning_eligible INTEGER NOT NULL,
    eligibility_reason TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS manual_predictions_no_update BEFORE UPDATE ON manual_predictions
BEGIN SELECT RAISE(ABORT, 'manual_predictions is append-only'); END;
CREATE TRIGGER IF NOT EXISTS manual_predictions_no_delete BEFORE DELETE ON manual_predictions
BEGIN SELECT RAISE(ABORT, 'manual_predictions is append-only'); END;

CREATE TABLE IF NOT EXISTS watchlist (
    instrument_id TEXT PRIMARY KEY,
    added_at TEXT NOT NULL,
    removed_at TEXT
);
