-- Permanent research record. Append-only: triggers reject UPDATE and DELETE on every table here.
-- Corrections and re-evaluations are new rows linked to the original.

CREATE TABLE IF NOT EXISTS prediction_journal (
    prediction_id TEXT PRIMARY KEY,
    report_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- premarket | post_open
    role TEXT NOT NULL,                 -- champion (published) | challenger (shadow, never published)
    horizon TEXT NOT NULL,              -- e.g. session_open_to_close
    issued_at TEXT NOT NULL,            -- when this record was written (before the outcome exists)
    data_cutoff TEXT NOT NULL,
    ticker TEXT NOT NULL,
    vol_rank INTEGER,
    price_ref REAL,                     -- premarket last at cutoff
    prior_close REAL,
    classification TEXT NOT NULL,       -- CALL | PUT | NO TRADE (after vetoes)
    direction_signal TEXT NOT NULL,     -- model's directional call before vetoes
    p_up REAL, p_down REAL, p_range REAL,
    expected_move_pct REAL,
    model_version TEXT NOT NULL,
    data_quality TEXT,
    reasoning TEXT,
    features TEXT NOT NULL,             -- JSON feature values exactly as the model saw them
    source_contrib TEXT NOT NULL,       -- JSON per research source: push toward up(+)/down(-) on P(up)-P(down)
    option_snapshot TEXT,               -- JSON selected evaluation contract(s) and their quotes at issuance
    news TEXT,                          -- JSON news status and links available at the cutoff
    assumptions TEXT,                   -- JSON thresholds, label rule, costs
    payload_hash TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_journal_session ON prediction_journal(session_date, kind, role);
CREATE INDEX IF NOT EXISTS ix_journal_ticker ON prediction_journal(ticker);

CREATE TABLE IF NOT EXISTS journal_corrections (
    correction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL REFERENCES prediction_journal(prediction_id),
    created_at TEXT NOT NULL,
    reason TEXT NOT NULL,
    payload TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidate_funnel (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    report_id TEXT NOT NULL,
    session_date TEXT NOT NULL,
    ticker TEXT NOT NULL,
    stage INTEGER NOT NULL,             -- last stage reached: 1 screened, 2 eligible, 3 options-checked, 4 ranked/published
    passed INTEGER NOT NULL,
    reason TEXT NOT NULL,
    vol_score REAL,
    recorded_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS ix_funnel_report ON candidate_funnel(report_id);

CREATE TABLE IF NOT EXISTS prediction_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    prediction_id TEXT NOT NULL REFERENCES prediction_journal(prediction_id),
    revision INTEGER NOT NULL,
    evaluated_at TEXT NOT NULL,
    status TEXT NOT NULL,               -- matured | missing
    missing_reason TEXT,
    label TEXT,                         -- UP | DOWN | RANGE under the same rule the model was trained on
    oc_ret REAL, gap_ret REAL, mfe REAL, mae REAL, realized_vol REAL,
    direction_hit INTEGER,              -- 1/0 for CALL/PUT, NULL for NO TRADE
    abstain_correct INTEGER,            -- NO TRADE and label RANGE
    magnitude_error REAL,               -- |expected_move - actual| in pct points
    option_status TEXT NOT NULL,        -- evaluated | not_evaluable | no_contract
    option_detail TEXT,
    likely_causes TEXT,                 -- JSON tags for the auditor
    details TEXT,
    UNIQUE (prediction_id, revision)
);

CREATE TABLE IF NOT EXISTS source_attribution_runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,                 -- backtest_ablation | prospective
    data_window TEXT NOT NULL,
    config_hash TEXT NOT NULL,
    data_hash TEXT NOT NULL,
    model_kind TEXT NOT NULL,
    n_rows INTEGER NOT NULL,
    n_days INTEGER NOT NULL,
    results TEXT NOT NULL,              -- JSON per source
    synthetic INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS model_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    version TEXT NOT NULL,
    event TEXT NOT NULL,                -- registered_challenger | promoted | rejected | rolled_back | baseline_champion
    effective_from TEXT,                -- first session the champion is used for
    detail TEXT NOT NULL
);

CREATE TRIGGER IF NOT EXISTS journal_no_update BEFORE UPDATE ON prediction_journal
BEGIN SELECT RAISE(ABORT, 'prediction_journal is append-only'); END;
CREATE TRIGGER IF NOT EXISTS journal_no_delete BEFORE DELETE ON prediction_journal
BEGIN SELECT RAISE(ABORT, 'prediction_journal is append-only'); END;
CREATE TRIGGER IF NOT EXISTS corrections_no_update BEFORE UPDATE ON journal_corrections
BEGIN SELECT RAISE(ABORT, 'journal_corrections is append-only'); END;
CREATE TRIGGER IF NOT EXISTS corrections_no_delete BEFORE DELETE ON journal_corrections
BEGIN SELECT RAISE(ABORT, 'journal_corrections is append-only'); END;
CREATE TRIGGER IF NOT EXISTS funnel_no_update BEFORE UPDATE ON candidate_funnel
BEGIN SELECT RAISE(ABORT, 'candidate_funnel is append-only'); END;
CREATE TRIGGER IF NOT EXISTS funnel_no_delete BEFORE DELETE ON candidate_funnel
BEGIN SELECT RAISE(ABORT, 'candidate_funnel is append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_no_update BEFORE UPDATE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
CREATE TRIGGER IF NOT EXISTS outcomes_no_delete BEFORE DELETE ON prediction_outcomes
BEGIN SELECT RAISE(ABORT, 'prediction_outcomes is append-only'); END;
CREATE TRIGGER IF NOT EXISTS attribution_no_update BEFORE UPDATE ON source_attribution_runs
BEGIN SELECT RAISE(ABORT, 'source_attribution_runs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS attribution_no_delete BEFORE DELETE ON source_attribution_runs
BEGIN SELECT RAISE(ABORT, 'source_attribution_runs is append-only'); END;
CREATE TRIGGER IF NOT EXISTS model_events_no_update BEFORE UPDATE ON model_events
BEGIN SELECT RAISE(ABORT, 'model_events is append-only'); END;
CREATE TRIGGER IF NOT EXISTS model_events_no_delete BEFORE DELETE ON model_events
BEGIN SELECT RAISE(ABORT, 'model_events is append-only'); END;
