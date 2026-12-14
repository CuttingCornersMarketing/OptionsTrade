-- Core schema. Applied by ior.db.migrate(); each file runs once, tracked in schema_migrations.

CREATE TABLE IF NOT EXISTS provenance_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_date TEXT NOT NULL,
    source TEXT NOT NULL,
    dataset TEXT NOT NULL,
    feed TEXT NOT NULL,
    as_of TEXT,
    received_at TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT
);
CREATE INDEX IF NOT EXISTS ix_prov_session ON provenance_log(session_date);

CREATE TABLE IF NOT EXISTS jobs (
    job_name TEXT NOT NULL,
    session_date TEXT NOT NULL,
    status TEXT NOT NULL,            -- running | done | failed
    attempt INTEGER NOT NULL DEFAULT 1,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    checkpoint TEXT,                 -- JSON: completed stages, so a restart resumes
    error TEXT,
    PRIMARY KEY (job_name, session_date)
);

CREATE TABLE IF NOT EXISTS publications (
    session_date TEXT NOT NULL,
    kind TEXT NOT NULL,              -- premarket | post_open
    report_id TEXT NOT NULL,
    published_at TEXT NOT NULL,
    status TEXT NOT NULL,            -- complete | incomplete
    PRIMARY KEY (session_date, kind)  -- prevents duplicate publications
);

CREATE TABLE IF NOT EXISTS reports (
    report_id TEXT PRIMARY KEY,
    session_date TEXT NOT NULL,
    kind TEXT NOT NULL,
    created_at TEXT NOT NULL,
    data_cutoff TEXT NOT NULL,
    model_version TEXT NOT NULL,
    status TEXT NOT NULL,
    body TEXT NOT NULL               -- full JSON report, immutable once written
);
CREATE INDEX IF NOT EXISTS ix_reports_session ON reports(session_date, kind);

CREATE TABLE IF NOT EXISTS news_snapshots (
    item_id TEXT NOT NULL,
    snapshot_at TEXT NOT NULL,       -- when we captured this version
    symbol TEXT,
    source TEXT NOT NULL,
    url TEXT,
    headline TEXT NOT NULL,
    summary TEXT,
    published_at TEXT NOT NULL,
    first_received_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    PRIMARY KEY (item_id, content_hash)
);
CREATE INDEX IF NOT EXISTS ix_news_received ON news_snapshots(first_received_at);

CREATE TABLE IF NOT EXISTS model_versions (
    version TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    kind TEXT NOT NULL,
    train_start TEXT NOT NULL,
    train_end TEXT NOT NULL,
    params TEXT NOT NULL             -- JSON incl. validated thresholds
);

CREATE TABLE IF NOT EXISTS prediction_log (
    session_date TEXT NOT NULL,
    kind TEXT NOT NULL,
    symbol TEXT NOT NULL,
    model_version TEXT NOT NULL,
    signal TEXT NOT NULL,
    p_up REAL, p_down REAL, p_range REAL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (session_date, kind, symbol)
);
