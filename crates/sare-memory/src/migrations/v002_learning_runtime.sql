------------------------------------------------------------------------------
-- Phase 2 parity slice: runtime truth, learning snapshots, richer transfer
-- ledger, artifacts/reuse, and rescue accounting.
------------------------------------------------------------------------------

CREATE TABLE runtime_runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    role            TEXT NOT NULL,
    pid             INTEGER,
    code_version    TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'booting',
    booted_at       TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_runtime_runs_role ON runtime_runs(role);
CREATE INDEX idx_runtime_runs_status ON runtime_runs(status);

CREATE TABLE runtime_heartbeats (
    role            TEXT PRIMARY KEY,
    pid             INTEGER,
    code_version    TEXT NOT NULL DEFAULT '',
    status          TEXT NOT NULL DEFAULT 'booting',
    healthy         INTEGER NOT NULL DEFAULT 1,
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    payload_json    TEXT NOT NULL DEFAULT '{}'
) WITHOUT ROWID;

CREATE TABLE learning_snapshots (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    scope           TEXT NOT NULL DEFAULT 'runtime',
    payload_json    TEXT NOT NULL
);
CREATE INDEX idx_learning_snapshots_scope ON learning_snapshots(scope, created_at DESC);

CREATE TABLE grounded_learning (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    tasks           INTEGER NOT NULL DEFAULT 0,
    successes       INTEGER NOT NULL DEFAULT 0,
    success_rate    REAL NOT NULL DEFAULT 0.0,
    payload_json    TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE retention_summaries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    due_items       INTEGER NOT NULL DEFAULT 0,
    retained_items  INTEGER NOT NULL DEFAULT 0,
    retention_rate  REAL NOT NULL DEFAULT 0.0,
    payload_json    TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE transfer_events (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    source_domain           TEXT NOT NULL,
    target_domain           TEXT NOT NULL,
    source_role             TEXT NOT NULL DEFAULT '',
    proposed_transform      TEXT NOT NULL DEFAULT '',
    status                  TEXT NOT NULL DEFAULT 'proposed',
    verified                INTEGER NOT NULL DEFAULT 0,
    evaluation_type         TEXT NOT NULL DEFAULT 'runtime',
    heldout_target_wins     INTEGER NOT NULL DEFAULT 0,
    heldout_target_tests    INTEGER NOT NULL DEFAULT 0,
    delta                   REAL,
    verified_at             TEXT,
    solve_uuid              TEXT NOT NULL DEFAULT '',
    metadata_json           TEXT NOT NULL DEFAULT '{}',
    UNIQUE (source_domain, target_domain, source_role, proposed_transform, evaluation_type, solve_uuid)
);
CREATE INDEX idx_transfer_events_domains ON transfer_events(source_domain, target_domain);
CREATE INDEX idx_transfer_events_verified ON transfer_events(verified, status);

CREATE TABLE transfer_stats (
    singleton_id                INTEGER PRIMARY KEY CHECK (singleton_id = 1),
    runtime_transfer_attempts   INTEGER NOT NULL DEFAULT 0,
    runtime_transfer_successes  INTEGER NOT NULL DEFAULT 0,
    verified_transfer_runs      INTEGER NOT NULL DEFAULT 0,
    verified_transfer_successes INTEGER NOT NULL DEFAULT 0,
    heldout_target_wins         INTEGER NOT NULL DEFAULT 0,
    heldout_target_tests        INTEGER NOT NULL DEFAULT 0,
    updated_at                  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
INSERT INTO transfer_stats (singleton_id) VALUES (1)
ON CONFLICT(singleton_id) DO NOTHING;

CREATE TABLE acquisition_artifacts (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    artifact_key            TEXT NOT NULL UNIQUE,
    domain                  TEXT NOT NULL DEFAULT 'general',
    source_kind             TEXT NOT NULL,
    source_locator          TEXT NOT NULL DEFAULT '',
    title                   TEXT NOT NULL DEFAULT '',
    verified                INTEGER NOT NULL DEFAULT 0,
    priority_boost          REAL NOT NULL DEFAULT 0.0,
    reused_in_solving       INTEGER NOT NULL DEFAULT 0,
    heldout_target_wins     INTEGER NOT NULL DEFAULT 0,
    heldout_target_tests    INTEGER NOT NULL DEFAULT 0,
    free_solve_gain         REAL NOT NULL DEFAULT 0.0,
    payload_json            TEXT NOT NULL DEFAULT '{}',
    updated_at              TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_acquisition_artifacts_domain ON acquisition_artifacts(domain, verified);
CREATE INDEX idx_acquisition_artifacts_source ON acquisition_artifacts(source_kind, verified);

CREATE TABLE rescue_stats (
    domain              TEXT NOT NULL,
    rescue_source       TEXT NOT NULL,
    attempts            INTEGER NOT NULL DEFAULT 0,
    rescues             INTEGER NOT NULL DEFAULT 0,
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (domain, rescue_source)
) WITHOUT ROWID;
