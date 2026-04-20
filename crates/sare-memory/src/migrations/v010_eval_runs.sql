-- v010: held-out evaluation harness.
--
-- Eval problems are NEVER persisted as episodes (the runner uses
-- sare_core directly to avoid contaminating the training corpus).
-- Only this aggregate row is written, so we have an honest, monotone
-- measure of "did the system actually get better between SHAs?"

CREATE TABLE IF NOT EXISTS eval_runs (
    id                       INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at               TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    suite                    TEXT    NOT NULL,
    code_version             TEXT    NOT NULL,
    git_sha                  TEXT,
    total                    INTEGER NOT NULL,
    solved                   INTEGER NOT NULL,
    parse_errors             INTEGER NOT NULL,
    mean_expansions_solved   REAL,
    mean_elapsed_seconds_solved REAL,
    payload_json             TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_eval_runs_suite_created
    ON eval_runs(suite, created_at DESC);
