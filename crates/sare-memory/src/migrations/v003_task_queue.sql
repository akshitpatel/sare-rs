------------------------------------------------------------------------------
-- Phase 3 parity slice: durable learning-task queue for broker/runtime use.
------------------------------------------------------------------------------

CREATE TABLE learning_tasks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    task_key        TEXT NOT NULL UNIQUE,
    domain          TEXT NOT NULL,
    expression      TEXT NOT NULL,
    source_kind     TEXT NOT NULL DEFAULT '',
    artifact_key    TEXT NOT NULL DEFAULT '',
    priority        REAL NOT NULL DEFAULT 0.0,
    heldout         INTEGER NOT NULL DEFAULT 0,
    status          TEXT NOT NULL DEFAULT 'pending',
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_learning_tasks_status ON learning_tasks(status, priority DESC, created_at ASC);
CREATE INDEX idx_learning_tasks_domain ON learning_tasks(domain, status);
