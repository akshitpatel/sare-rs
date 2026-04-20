-- v007: tiered corpus progress tracking + durable self-model snapshots
-- Part of the 90-day autonomy roadmap (Phase 1, Days 1-30).

-- Per-corpus ingestion state with cursor, ROI counters, and tier config.
CREATE TABLE IF NOT EXISTS corpus_progress (
    corpus_id           TEXT    PRIMARY KEY,
    tier                INTEGER NOT NULL DEFAULT 1,
    enabled             INTEGER NOT NULL DEFAULT 1,
    cursor              TEXT,
    last_import_at      TEXT,
    records_imported    INTEGER NOT NULL DEFAULT 0,
    concepts_promoted   INTEGER NOT NULL DEFAULT 0,
    concepts_blocked    INTEGER NOT NULL DEFAULT 0,
    world_model_delta   INTEGER NOT NULL DEFAULT 0,
    consecutive_low_roi INTEGER NOT NULL DEFAULT 0,
    config_json         TEXT,
    updated_at          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

-- Durable self-model snapshots — one row per interval, newest read at cycle start.
CREATE TABLE IF NOT EXISTS self_model (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    payload    TEXT    NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_self_model_created ON self_model(created_at);
