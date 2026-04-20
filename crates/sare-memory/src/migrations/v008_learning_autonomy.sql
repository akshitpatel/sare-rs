-- Migration: v008_learning_autonomy
-- Supporting persistent frontier management and strategy credit assignment.

-- 1. Strategy Scorecard: Tracks success@difficulty per transform/algorithm.
CREATE TABLE strategy_scorecard (
    strategy_key TEXT NOT NULL,
    domain TEXT NOT NULL,
    difficulty_bucket REAL NOT NULL, -- e.g. 0.1, 0.5, 0.9
    attempts INTEGER NOT NULL DEFAULT 0,
    successes INTEGER NOT NULL DEFAULT 0,
    transfer_wins INTEGER NOT NULL DEFAULT 0,
    avg_energy_gain REAL NOT NULL DEFAULT 0,
    PRIMARY KEY (strategy_key, domain, difficulty_bucket)
) WITHOUT ROWID;

-- 2. Frontier Tasks: Persistent pool of failed problems for revived retries.
CREATE TABLE frontier_tasks (
    task_key TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    expression TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    artifact_key TEXT,
    difficulty REAL NOT NULL,
    fail_count INTEGER NOT NULL DEFAULT 0,
    last_fail_at DATETIME NOT NULL,
    next_retry_at DATETIME NOT NULL,
    scaffold_level INTEGER NOT NULL DEFAULT 0,
    metadata JSON
);

CREATE INDEX idx_frontier_next_retry ON frontier_tasks(next_retry_at);

-- 3. Policy State: Stores evolved weights and quotas for the LearningDirector.
-- We use a KV pattern or a singleton table.
CREATE TABLE learning_policy_state (
    key TEXT PRIMARY KEY,
    value JSON NOT NULL,
    updated_at DATETIME NOT NULL
);
