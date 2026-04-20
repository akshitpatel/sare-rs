-- Migration: v009_learning_rebalance
-- Adds concept lifecycle state and richer verification telemetry.

ALTER TABLE concepts ADD COLUMN state TEXT NOT NULL DEFAULT 'promoted';
ALTER TABLE concepts ADD COLUMN heldout_wins INTEGER NOT NULL DEFAULT 0;
ALTER TABLE concepts ADD COLUMN heldout_tests INTEGER NOT NULL DEFAULT 0;
ALTER TABLE concepts ADD COLUMN cross_context_wins INTEGER NOT NULL DEFAULT 0;
ALTER TABLE concepts ADD COLUMN updated_at TEXT NOT NULL DEFAULT '';

UPDATE concepts
SET updated_at = CASE
    WHEN updated_at = '' THEN created_at
    ELSE updated_at
END;

CREATE INDEX idx_concepts_state ON concepts(state);
