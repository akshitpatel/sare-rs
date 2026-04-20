------------------------------------------------------------------------------
-- Phase 4 parity slice: task context and durable result accounting.
------------------------------------------------------------------------------

ALTER TABLE learning_tasks ADD COLUMN suite_name TEXT NOT NULL DEFAULT '';
ALTER TABLE learning_tasks ADD COLUMN attempts INTEGER NOT NULL DEFAULT 0;
ALTER TABLE learning_tasks ADD COLUMN successes INTEGER NOT NULL DEFAULT 0;
ALTER TABLE learning_tasks ADD COLUMN last_result_json TEXT NOT NULL DEFAULT '{}';
