-- v012: persisted weights for the linear value head (Phase 2a).
--
-- One row per named head. The runtime loads the head named "default"
-- and uses it as an `AttentionScorer` to bias beam search.
-- `payload_json` carries: feature_names, weights (incl. bias), lambda,
-- training set size, training MAE, and the model_version tag.
--
-- Schema is intentionally narrow: features evolve fast, the table
-- shouldn't.

CREATE TABLE IF NOT EXISTS value_heads (
    name         TEXT    PRIMARY KEY,
    payload_json TEXT    NOT NULL,
    updated_at   TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
