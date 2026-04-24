-- v013: abstraction substrate for Phase 3 generalization.
--
-- This augments the existing transfer/eval infrastructure with durable
-- abstraction, evidence, transfer-opportunity, and prediction-ledger
-- records. Existing tables such as learned_transforms, transfer_events,
-- eval_runs, and kv_state remain the primary truth sources for their
-- current responsibilities.

CREATE TABLE IF NOT EXISTS abstractions (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    status TEXT NOT NULL,
    origin TEXT NOT NULL,
    canonical_form TEXT NOT NULL,
    description TEXT NOT NULL,
    domain TEXT NOT NULL,
    source_domains_json TEXT NOT NULL,
    representation_family TEXT NOT NULL,
    structural_role TEXT,
    prerequisites_json TEXT NOT NULL,
    invariants_json TEXT NOT NULL,
    support_count INTEGER NOT NULL DEFAULT 0,
    eval_pass_rate REAL NOT NULL DEFAULT 0.0,
    transfer_pass_rate REAL NOT NULL DEFAULT 0.0,
    retention_pass_rate REAL NOT NULL DEFAULT 0.0,
    confidence REAL NOT NULL DEFAULT 0.0,
    novelty REAL NOT NULL DEFAULT 0.0,
    reuse_count INTEGER NOT NULL DEFAULT 0,
    failure_count INTEGER NOT NULL DEFAULT 0,
    last_verified_at TEXT,
    last_transfer_at TEXT,
    last_used_at TEXT,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
);

CREATE INDEX IF NOT EXISTS idx_abstractions_status
    ON abstractions(status);

CREATE INDEX IF NOT EXISTS idx_abstractions_domain
    ON abstractions(domain);

CREATE INDEX IF NOT EXISTS idx_abstractions_kind_status
    ON abstractions(kind, status);

CREATE UNIQUE INDEX IF NOT EXISTS idx_abstractions_canonical_domain
    ON abstractions(canonical_form, domain, kind);

CREATE TABLE IF NOT EXISTS abstraction_evidence (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    abstraction_id TEXT NOT NULL,
    evidence_kind TEXT NOT NULL,
    domain TEXT NOT NULL,
    episode_uuid TEXT,
    task_key TEXT,
    artifact_key TEXT,
    support_weight REAL NOT NULL DEFAULT 0.0,
    metadata_json TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    FOREIGN KEY (abstraction_id) REFERENCES abstractions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_abstraction_evidence_abstraction
    ON abstraction_evidence(abstraction_id);

CREATE INDEX IF NOT EXISTS idx_abstraction_evidence_episode
    ON abstraction_evidence(episode_uuid);

CREATE TABLE IF NOT EXISTS transfer_opportunities (
    id TEXT PRIMARY KEY,
    abstraction_id TEXT NOT NULL,
    source_domain TEXT NOT NULL,
    target_domain TEXT NOT NULL,
    target_representation_family TEXT NOT NULL,
    mapping_json TEXT NOT NULL,
    expected_invariants_json TEXT NOT NULL,
    distance TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 0.0,
    status TEXT NOT NULL DEFAULT 'pending',
    generated_from TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    last_attempt_at TEXT,
    FOREIGN KEY (abstraction_id) REFERENCES abstractions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_transfer_opportunities_status
    ON transfer_opportunities(status);

CREATE INDEX IF NOT EXISTS idx_transfer_opportunities_abstraction
    ON transfer_opportunities(abstraction_id);

CREATE INDEX IF NOT EXISTS idx_transfer_opportunities_target
    ON transfer_opportunities(target_domain, status);

CREATE TABLE IF NOT EXISTS prediction_ledger (
    id TEXT PRIMARY KEY,
    domain TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    expression TEXT NOT NULL,
    predicted_answer TEXT,
    predicted_transform TEXT,
    predicted_mechanism TEXT,
    expected_evidence_json TEXT NOT NULL,
    actual_answer TEXT,
    actual_transform TEXT,
    actual_mechanism TEXT,
    observed_evidence_json TEXT NOT NULL,
    solved INTEGER NOT NULL DEFAULT 0,
    surprise REAL NOT NULL DEFAULT 0.0,
    abstraction_id TEXT,
    transfer_opportunity_id TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    FOREIGN KEY (abstraction_id) REFERENCES abstractions(id) ON DELETE SET NULL,
    FOREIGN KEY (transfer_opportunity_id) REFERENCES transfer_opportunities(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_prediction_ledger_domain
    ON prediction_ledger(domain, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_prediction_ledger_surprise
    ON prediction_ledger(surprise DESC);
