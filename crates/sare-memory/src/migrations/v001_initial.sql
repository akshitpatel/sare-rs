-- v001_initial.sql — SARE-RS initial schema
--
-- Maps directly to the JSON-to-SQLite plan in
-- `.claude/plans/mutable-percolating-blum.md` Part 5.
-- Every table here replaces a specific file under `data/memory/`.
-- This migration is APPEND-ONLY. Never edit it in place after merge;
-- add v002_*.sql instead.

PRAGMA foreign_keys = ON;

------------------------------------------------------------------------------
-- Category A: durable mutable state
------------------------------------------------------------------------------

-- Replaces: runtime control files
--   data/memory/daemon_heartbeat.json
--   data/memory/daemon_run_marker.json
--   data/memory/brain_state.json
-- Single-row keys, last-writer-wins.
CREATE TABLE runtime_state (
    key          TEXT PRIMARY KEY,
    value_json   TEXT NOT NULL,
    updated_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) WITHOUT ROWID;

-- Replaces: data/memory/world_model_v2.json → facts map.
-- Current shape:  { domain: [ {subject, predicate, value, confidence, ...} ] }
CREATE TABLE facts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    domain          TEXT NOT NULL,
    subject         TEXT NOT NULL,
    predicate       TEXT NOT NULL,
    value           TEXT NOT NULL DEFAULT '',
    key             TEXT NOT NULL DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0.5,
    trust           REAL NOT NULL DEFAULT 0.5,
    evidence_for    INTEGER NOT NULL DEFAULT 0,
    evidence_against INTEGER NOT NULL DEFAULT 0,
    strength        TEXT NOT NULL DEFAULT 'unknown',
    valid_until     TEXT,
    source          TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    updated_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (domain, subject, predicate, key)
);
CREATE INDEX idx_facts_domain       ON facts(domain);
CREATE INDEX idx_facts_subject      ON facts(subject);
CREATE INDEX idx_facts_confidence   ON facts(confidence DESC);

-- Replaces: world_model_v2.json → causal_links list.
CREATE TABLE causal_links (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    domain          TEXT NOT NULL,
    cause           TEXT NOT NULL,
    effect          TEXT NOT NULL,
    mechanism       TEXT NOT NULL DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0.5,
    evidence_count  INTEGER NOT NULL DEFAULT 0,
    last_observed   TEXT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (domain, cause, effect, mechanism)
);
CREATE INDEX idx_causal_links_domain ON causal_links(domain);

-- Replaces: world_model_v2.json → schemas list.
CREATE TABLE schemas (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    domain          TEXT NOT NULL,
    name            TEXT NOT NULL,
    body_json       TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.5,
    match_count     INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (domain, name)
);

-- Replaces: world_model_v2.json → beliefs list.
CREATE TABLE beliefs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    domain          TEXT NOT NULL,
    subject         TEXT NOT NULL,
    predicate       TEXT NOT NULL,
    value           TEXT NOT NULL DEFAULT '',
    key             TEXT NOT NULL DEFAULT '',
    confidence      REAL NOT NULL DEFAULT 0.5,
    evidence_for    INTEGER NOT NULL DEFAULT 0,
    evidence_against INTEGER NOT NULL DEFAULT 0,
    strength        TEXT NOT NULL DEFAULT 'unknown',
    valid_until     TEXT,
    last_updated    TEXT,
    UNIQUE (domain, subject, predicate, key)
);
CREATE INDEX idx_beliefs_domain ON beliefs(domain);

-- Replaces: world_model_v2.json → analogies list.
CREATE TABLE analogies (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_domain   TEXT NOT NULL,
    target_domain   TEXT NOT NULL,
    source_pattern  TEXT NOT NULL,
    target_pattern  TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.5,
    verified        INTEGER NOT NULL DEFAULT 0,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_analogies_src ON analogies(source_domain);

-- Replaces: data/memory/learning_monitor.json — time-series metrics.
CREATE TABLE learning_monitor (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    metric      TEXT NOT NULL,
    value       REAL NOT NULL,
    domain      TEXT NOT NULL DEFAULT ''
);
CREATE INDEX idx_lm_ts        ON learning_monitor(ts);
CREATE INDEX idx_lm_metric    ON learning_monitor(metric, ts);

-- Replaces: data/memory/autonomous_trainer_stats.json.
CREATE TABLE trainer_stats (
    key         TEXT PRIMARY KEY,
    value_json  TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) WITHOUT ROWID;

-- Replaces: data/memory/algorithm_selector.json.
CREATE TABLE algorithm_selector_winrates (
    task        TEXT NOT NULL,
    strategy    TEXT NOT NULL,
    wins        INTEGER NOT NULL DEFAULT 0,
    attempts    INTEGER NOT NULL DEFAULT 0,
    updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (task, strategy)
) WITHOUT ROWID;

-- Replaces: data/memory/knowledge_graph.json.
CREATE TABLE kg_triples (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject     TEXT NOT NULL,
    predicate   TEXT NOT NULL,
    object      TEXT NOT NULL,
    domain      TEXT NOT NULL DEFAULT '',
    confidence  REAL NOT NULL DEFAULT 0.5,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    UNIQUE (subject, predicate, object)
);
CREATE INDEX idx_kg_subject ON kg_triples(subject);
CREATE INDEX idx_kg_domain  ON kg_triples(domain);

-- Replaces: data/memory/concept_graph.json (nodes + edges split).
CREATE TABLE concept_nodes (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    domain      TEXT NOT NULL DEFAULT '',
    grounded    INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
) WITHOUT ROWID;
CREATE INDEX idx_concept_nodes_domain ON concept_nodes(domain);

CREATE TABLE concept_edges (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    src         TEXT NOT NULL REFERENCES concept_nodes(id) ON DELETE CASCADE,
    dst         TEXT NOT NULL REFERENCES concept_nodes(id) ON DELETE CASCADE,
    relation    TEXT NOT NULL,
    weight      REAL NOT NULL DEFAULT 1.0,
    UNIQUE (src, dst, relation)
);
CREATE INDEX idx_concept_edges_src ON concept_edges(src);
CREATE INDEX idx_concept_edges_dst ON concept_edges(dst);

-- Replaces: data/memory/causal_hierarchy.json.
CREATE TABLE causal_nodes (
    id          TEXT PRIMARY KEY,
    name        TEXT NOT NULL,
    domain      TEXT NOT NULL DEFAULT '',
    level       INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT
) WITHOUT ROWID;

CREATE TABLE causal_links_hier (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    parent      TEXT NOT NULL REFERENCES causal_nodes(id) ON DELETE CASCADE,
    child       TEXT NOT NULL REFERENCES causal_nodes(id) ON DELETE CASCADE,
    confidence  REAL NOT NULL DEFAULT 0.5,
    UNIQUE (parent, child)
);

------------------------------------------------------------------------------
-- Category B: append-only logs → SQLite tables
------------------------------------------------------------------------------

-- Replaces: data/memory/episodes.jsonl (234K+ rows today).
CREATE TABLE episodes (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    uuid            TEXT NOT NULL UNIQUE,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    domain          TEXT NOT NULL,
    problem         TEXT NOT NULL DEFAULT '',
    solved          INTEGER NOT NULL,
    steps           INTEGER NOT NULL DEFAULT 0,
    final_energy    REAL,
    transforms_json TEXT,
    signature       TEXT,
    metadata_json   TEXT
);
CREATE INDEX idx_episodes_domain    ON episodes(domain);
CREATE INDEX idx_episodes_solved    ON episodes(solved, domain);
CREATE INDEX idx_episodes_signature ON episodes(signature) WHERE signature IS NOT NULL;
CREATE INDEX idx_episodes_created   ON episodes(created_at);

-- Replaces: data/memory/frontier.jsonl.
CREATE TABLE frontier (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    signature   TEXT NOT NULL,
    domain      TEXT NOT NULL,
    score       REAL NOT NULL DEFAULT 0.0,
    payload_json TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX idx_frontier_sig    ON frontier(signature);
CREATE INDEX idx_frontier_domain ON frontier(domain, score DESC);

-- Replaces: data/memory/learning_quarantine.jsonl (44 MB).
CREATE TABLE quarantine (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    domain          TEXT NOT NULL,
    reason          TEXT NOT NULL,
    payload_json    TEXT NOT NULL
);
CREATE INDEX idx_quarantine_domain ON quarantine(domain, created_at);

-- Replaces: logs/solves.jsonl (2.9 GB today — auto-archive policy later).
CREATE TABLE solves (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    ts              TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    domain          TEXT NOT NULL,
    problem         TEXT NOT NULL,
    solved          INTEGER NOT NULL,
    steps           INTEGER NOT NULL DEFAULT 0,
    final_energy    REAL,
    elapsed_ms      INTEGER,
    payload_json    TEXT
);
CREATE INDEX idx_solves_ts       ON solves(ts);
CREATE INDEX idx_solves_domain   ON solves(domain, ts);

------------------------------------------------------------------------------
-- Category D: large static knowledge (with FTS5)
------------------------------------------------------------------------------

-- Replaces: data/memory/commonsense.json (43 MB, 611,631 facts).
CREATE TABLE commonsense_facts (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    subject     TEXT NOT NULL,
    relation    TEXT NOT NULL,
    object      TEXT NOT NULL,
    domain      TEXT NOT NULL DEFAULT '',
    confidence  REAL NOT NULL DEFAULT 0.5,
    trust       REAL NOT NULL DEFAULT 0.5,
    source      TEXT NOT NULL DEFAULT '',
    UNIQUE (subject, relation, object)
);
CREATE INDEX idx_cs_subject ON commonsense_facts(subject);
CREATE INDEX idx_cs_relation ON commonsense_facts(relation);
CREATE INDEX idx_cs_domain  ON commonsense_facts(domain);

-- Full-text search over (subject, relation, object).
CREATE VIRTUAL TABLE commonsense_fts USING fts5(
    subject,
    relation,
    object,
    content='commonsense_facts',
    content_rowid='id'
);

-- Triggers to keep FTS5 in sync with base table.
CREATE TRIGGER commonsense_ai AFTER INSERT ON commonsense_facts BEGIN
    INSERT INTO commonsense_fts(rowid, subject, relation, object)
    VALUES (new.id, new.subject, new.relation, new.object);
END;
CREATE TRIGGER commonsense_ad AFTER DELETE ON commonsense_facts BEGIN
    INSERT INTO commonsense_fts(commonsense_fts, rowid, subject, relation, object)
    VALUES ('delete', old.id, old.subject, old.relation, old.object);
END;
CREATE TRIGGER commonsense_au AFTER UPDATE ON commonsense_facts BEGIN
    INSERT INTO commonsense_fts(commonsense_fts, rowid, subject, relation, object)
    VALUES ('delete', old.id, old.subject, old.relation, old.object);
    INSERT INTO commonsense_fts(rowid, subject, relation, object)
    VALUES (new.id, new.subject, new.relation, new.object);
END;

-- Replaces: data/memory/learned_transfers.json.
CREATE TABLE transfers (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    source_domain   TEXT NOT NULL,
    target_domain   TEXT NOT NULL,
    rule_name       TEXT NOT NULL,
    success_rate    REAL NOT NULL DEFAULT 0.0,
    attempts        INTEGER NOT NULL DEFAULT 0,
    successes       INTEGER NOT NULL DEFAULT 0,
    last_seen       TEXT,
    UNIQUE (source_domain, target_domain, rule_name)
);

-- Replaces: data/memory/composite_rules.json.
CREATE TABLE composite_rules (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    name            TEXT NOT NULL UNIQUE,
    domain          TEXT NOT NULL DEFAULT '',
    body_json       TEXT NOT NULL,
    confidence      REAL NOT NULL DEFAULT 0.5,
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);

------------------------------------------------------------------------------
-- Long-tail key-value fallback for small state files that don't warrant
-- their own schema. Namespace = original filename (without .json).
------------------------------------------------------------------------------
CREATE TABLE kv_state (
    namespace   TEXT NOT NULL,
    key         TEXT NOT NULL,
    value_json  TEXT NOT NULL,
    updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (namespace, key)
) WITHOUT ROWID;

PRAGMA user_version = 1;
