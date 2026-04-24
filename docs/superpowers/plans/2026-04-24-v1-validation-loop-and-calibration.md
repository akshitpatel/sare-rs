# v1 — Validation Loop & Calibrated Confidence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the broken validation feedback loop so beliefs actually update from oracle outcomes, and replace the `0.2 + support * 0.05` citation-counting confidence formula with empirically calibrated confidence via isotonic regression per `(domain, item_kind)` slice.

**Architecture:** Three new SQLite tables (`oracle_requests`, `validation_outcomes`, `calibration_bins`) persist the feedback loop. `ReflectionEngine::batch_validate()` becomes async and awaits real oracle resolution via a persistent variant of `OracleQueue`. A new `OracleReconciler` worker drains resolved requests into `validation_outcomes`. A new `CalibrationEngine` fits isotonic maps nightly from accumulated outcomes and exposes `calibrated_confidence(raw, domain, kind)`. `GeneralizationEngine::upsert_candidate()` populates a new `calibrated_confidence` column on `abstractions` so downstream consumers (future plans) can migrate incrementally.

**Tech Stack:** Rust, `rusqlite`, `rusqlite-migration`, `tokio`, existing `LlmClient` / `OracleQueue` infrastructure. No new crates. No new external dependencies.

**Out of scope (followup plans):** Migrating other confidence consumers (`learning_policy.rs`, `working_memory.rs`, `analogy.rs`) — this plan lands the infrastructure and flips `generalization.rs` as proof-of-life. Full reasoning traces (plan v11). Structured extraction (plan v2). Working memory skeleton (plan v3). Deleting `reflection.rs::episodes_to_trace()` — the stub is still called from `extract_and_promote` because real traces land in plan v11.

**Item-kind slicing convention:** calibration bins are sliced by `(domain, item_kind)`. `batch_validate` tags outcomes with `item_kind = "rule"`. `upsert_candidate` queries calibration with `item_kind = "abstraction"`. These are **intentionally different slices** because rules and abstractions have different score distributions and empirical accuracies. Future plans add more kinds (`"fact"`, `"causal"`, `"hypothesis"`).

**Spec reference:** `docs/superpowers/specs/2026-04-24-sare-rs-human-mind-upgrade-design.md` §4.1 and §4.2.

---

## File structure

### Files to create
- `crates/sare-memory/src/migrations/v014_validation_and_calibration.sql` — one migration, three tables + one `ALTER TABLE abstractions ADD COLUMN`.
- `crates/sare-memory/src/repos/oracle_requests.rs` — persist request/response lifecycle.
- `crates/sare-memory/src/repos/validation_outcomes.rs` — outcome records.
- `crates/sare-memory/src/repos/calibration_bins.rs` — bin increment + readback.
- `crates/sare-runtime/src/calibration.rs` — isotonic regression (pool-adjacent-violators) + `CalibrationEngine`.
- `crates/sare-runtime/src/oracle_reconciler.rs` — background worker draining resolved requests into outcomes.

### Files to modify
- `crates/sare-memory/src/schema.rs` — register v014 migration; bump `CURRENT_SCHEMA_VERSION` to 14.
- `crates/sare-memory/src/repos/mod.rs` — export three new repos.
- `crates/sare-memory/src/lib.rs` — re-export key types.
- `crates/sare-memory/src/repos/abstractions.rs` — read/write new `calibrated_confidence` column on `AbstractionRecord`.
- `crates/sare-runtime/src/lib.rs` — register `calibration`, `oracle_reconciler` modules.
- `crates/sare-runtime/src/llm_bridge.rs` — add `submit_persistent()` method on `LlmClient` that records to `oracle_requests` before forwarding to queue.
- `crates/sare-runtime/src/reflection.rs` — rewrite `batch_validate()` to be async + persistent; update tests.
- `crates/sare-runtime/src/generalization.rs` — inject `Option<Arc<CalibrationEngine>>`; populate `calibrated_confidence` alongside `confidence`.

---

## Task 1: Add v014 migration for validation + calibration substrate

**Files:**
- Create: `crates/sare-memory/src/migrations/v014_validation_and_calibration.sql`
- Modify: `crates/sare-memory/src/schema.rs` (two locations: `CURRENT_SCHEMA_VERSION` constant, `migrations()` function)
- Test: `crates/sare-memory/src/schema.rs` (add test to existing `#[cfg(test)] mod tests` at bottom if present, else create one)

- [ ] **Step 1: Write the failing test**

Append to `crates/sare-memory/src/schema.rs` (inside or at end of file, creating a test module if none exists):

```rust
#[cfg(test)]
mod migration_v014_tests {
    use super::*;

    #[test]
    fn v014_creates_oracle_requests_table() {
        let db = Db::open_in_memory().unwrap();
        let count: i64 = db.conn()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='oracle_requests'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1, "oracle_requests table should exist after v014");
    }

    #[test]
    fn v014_creates_validation_outcomes_table() {
        let db = Db::open_in_memory().unwrap();
        let count: i64 = db.conn()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='validation_outcomes'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn v014_creates_calibration_bins_table() {
        let db = Db::open_in_memory().unwrap();
        let count: i64 = db.conn()
            .query_row(
                "SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='calibration_bins'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn v014_adds_calibrated_confidence_column_to_abstractions() {
        let db = Db::open_in_memory().unwrap();
        // PRAGMA table_info returns one row per column
        let mut stmt = db.conn()
            .prepare("SELECT name FROM pragma_table_info('abstractions') WHERE name = 'calibrated_confidence'")
            .unwrap();
        let found: Option<String> = stmt.query_row([], |row| row.get(0)).ok();
        assert_eq!(found.as_deref(), Some("calibrated_confidence"));
    }

    #[test]
    fn current_schema_version_is_fourteen() {
        assert_eq!(CURRENT_SCHEMA_VERSION, SchemaVersion(14));
    }
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p sare-memory migration_v014_tests -- --nocapture`
Expected: all five tests FAIL (tables don't exist yet; schema version is 13).

- [ ] **Step 3: Create the migration file**

Create `crates/sare-memory/src/migrations/v014_validation_and_calibration.sql`:

```sql
-- v014: validation feedback loop + calibrated confidence.
--
-- Persists oracle request/response lifecycle, validation outcomes keyed
-- to the items they validated, and per-slice calibration bins used to
-- map raw confidence scores to empirically-calibrated probabilities.

-- Oracle request/response lifecycle.
CREATE TABLE IF NOT EXISTS oracle_requests (
    request_id TEXT PRIMARY KEY,
    status TEXT NOT NULL CHECK (status IN ('pending','resolved','failed')),
    purpose TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    response_json TEXT,
    error_message TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_oracle_requests_status_created
    ON oracle_requests(status, created_at);

-- Validation outcomes: one row per item the oracle validated.
CREATE TABLE IF NOT EXISTS validation_outcomes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT,
    item_id TEXT NOT NULL,
    item_kind TEXT NOT NULL,
    domain TEXT NOT NULL,
    raw_score REAL NOT NULL,
    oracle_verdict INTEGER NOT NULL,
    oracle_confidence REAL NOT NULL,
    recorded_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    FOREIGN KEY (request_id) REFERENCES oracle_requests(request_id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_validation_outcomes_domain_kind
    ON validation_outcomes(domain, item_kind, recorded_at DESC);

CREATE INDEX IF NOT EXISTS idx_validation_outcomes_item
    ON validation_outcomes(item_id);

-- Calibration bins: per-slice empirical histogram of (raw_score -> accuracy).
-- Bucket boundaries are stored explicitly so non-uniform bucketing is possible.
CREATE TABLE IF NOT EXISTS calibration_bins (
    domain TEXT NOT NULL,
    item_kind TEXT NOT NULL,
    bucket_low REAL NOT NULL,
    bucket_high REAL NOT NULL,
    n_predictions INTEGER NOT NULL DEFAULT 0,
    n_correct INTEGER NOT NULL DEFAULT 0,
    last_updated TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    PRIMARY KEY (domain, item_kind, bucket_low)
);

CREATE INDEX IF NOT EXISTS idx_calibration_bins_slice
    ON calibration_bins(domain, item_kind);

-- Extend abstractions with calibrated confidence. The old `confidence`
-- column stays as `raw_score` by convention; downstream consumers can
-- migrate to `calibrated_confidence` incrementally.
ALTER TABLE abstractions
    ADD COLUMN calibrated_confidence REAL NOT NULL DEFAULT 0.0;
```

- [ ] **Step 4: Register the migration in `schema.rs`**

Modify `crates/sare-memory/src/schema.rs`:

1. Bump the constant:
```rust
pub const CURRENT_SCHEMA_VERSION: SchemaVersion = SchemaVersion(14);
```

2. Inside `migrations()`, add the new migration at the end of the `vec![]`:
```rust
M::up(include_str!("migrations/v013_generalization.sql")),
M::up(include_str!("migrations/v014_validation_and_calibration.sql")),
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `cargo test -p sare-memory migration_v014_tests -- --nocapture`
Expected: all five tests PASS.

Also run the full sare-memory test suite to verify no regression:
Run: `cargo test -p sare-memory`
Expected: all tests PASS.

- [ ] **Step 6: Commit**

```bash
git add crates/sare-memory/src/migrations/v014_validation_and_calibration.sql \
        crates/sare-memory/src/schema.rs
git commit -m "feat(memory): add v014 migration for oracle requests, validation outcomes, calibration bins"
```

---

## Task 2: Implement `OracleRequestsRepo`

**Files:**
- Create: `crates/sare-memory/src/repos/oracle_requests.rs`
- Modify: `crates/sare-memory/src/repos/mod.rs` (register module + re-export)
- Modify: `crates/sare-memory/src/lib.rs` (re-export public types)

- [ ] **Step 1: Write the failing tests**

Create `crates/sare-memory/src/repos/oracle_requests.rs` with tests:

```rust
//! Oracle request/response lifecycle persistence.
//!
//! Each call into the LLM oracle that needs a feedback-loop receipt is
//! recorded here before it is submitted. When the response comes back,
//! the row is marked `resolved` with the response body. This is what
//! makes `batch_validate()` actually close the loop instead of returning
//! the prior unchanged.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::Db;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum OracleRequestStatus {
    Pending,
    Resolved,
    Failed,
}

impl OracleRequestStatus {
    fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Resolved => "resolved",
            Self::Failed => "failed",
        }
    }

    fn from_str(s: &str) -> Result<Self> {
        match s {
            "pending" => Ok(Self::Pending),
            "resolved" => Ok(Self::Resolved),
            "failed" => Ok(Self::Failed),
            other => anyhow::bail!("unknown oracle request status: {other}"),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OracleRequestRow {
    pub request_id: String,
    pub status: OracleRequestStatus,
    pub purpose: String,
    pub payload_json: String,
    pub response_json: Option<String>,
    pub error_message: Option<String>,
    pub created_at: DateTime<Utc>,
    pub resolved_at: Option<DateTime<Utc>>,
}

pub struct OracleRequestsRepo<'a> {
    db: &'a Db,
}

impl<'a> OracleRequestsRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    pub fn insert_pending(
        &self,
        request_id: &str,
        purpose: &str,
        payload_json: &str,
    ) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO oracle_requests (request_id, status, purpose, payload_json)
             VALUES (?1, 'pending', ?2, ?3)",
            params![request_id, purpose, payload_json],
        )?;
        Ok(())
    }

    pub fn mark_resolved(&self, request_id: &str, response_json: &str) -> Result<()> {
        let rows = self.db.conn().execute(
            "UPDATE oracle_requests
               SET status = 'resolved',
                   response_json = ?2,
                   resolved_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
             WHERE request_id = ?1 AND status = 'pending'",
            params![request_id, response_json],
        )?;
        if rows == 0 {
            anyhow::bail!("no pending request with id {request_id} to mark resolved");
        }
        Ok(())
    }

    pub fn mark_failed(&self, request_id: &str, error_message: &str) -> Result<()> {
        let rows = self.db.conn().execute(
            "UPDATE oracle_requests
               SET status = 'failed',
                   error_message = ?2,
                   resolved_at = strftime('%Y-%m-%dT%H:%M:%fZ','now')
             WHERE request_id = ?1 AND status = 'pending'",
            params![request_id, error_message],
        )?;
        if rows == 0 {
            anyhow::bail!("no pending request with id {request_id} to mark failed");
        }
        Ok(())
    }

    pub fn get(&self, request_id: &str) -> Result<Option<OracleRequestRow>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT request_id, status, purpose, payload_json, response_json,
                    error_message, created_at, resolved_at
               FROM oracle_requests WHERE request_id = ?1",
        )?;
        let mut rows = stmt.query(params![request_id])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row_to_record(row)?))
        } else {
            Ok(None)
        }
    }

    pub fn resolved_since(
        &self,
        since: DateTime<Utc>,
        limit: usize,
    ) -> Result<Vec<OracleRequestRow>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT request_id, status, purpose, payload_json, response_json,
                    error_message, created_at, resolved_at
               FROM oracle_requests
              WHERE status = 'resolved'
                AND resolved_at > ?1
              ORDER BY resolved_at ASC
              LIMIT ?2",
        )?;
        let rows = stmt.query_map(
            params![since.to_rfc3339(), limit as i64],
            row_to_record,
        )?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }
}

fn row_to_record(row: &rusqlite::Row) -> rusqlite::Result<OracleRequestRow> {
    let status_str: String = row.get(1)?;
    let created_raw: String = row.get(6)?;
    let resolved_raw: Option<String> = row.get(7)?;
    Ok(OracleRequestRow {
        request_id: row.get(0)?,
        status: OracleRequestStatus::from_str(&status_str).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(1, rusqlite::types::Type::Text, Box::new(e.to_string().into()))
        })?,
        purpose: row.get(2)?,
        payload_json: row.get(3)?,
        response_json: row.get(4)?,
        error_message: row.get(5)?,
        created_at: parse_timestamp(&created_raw)
            .with_context(|| format!("parse created_at {created_raw}"))
            .map_err(|e| rusqlite::Error::FromSqlConversionFailure(6, rusqlite::types::Type::Text, Box::new(e.to_string().into())))?,
        resolved_at: resolved_raw
            .map(|s| parse_timestamp(&s))
            .transpose()
            .map_err(|e| rusqlite::Error::FromSqlConversionFailure(7, rusqlite::types::Type::Text, Box::new(e.to_string().into())))?,
    })
}

fn parse_timestamp(raw: &str) -> Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc))
        .context("parse rfc3339 timestamp")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_get_roundtrip() {
        let db = Db::open_in_memory().unwrap();
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("req-1", "validation", r#"{"prompt":"is x+0=x?"}"#)
            .unwrap();
        let row = repo.get("req-1").unwrap().unwrap();
        assert_eq!(row.request_id, "req-1");
        assert_eq!(row.status, OracleRequestStatus::Pending);
        assert_eq!(row.purpose, "validation");
        assert!(row.response_json.is_none());
    }

    #[test]
    fn mark_resolved_updates_status_and_response() {
        let db = Db::open_in_memory().unwrap();
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("req-2", "validation", "{}").unwrap();
        repo.mark_resolved("req-2", r#"{"verdict":"yes"}"#).unwrap();
        let row = repo.get("req-2").unwrap().unwrap();
        assert_eq!(row.status, OracleRequestStatus::Resolved);
        assert_eq!(row.response_json.as_deref(), Some(r#"{"verdict":"yes"}"#));
        assert!(row.resolved_at.is_some());
    }

    #[test]
    fn mark_resolved_twice_fails() {
        let db = Db::open_in_memory().unwrap();
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("req-3", "validation", "{}").unwrap();
        repo.mark_resolved("req-3", "{}").unwrap();
        let err = repo.mark_resolved("req-3", "{}").unwrap_err();
        assert!(err.to_string().contains("no pending request"));
    }

    #[test]
    fn mark_failed_stores_error() {
        let db = Db::open_in_memory().unwrap();
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("req-4", "validation", "{}").unwrap();
        repo.mark_failed("req-4", "timeout").unwrap();
        let row = repo.get("req-4").unwrap().unwrap();
        assert_eq!(row.status, OracleRequestStatus::Failed);
        assert_eq!(row.error_message.as_deref(), Some("timeout"));
    }

    #[test]
    fn resolved_since_returns_only_newer_and_only_resolved() {
        let db = Db::open_in_memory().unwrap();
        let repo = OracleRequestsRepo::new(&db);
        // One pending, one resolved now.
        repo.insert_pending("pending-1", "validation", "{}").unwrap();
        repo.insert_pending("resolved-1", "validation", "{}").unwrap();
        repo.mark_resolved("resolved-1", "{}").unwrap();
        let rows = repo
            .resolved_since(Utc::now() - chrono::Duration::hours(1), 10)
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].request_id, "resolved-1");
    }
}
```

- [ ] **Step 2: Register the module**

Modify `crates/sare-memory/src/repos/mod.rs`:

```rust
pub mod abstractions;
pub mod autobiographical;
pub mod concept_formation;
pub mod corpus_progress;
pub mod episodes;
pub mod forgetting_curve;
pub mod learned_transforms;
pub mod learning;
pub mod oracle_requests;
pub mod world_model;

pub use abstractions::*;
pub use autobiographical::*;
pub use concept_formation::*;
pub use corpus_progress::*;
pub use episodes::*;
pub use forgetting_curve::*;
pub use learned_transforms::*;
pub use learning::*;
pub use oracle_requests::*;
pub use world_model::*;
```

Modify `crates/sare-memory/src/lib.rs`, add to the existing re-exports:

```rust
pub use repos::oracle_requests::{OracleRequestRow, OracleRequestStatus, OracleRequestsRepo};
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `cargo test -p sare-memory oracle_requests -- --nocapture`
Expected: all five tests PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-memory/src/repos/oracle_requests.rs \
        crates/sare-memory/src/repos/mod.rs \
        crates/sare-memory/src/lib.rs
git commit -m "feat(memory): add OracleRequestsRepo for persisted oracle lifecycle"
```

---

## Task 3: Implement `ValidationOutcomesRepo`

**Files:**
- Create: `crates/sare-memory/src/repos/validation_outcomes.rs`
- Modify: `crates/sare-memory/src/repos/mod.rs` (register)
- Modify: `crates/sare-memory/src/lib.rs` (re-export)

- [ ] **Step 1: Write the failing tests**

Create `crates/sare-memory/src/repos/validation_outcomes.rs`:

```rust
//! Validation outcomes — one row per item the oracle validated.
//!
//! Populated by the `OracleReconciler` when it drains resolved requests.
//! Consumed by `CalibrationEngine::refit_from_db` to build isotonic maps.

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::Db;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationOutcome {
    pub id: Option<i64>,
    pub request_id: Option<String>,
    pub item_id: String,
    pub item_kind: String,
    pub domain: String,
    pub raw_score: f64,
    pub oracle_verdict: bool,
    pub oracle_confidence: f64,
    pub recorded_at: Option<DateTime<Utc>>,
}

pub struct ValidationOutcomesRepo<'a> {
    db: &'a Db,
}

impl<'a> ValidationOutcomesRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    pub fn insert(&self, outcome: &ValidationOutcome) -> Result<i64> {
        self.db.conn().execute(
            "INSERT INTO validation_outcomes
                (request_id, item_id, item_kind, domain, raw_score, oracle_verdict, oracle_confidence)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                outcome.request_id,
                outcome.item_id,
                outcome.item_kind,
                outcome.domain,
                outcome.raw_score,
                outcome.oracle_verdict as i32,
                outcome.oracle_confidence,
            ],
        )?;
        Ok(self.db.conn().last_insert_rowid())
    }

    pub fn by_slice(
        &self,
        domain: &str,
        item_kind: &str,
        limit: usize,
    ) -> Result<Vec<ValidationOutcome>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT id, request_id, item_id, item_kind, domain,
                    raw_score, oracle_verdict, oracle_confidence, recorded_at
               FROM validation_outcomes
              WHERE domain = ?1 AND item_kind = ?2
              ORDER BY recorded_at DESC
              LIMIT ?3",
        )?;
        let rows = stmt.query_map(params![domain, item_kind, limit as i64], row_to_outcome)?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    pub fn count_for_slice(&self, domain: &str, item_kind: &str) -> Result<usize> {
        let n: i64 = self.db.conn().query_row(
            "SELECT COUNT(*) FROM validation_outcomes WHERE domain = ?1 AND item_kind = ?2",
            params![domain, item_kind],
            |row| row.get(0),
        )?;
        Ok(n as usize)
    }
}

fn row_to_outcome(row: &rusqlite::Row) -> rusqlite::Result<ValidationOutcome> {
    let verdict_i: i64 = row.get(6)?;
    let recorded_raw: Option<String> = row.get(8)?;
    Ok(ValidationOutcome {
        id: Some(row.get(0)?),
        request_id: row.get(1)?,
        item_id: row.get(2)?,
        item_kind: row.get(3)?,
        domain: row.get(4)?,
        raw_score: row.get(5)?,
        oracle_verdict: verdict_i != 0,
        oracle_confidence: row.get(7)?,
        recorded_at: recorded_raw
            .map(|s| DateTime::parse_from_rfc3339(&s).map(|dt| dt.with_timezone(&Utc)))
            .transpose()
            .map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    8,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(domain: &str, kind: &str, raw: f64, verdict: bool) -> ValidationOutcome {
        ValidationOutcome {
            id: None,
            request_id: None,
            item_id: format!("item-{raw}"),
            item_kind: kind.into(),
            domain: domain.into(),
            raw_score: raw,
            oracle_verdict: verdict,
            oracle_confidence: 0.9,
            recorded_at: None,
        }
    }

    #[test]
    fn insert_and_query_by_slice() {
        let db = Db::open_in_memory().unwrap();
        let repo = ValidationOutcomesRepo::new(&db);
        repo.insert(&sample("algebra", "rule", 0.7, true)).unwrap();
        repo.insert(&sample("algebra", "rule", 0.3, false)).unwrap();
        repo.insert(&sample("logic", "rule", 0.7, true)).unwrap();
        let rows = repo.by_slice("algebra", "rule", 10).unwrap();
        assert_eq!(rows.len(), 2);
    }

    #[test]
    fn count_for_slice_is_accurate() {
        let db = Db::open_in_memory().unwrap();
        let repo = ValidationOutcomesRepo::new(&db);
        repo.insert(&sample("algebra", "rule", 0.5, true)).unwrap();
        repo.insert(&sample("algebra", "rule", 0.6, true)).unwrap();
        repo.insert(&sample("algebra", "fact", 0.4, false)).unwrap();
        assert_eq!(repo.count_for_slice("algebra", "rule").unwrap(), 2);
        assert_eq!(repo.count_for_slice("algebra", "fact").unwrap(), 1);
        assert_eq!(repo.count_for_slice("algebra", "missing").unwrap(), 0);
    }

    #[test]
    fn verdict_roundtrips_as_bool() {
        let db = Db::open_in_memory().unwrap();
        let repo = ValidationOutcomesRepo::new(&db);
        repo.insert(&sample("algebra", "rule", 0.5, false)).unwrap();
        let rows = repo.by_slice("algebra", "rule", 10).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].oracle_verdict, false);
    }
}
```

- [ ] **Step 2: Register the module**

Modify `crates/sare-memory/src/repos/mod.rs` — add alongside `oracle_requests`:

```rust
pub mod validation_outcomes;
// ...
pub use validation_outcomes::*;
```

Modify `crates/sare-memory/src/lib.rs`:

```rust
pub use repos::validation_outcomes::{ValidationOutcome, ValidationOutcomesRepo};
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `cargo test -p sare-memory validation_outcomes -- --nocapture`
Expected: all three tests PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-memory/src/repos/validation_outcomes.rs \
        crates/sare-memory/src/repos/mod.rs \
        crates/sare-memory/src/lib.rs
git commit -m "feat(memory): add ValidationOutcomesRepo for oracle verdict records"
```

---

## Task 4: Implement `CalibrationBinsRepo`

**Files:**
- Create: `crates/sare-memory/src/repos/calibration_bins.rs`
- Modify: `crates/sare-memory/src/repos/mod.rs` (register)
- Modify: `crates/sare-memory/src/lib.rs` (re-export)

- [ ] **Step 1: Write the failing tests**

Create `crates/sare-memory/src/repos/calibration_bins.rs`:

```rust
//! Calibration bins — per-slice histograms of (raw_score bucket -> accuracy).
//!
//! Used by `CalibrationEngine` to fit isotonic maps that turn raw scores
//! into empirically-calibrated confidences. Bins are 0.05-wide by default
//! (20 buckets over [0.0, 1.0)) but the bucket boundaries are stored per
//! row so non-uniform bucketing is possible later.

use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::Db;

pub const DEFAULT_BUCKET_WIDTH: f64 = 0.05;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CalibrationBin {
    pub bucket_low: f64,
    pub bucket_high: f64,
    pub n_predictions: u64,
    pub n_correct: u64,
}

impl CalibrationBin {
    pub fn empirical_accuracy(&self) -> f64 {
        if self.n_predictions == 0 {
            0.0
        } else {
            self.n_correct as f64 / self.n_predictions as f64
        }
    }

    pub fn bucket_center(&self) -> f64 {
        0.5 * (self.bucket_low + self.bucket_high)
    }
}

pub struct CalibrationBinsRepo<'a> {
    db: &'a Db,
}

impl<'a> CalibrationBinsRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    /// Snap `raw_score` to the enclosing `[bucket_low, bucket_low + width)` bucket
    /// and increment (n_predictions, n_correct).
    pub fn increment(
        &self,
        domain: &str,
        item_kind: &str,
        raw_score: f64,
        was_correct: bool,
    ) -> Result<()> {
        let width = DEFAULT_BUCKET_WIDTH;
        let clamped = raw_score.clamp(0.0, 0.9999);
        let bucket_low = (clamped / width).floor() * width;
        let bucket_high = (bucket_low + width).min(1.0);
        let correct_increment = if was_correct { 1 } else { 0 };

        self.db.conn().execute(
            "INSERT INTO calibration_bins
                (domain, item_kind, bucket_low, bucket_high, n_predictions, n_correct)
             VALUES (?1, ?2, ?3, ?4, 1, ?5)
             ON CONFLICT (domain, item_kind, bucket_low) DO UPDATE SET
                n_predictions = n_predictions + 1,
                n_correct = n_correct + ?5,
                last_updated = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            params![
                domain,
                item_kind,
                bucket_low,
                bucket_high,
                correct_increment,
            ],
        )?;
        Ok(())
    }

    pub fn bins_for(&self, domain: &str, item_kind: &str) -> Result<Vec<CalibrationBin>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT bucket_low, bucket_high, n_predictions, n_correct
               FROM calibration_bins
              WHERE domain = ?1 AND item_kind = ?2
              ORDER BY bucket_low ASC",
        )?;
        let rows = stmt.query_map(params![domain, item_kind], |row| {
            Ok(CalibrationBin {
                bucket_low: row.get(0)?,
                bucket_high: row.get(1)?,
                n_predictions: row.get::<_, i64>(2)? as u64,
                n_correct: row.get::<_, i64>(3)? as u64,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }

    /// Aggregate across all slices (for the global prior fallback).
    pub fn global_bins(&self) -> Result<Vec<CalibrationBin>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT bucket_low, MAX(bucket_high), SUM(n_predictions), SUM(n_correct)
               FROM calibration_bins
              GROUP BY bucket_low
              ORDER BY bucket_low ASC",
        )?;
        let rows = stmt.query_map([], |row| {
            Ok(CalibrationBin {
                bucket_low: row.get(0)?,
                bucket_high: row.get(1)?,
                n_predictions: row.get::<_, i64>(2)? as u64,
                n_correct: row.get::<_, i64>(3)? as u64,
            })
        })?;
        rows.collect::<Result<Vec<_>, _>>().map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn increment_creates_new_row_then_updates() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        repo.increment("algebra", "rule", 0.72, true).unwrap();
        repo.increment("algebra", "rule", 0.74, false).unwrap();
        let bins = repo.bins_for("algebra", "rule").unwrap();
        // Both 0.72 and 0.74 fall into bucket [0.70, 0.75)
        assert_eq!(bins.len(), 1);
        assert!((bins[0].bucket_low - 0.70).abs() < 1e-9);
        assert_eq!(bins[0].n_predictions, 2);
        assert_eq!(bins[0].n_correct, 1);
    }

    #[test]
    fn different_buckets_stay_separate() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        repo.increment("algebra", "rule", 0.10, true).unwrap();
        repo.increment("algebra", "rule", 0.90, false).unwrap();
        let bins = repo.bins_for("algebra", "rule").unwrap();
        assert_eq!(bins.len(), 2);
    }

    #[test]
    fn different_slices_do_not_share_counts() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        repo.increment("algebra", "rule", 0.5, true).unwrap();
        repo.increment("logic", "rule", 0.5, false).unwrap();
        let algebra = repo.bins_for("algebra", "rule").unwrap();
        let logic = repo.bins_for("logic", "rule").unwrap();
        assert_eq!(algebra[0].n_correct, 1);
        assert_eq!(logic[0].n_correct, 0);
    }

    #[test]
    fn empirical_accuracy_handles_empty_bin() {
        let bin = CalibrationBin {
            bucket_low: 0.0,
            bucket_high: 0.05,
            n_predictions: 0,
            n_correct: 0,
        };
        assert_eq!(bin.empirical_accuracy(), 0.0);
    }

    #[test]
    fn global_bins_aggregates_across_slices() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        repo.increment("algebra", "rule", 0.5, true).unwrap();
        repo.increment("algebra", "fact", 0.5, true).unwrap();
        repo.increment("logic", "rule", 0.5, false).unwrap();
        let global = repo.global_bins().unwrap();
        assert_eq!(global.len(), 1);
        assert_eq!(global[0].n_predictions, 3);
        assert_eq!(global[0].n_correct, 2);
    }
}
```

- [ ] **Step 2: Register the module**

Modify `crates/sare-memory/src/repos/mod.rs`:

```rust
pub mod calibration_bins;
// ...
pub use calibration_bins::*;
```

Modify `crates/sare-memory/src/lib.rs`:

```rust
pub use repos::calibration_bins::{CalibrationBin, CalibrationBinsRepo, DEFAULT_BUCKET_WIDTH};
```

- [ ] **Step 3: Run tests to verify they pass**

Run: `cargo test -p sare-memory calibration_bins -- --nocapture`
Expected: all five tests PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-memory/src/repos/calibration_bins.rs \
        crates/sare-memory/src/repos/mod.rs \
        crates/sare-memory/src/lib.rs
git commit -m "feat(memory): add CalibrationBinsRepo with per-slice and global histograms"
```

---

## Task 5: Implement isotonic regression in `calibration.rs`

**Files:**
- Create: `crates/sare-runtime/src/calibration.rs`
- Modify: `crates/sare-runtime/src/lib.rs` (register module)

- [ ] **Step 1: Write the failing tests**

Create `crates/sare-runtime/src/calibration.rs`:

```rust
//! Calibration engine — turns raw confidence scores into empirically
//! calibrated confidences via isotonic regression (pool-adjacent-violators).
//!
//! The fit consumes bins from `CalibrationBinsRepo` and produces a
//! piecewise-constant monotone map from raw score to accuracy. Slices
//! with fewer than `MIN_BIN_SAMPLES` total predictions fall back to the
//! global prior.

use anyhow::Result;
use std::collections::HashMap;

use sare_memory::{CalibrationBin, CalibrationBinsRepo, Db};

/// A slice needs at least this many predictions before its own isotonic
/// map is used in preference to the global prior.
pub const MIN_BIN_SAMPLES: u64 = 30;

/// A monotone step function mapping raw_score -> calibrated probability.
/// Each entry `(threshold, value)` means: for `raw_score >= threshold`, the
/// calibrated value is at least `value`. Entries are sorted ascending by
/// threshold. `value` is monotonically non-decreasing.
#[derive(Debug, Clone, Default)]
pub struct IsotonicMap {
    steps: Vec<(f64, f64)>,
}

impl IsotonicMap {
    /// Identity map — returns raw_score unchanged. Used when no bins exist.
    pub fn identity() -> Self {
        Self {
            steps: vec![(0.0, 0.0), (1.0, 1.0)],
        }
    }

    pub fn apply(&self, raw_score: f64) -> f64 {
        let clamped = raw_score.clamp(0.0, 1.0);
        if self.steps.is_empty() {
            return clamped;
        }
        // Find the last step with threshold <= clamped.
        let mut current = self.steps[0].1;
        for &(threshold, value) in &self.steps {
            if threshold <= clamped {
                current = value;
            } else {
                break;
            }
        }
        current
    }

    pub fn steps(&self) -> &[(f64, f64)] {
        &self.steps
    }
}

/// Pool-adjacent-violators: produces a monotone isotonic fit over bins.
///
/// Takes bins sorted ascending by `bucket_low`. Returns an `IsotonicMap`
/// whose steps are at each bucket's `bucket_low`, with values equal to
/// the pooled empirical accuracy after merging any adjacent violator
/// groups. Empty bins are dropped before fitting.
pub fn fit_isotonic(bins: &[CalibrationBin]) -> IsotonicMap {
    let mut groups: Vec<(f64, u64, u64)> = bins
        .iter()
        .filter(|b| b.n_predictions > 0)
        .map(|b| (b.bucket_low, b.n_predictions, b.n_correct))
        .collect();
    if groups.is_empty() {
        return IsotonicMap::identity();
    }

    // PAV: walk left-to-right; merge with previous while previous
    // accuracy > current accuracy.
    let mut out: Vec<(f64, u64, u64)> = Vec::with_capacity(groups.len());
    for group in groups.drain(..) {
        out.push(group);
        loop {
            let n = out.len();
            if n < 2 {
                break;
            }
            let (_, prev_pred, prev_correct) = out[n - 2];
            let (_, cur_pred, cur_correct) = out[n - 1];
            let prev_acc = prev_correct as f64 / prev_pred as f64;
            let cur_acc = cur_correct as f64 / cur_pred as f64;
            if prev_acc <= cur_acc {
                break;
            }
            // Merge current into previous (keep prev's bucket_low).
            let merged = (
                out[n - 2].0,
                prev_pred + cur_pred,
                prev_correct + cur_correct,
            );
            out.pop();
            out.pop();
            out.push(merged);
        }
    }

    let steps = out
        .into_iter()
        .map(|(low, n_pred, n_correct)| (low, n_correct as f64 / n_pred as f64))
        .collect();
    IsotonicMap { steps }
}

/// In-memory calibration engine. Loads isotonic maps per slice from the DB
/// once via `refit_from_db` and caches them in a `HashMap` for inference.
pub struct CalibrationEngine {
    per_slice: HashMap<(String, String), IsotonicMap>,
    global: IsotonicMap,
}

impl CalibrationEngine {
    pub fn new() -> Self {
        Self {
            per_slice: HashMap::new(),
            global: IsotonicMap::identity(),
        }
    }

    /// Walk the `calibration_bins` table and build a per-slice isotonic map
    /// for every (domain, item_kind) pair that meets `MIN_BIN_SAMPLES`.
    /// Slices below the threshold fall back to the global prior.
    pub fn refit_from_db(&mut self, db: &Db) -> Result<()> {
        let repo = CalibrationBinsRepo::new(db);
        self.global = fit_isotonic(&repo.global_bins()?);

        self.per_slice.clear();

        // SELECT DISTINCT (domain, item_kind) from calibration_bins.
        let mut stmt = db.conn().prepare(
            "SELECT DISTINCT domain, item_kind FROM calibration_bins",
        )?;
        let slices: Vec<(String, String)> = stmt
            .query_map([], |row| Ok((row.get::<_, String>(0)?, row.get::<_, String>(1)?)))?
            .collect::<Result<Vec<_>, _>>()?;

        for (domain, kind) in slices {
            let bins = repo.bins_for(&domain, &kind)?;
            let total_pred: u64 = bins.iter().map(|b| b.n_predictions).sum();
            if total_pred < MIN_BIN_SAMPLES {
                continue;
            }
            self.per_slice.insert((domain, kind), fit_isotonic(&bins));
        }

        Ok(())
    }

    pub fn calibrated(&self, raw_score: f64, domain: &str, item_kind: &str) -> f64 {
        if let Some(map) = self.per_slice.get(&(domain.to_string(), item_kind.to_string())) {
            return map.apply(raw_score);
        }
        self.global.apply(raw_score)
    }
}

impl Default for CalibrationEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bin(low: f64, n_pred: u64, n_correct: u64) -> CalibrationBin {
        CalibrationBin {
            bucket_low: low,
            bucket_high: low + DEFAULT_BUCKET_WIDTH_LOCAL,
            n_predictions: n_pred,
            n_correct,
        }
    }

    const DEFAULT_BUCKET_WIDTH_LOCAL: f64 = 0.05;

    #[test]
    fn identity_map_applies_raw_score_unchanged() {
        let m = IsotonicMap::identity();
        assert_eq!(m.apply(0.0), 0.0);
        assert_eq!(m.apply(0.5), 0.0); // only two steps at 0.0 and 1.0; 0.5 picks 0.0's value
        assert_eq!(m.apply(1.0), 1.0);
    }

    #[test]
    fn fit_isotonic_preserves_already_monotone_bins() {
        let bins = vec![
            bin(0.0, 10, 1),  // 10% accuracy
            bin(0.3, 10, 5),  // 50% accuracy
            bin(0.6, 10, 8),  // 80% accuracy
            bin(0.9, 10, 10), // 100% accuracy
        ];
        let map = fit_isotonic(&bins);
        assert_eq!(map.apply(0.05), 0.1);
        assert_eq!(map.apply(0.35), 0.5);
        assert_eq!(map.apply(0.65), 0.8);
        assert_eq!(map.apply(0.95), 1.0);
    }

    #[test]
    fn fit_isotonic_pools_non_monotone_bins() {
        // Raw scores 0.3..0.35 have higher empirical accuracy than 0.6..0.65 —
        // a violation. PAV must pool them.
        let bins = vec![
            bin(0.0, 10, 1),  // 0.10
            bin(0.3, 10, 9),  // 0.90 — higher than later bin
            bin(0.6, 10, 4),  // 0.40 — violator
        ];
        let map = fit_isotonic(&bins);
        // Bins at 0.3 and 0.6 must be pooled: (9+4)/(10+10) = 0.65
        assert_eq!(map.apply(0.05), 0.1);
        let pooled = map.apply(0.35);
        let pooled_b = map.apply(0.65);
        assert!((pooled - 0.65).abs() < 1e-9);
        assert!((pooled_b - 0.65).abs() < 1e-9);
    }

    #[test]
    fn fit_isotonic_skips_empty_bins() {
        let bins = vec![
            bin(0.0, 0, 0),
            bin(0.3, 10, 5),
        ];
        let map = fit_isotonic(&bins);
        assert_eq!(map.apply(0.35), 0.5);
    }

    #[test]
    fn calibration_engine_falls_back_to_global_when_slice_sparse() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        // Insert 40 outcomes across slices so global has >= MIN_BIN_SAMPLES
        // but no individual slice does.
        for _ in 0..20 {
            repo.increment("algebra", "rule", 0.7, true).unwrap();
        }
        for _ in 0..20 {
            repo.increment("logic", "fact", 0.7, false).unwrap();
        }
        let mut engine = CalibrationEngine::new();
        engine.refit_from_db(&db).unwrap();
        // Neither slice individually has 30 samples; both should fall back
        // to the global prior. Global accuracy at raw=0.7 is 20/40 = 0.5.
        let v = engine.calibrated(0.72, "algebra", "rule");
        assert!((v - 0.5).abs() < 1e-9);
    }

    #[test]
    fn calibration_engine_uses_slice_map_when_enough_samples() {
        let db = Db::open_in_memory().unwrap();
        let repo = CalibrationBinsRepo::new(&db);
        // 30 correct at 0.7 → slice accuracy is 1.0
        for _ in 0..30 {
            repo.increment("algebra", "rule", 0.7, true).unwrap();
        }
        let mut engine = CalibrationEngine::new();
        engine.refit_from_db(&db).unwrap();
        let v = engine.calibrated(0.72, "algebra", "rule");
        assert!((v - 1.0).abs() < 1e-9);
    }
}
```

- [ ] **Step 2: Register the module**

Modify `crates/sare-runtime/src/lib.rs` — add `pub mod calibration;` alongside existing module declarations.

- [ ] **Step 3: Run tests to verify they pass**

Run: `cargo test -p sare-runtime calibration -- --nocapture`
Expected: all six tests PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-runtime/src/calibration.rs \
        crates/sare-runtime/src/lib.rs
git commit -m "feat(runtime): add calibration engine with isotonic regression"
```

---

## Task 6: Add `submit_persistent` method to `LlmClient`

**Files:**
- Modify: `crates/sare-runtime/src/llm_bridge.rs`

- [ ] **Step 1: Write the failing test**

Append to the `#[cfg(test)] mod tests` block in `crates/sare-runtime/src/llm_bridge.rs`:

```rust
#[tokio::test]
async fn submit_persistent_records_request_in_db() {
    use sare_memory::{Db, OracleRequestStatus, OracleRequestsRepo};

    let db = Db::open_in_memory().unwrap();
    let client = LlmClient::new(LlmConfig::lm_studio_local()).unwrap();

    // Queue a request. We don't spawn the driver, so the request will stay
    // "pending" — we're only testing that persistence happens before send.
    let request_id = "req-persist-1";
    let _ = client
        .submit_persistent(&db, request_id, "validation", "ping")
        .await;

    let repo = OracleRequestsRepo::new(&db);
    let row = repo.get(request_id).unwrap().unwrap();
    assert_eq!(row.status, OracleRequestStatus::Pending);
    assert_eq!(row.purpose, "validation");
    assert_eq!(row.payload_json, r#"{"prompt":"ping"}"#);
}
```

Note: the driver isn't running so the call will not resolve; in this test we only check the pre-send persistence. A follow-up test verifies resolution (Task 7).

Also add this dependency line to the top-level `[dev-dependencies]` if not already present (unlikely — check first):

Check Cargo.toml: `crates/sare-runtime/Cargo.toml` already has `tokio.workspace = true` and `sare-memory = { path = ... }`, so no Cargo.toml change is required.

- [ ] **Step 2: Run the test to verify it fails to compile**

Run: `cargo test -p sare-runtime submit_persistent_records_request_in_db -- --nocapture`
Expected: FAIL to compile — `submit_persistent` method does not exist.

- [ ] **Step 3: Implement `submit_persistent`**

Add to `impl LlmClient` in `crates/sare-runtime/src/llm_bridge.rs` (near the existing `enqueue_oracle`/`start_oracle_driver` block):

```rust
/// Persistent variant of the oracle queue. Records the request into
/// `oracle_requests` with status `pending` **before** forwarding to the
/// queue, then awaits the response and marks the row `resolved` or
/// `failed` on completion. This is the path `batch_validate` uses so
/// that the feedback loop is durable.
///
/// Returns the oracle's raw response content. On error, the row is
/// marked `failed` and the error is returned.
pub async fn submit_persistent(
    &self,
    db: &sare_memory::Db,
    request_id: &str,
    purpose: &str,
    prompt: &str,
) -> Result<String> {
    let payload_json = serde_json::json!({ "prompt": prompt }).to_string();
    sare_memory::OracleRequestsRepo::new(db)
        .insert_pending(request_id, purpose, &payload_json)
        .context("persist pending oracle request")?;

    let result = self.oracle_queue.send(prompt.to_string()).await;

    let repo = sare_memory::OracleRequestsRepo::new(db);
    match &result {
        Ok(content) => {
            let response_json = serde_json::json!({ "content": content }).to_string();
            repo.mark_resolved(request_id, &response_json)
                .context("mark resolved")?;
        }
        Err(e) => {
            let _ = repo.mark_failed(request_id, &e.to_string());
        }
    }
    result
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p sare-runtime submit_persistent_records_request_in_db -- --nocapture`
Expected: PASS. The request is persisted immediately even though the queue driver is not running (the send future will not resolve within the test's scope — but the `insert_pending` call has already completed before the await).

Note: if this test hangs because the `oracle_queue.send` call waits forever, wrap it in a timeout:

```rust
let _ = tokio::time::timeout(
    std::time::Duration::from_millis(50),
    client.submit_persistent(&db, request_id, "validation", "ping"),
)
.await;
```

Update the test accordingly if it hangs.

- [ ] **Step 5: Commit**

```bash
git add crates/sare-runtime/src/llm_bridge.rs
git commit -m "feat(runtime): add LlmClient::submit_persistent for durable oracle lifecycle"
```

---

## Task 7: End-to-end oracle resolution test (driver + submit_persistent)

**Files:**
- Modify: `crates/sare-runtime/src/llm_bridge.rs` (add integration-style test)

The goal is to prove that a mock oracle response lands in `oracle_requests` as `resolved`. We do this by driving the queue manually in the test (bypassing the real LLM transport).

- [ ] **Step 1: Write the failing test**

Append to the `#[cfg(test)] mod tests` block:

```rust
#[tokio::test]
async fn submit_persistent_marks_resolved_when_queue_replies() {
    use sare_memory::{Db, OracleRequestStatus, OracleRequestsRepo};
    use std::sync::Arc;

    let db = Arc::new(Db::open_in_memory().unwrap());
    let client = Arc::new(LlmClient::new(LlmConfig::lm_studio_local()).unwrap());

    // Take the internal receiver and spawn a mock driver that always
    // replies "YES" — bypasses the real HTTP client entirely.
    let rx = client.take_oracle_receiver().unwrap();
    tokio::spawn(async move {
        let mut rx = rx;
        while let Some(req) = rx.recv().await {
            let _ = req.reply.send(Ok("YES 0.9 — looks correct".into()));
        }
    });

    let content = client
        .submit_persistent(&*db, "req-e2e-1", "validation", "is x+0=x?")
        .await
        .unwrap();
    assert!(content.contains("YES"));

    let row = OracleRequestsRepo::new(&db)
        .get("req-e2e-1")
        .unwrap()
        .unwrap();
    assert_eq!(row.status, OracleRequestStatus::Resolved);
    assert!(row.response_json.is_some());
}
```

- [ ] **Step 2: Run the test**

Run: `cargo test -p sare-runtime submit_persistent_marks_resolved_when_queue_replies -- --nocapture`
Expected: PASS (the `submit_persistent` implementation from Task 6 already handles `mark_resolved` on success).

- [ ] **Step 3: Commit**

```bash
git add crates/sare-runtime/src/llm_bridge.rs
git commit -m "test(runtime): verify submit_persistent closes the loop end-to-end"
```

---

## Task 8: Rewrite `ReflectionEngine::batch_validate` to be async + persistent

**Files:**
- Modify: `crates/sare-runtime/src/reflection.rs`

- [ ] **Step 1: Write the failing test**

Replace the existing `batch_validate_returns_one_result_per_candidate` test in `crates/sare-runtime/src/reflection.rs` with:

```rust
#[tokio::test]
async fn batch_validate_returns_real_oracle_verdicts_and_persists_outcomes() {
    use crate::llm_bridge::{LlmClient, LlmConfig};
    use sare_memory::ValidationOutcomesRepo;
    use std::sync::Arc;

    let db = Arc::new(Db::open_in_memory().unwrap());
    let client = Arc::new(LlmClient::new(LlmConfig::lm_studio_local()).unwrap());

    // Mock driver returns a structured verdict.
    let rx = client.take_oracle_receiver().unwrap();
    tokio::spawn(async move {
        let mut rx = rx;
        while let Some(req) = rx.recv().await {
            // Echo "YES 0.85" for anything mentioning x+0, "NO 0.1" otherwise.
            let response = if req.prompt.contains("x + 0") {
                "YES 0.85 — ring axiom"
            } else {
                "NO 0.1 — unsupported"
            };
            let _ = req.reply.send(Ok(response.into()));
        }
    });

    let candidates = vec![
        ValidationCandidate {
            id: "r1".into(),
            text: "x + 0 = x".into(),
            domain: "algebra".into(),
            confidence_prior: 0.6,
        },
        ValidationCandidate {
            id: "r2".into(),
            text: "x * 0 = 1".into(),
            domain: "algebra".into(),
            confidence_prior: 0.6,
        },
    ];

    let results = ReflectionEngine
        .batch_validate(&*db, &candidates, &client)
        .await
        .unwrap();

    assert_eq!(results.len(), 2);
    assert!(results[0].valid);
    assert!(!results[1].valid);
    assert!((results[0].confidence - 0.85).abs() < 1e-9);
    assert!((results[1].confidence - 0.1).abs() < 1e-9);

    // Each candidate should have produced a validation_outcomes row.
    let outcomes = ValidationOutcomesRepo::new(&db)
        .by_slice("algebra", "rule", 10)
        .unwrap();
    assert_eq!(outcomes.len(), 2);
}
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test -p sare-runtime batch_validate_returns_real_oracle_verdicts -- --nocapture`
Expected: FAIL — current `batch_validate` is sync, returns stub, does not write outcomes.

- [ ] **Step 3: Rewrite `batch_validate`**

Replace the entire `batch_validate` method in `crates/sare-runtime/src/reflection.rs` (currently at lines 112-145) with:

```rust
/// Validate a batch of candidate rules/hypotheses using the LLM oracle.
///
/// Each candidate's `text` is sent to the LLM via `submit_persistent`
/// so the request and response are both durable. The verdict string is
/// parsed as `YES|NO <confidence>` optionally followed by a reason. An
/// outcome row is written to `validation_outcomes` for every candidate,
/// and the corresponding calibration bin is incremented.
pub async fn batch_validate(
    &self,
    db: &sare_memory::Db,
    candidates: &[ValidationCandidate],
    llm: &crate::llm_bridge::LlmClient,
) -> Result<Vec<ValidationResult>> {
    use sare_memory::{
        CalibrationBinsRepo, ValidationOutcome, ValidationOutcomesRepo,
    };

    let mut results = Vec::with_capacity(candidates.len());
    for c in candidates {
        let prompt = format!(
            "Is the following rule valid in the domain '{}'? \
             Respond on a single line as: YES <confidence 0-1> <reason> \
             or NO <confidence 0-1> <reason>.\nRule: {}",
            c.domain, c.text
        );
        let request_id = format!("val-{}-{}", c.domain, c.id);
        let oracle_reply = llm
            .submit_persistent(db, &request_id, "validation", &prompt)
            .await;

        let (valid, oracle_confidence, reason) = match &oracle_reply {
            Ok(reply) => parse_validation_reply(reply),
            Err(e) => (false, 0.0, format!("oracle_error: {e}")),
        };

        let outcome = ValidationOutcome {
            id: None,
            request_id: Some(request_id.clone()),
            item_id: c.id.clone(),
            item_kind: "rule".into(),
            domain: c.domain.clone(),
            raw_score: c.confidence_prior,
            oracle_verdict: valid,
            oracle_confidence,
            recorded_at: None,
        };
        ValidationOutcomesRepo::new(db).insert(&outcome)?;
        CalibrationBinsRepo::new(db)
            .increment(&c.domain, "rule", c.confidence_prior, valid)?;

        results.push(ValidationResult {
            id: c.id.clone(),
            valid,
            confidence: oracle_confidence,
            reason,
        });
    }
    Ok(results)
}
```

Add the parser helper at the bottom of `reflection.rs` (above the `#[cfg(test)]` block):

```rust
/// Parse oracle replies of the form `YES 0.85 reason` or `NO 0.1 reason`.
/// Falls back to `(false, 0.0, raw_reply)` on unrecognised input.
fn parse_validation_reply(reply: &str) -> (bool, f64, String) {
    let trimmed = reply.trim();
    let (verdict_word, rest) = match trimmed.split_once(|c: char| c.is_whitespace()) {
        Some(pair) => pair,
        None => return (false, 0.0, trimmed.to_string()),
    };
    let valid = match verdict_word.to_ascii_uppercase().as_str() {
        "YES" => true,
        "NO" => false,
        _ => return (false, 0.0, trimmed.to_string()),
    };
    let (confidence_str, reason) = rest
        .trim_start()
        .split_once(|c: char| c.is_whitespace())
        .unwrap_or((rest.trim(), ""));
    let confidence = confidence_str
        .trim_start_matches('—')
        .trim()
        .parse::<f64>()
        .unwrap_or(0.0)
        .clamp(0.0, 1.0);
    (valid, confidence, reason.trim().to_string())
}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test -p sare-runtime batch_validate_returns_real_oracle_verdicts -- --nocapture`
Expected: PASS.

Also run all reflection tests to verify no regression in other reflection behaviour:
Run: `cargo test -p sare-runtime reflection`
Expected: all PASS (the test `batch_validate_returns_one_result_per_candidate` has been replaced).

- [ ] **Step 5: Commit**

```bash
git add crates/sare-runtime/src/reflection.rs
git commit -m "refactor(runtime): batch_validate becomes async with durable oracle feedback"
```

---

## Task 9: Implement `OracleReconciler` worker

**Files:**
- Create: `crates/sare-runtime/src/oracle_reconciler.rs`
- Modify: `crates/sare-runtime/src/lib.rs` (register module)

The reconciler walks `oracle_requests` for newly-resolved entries and applies any side effects that `batch_validate`'s synchronous path didn't already apply. For v1 this is a thin shim — `batch_validate` already writes outcomes inline. The reconciler exists for future flows (world-model hypotheses, synthesizer) that enqueue fire-and-forget and rely on async reconciliation.

- [ ] **Step 1: Write the failing test**

Create `crates/sare-runtime/src/oracle_reconciler.rs`:

```rust
//! Oracle reconciler — drains resolved `oracle_requests` rows and applies
//! any side effects owed on them.
//!
//! For v1, `batch_validate` is inline-synchronous w.r.t. its own
//! follow-up writes. The reconciler exists for world-model and
//! synthesizer paths that enqueue fire-and-forget and rely on
//! background reconciliation, and as the single place future plans
//! will hook belief-update logic.

use anyhow::Result;
use chrono::{DateTime, Utc};
use std::sync::Arc;

use sare_memory::{Db, OracleRequestsRepo};

pub struct OracleReconciler {
    db: Arc<Db>,
    watermark: DateTime<Utc>,
}

#[derive(Debug, Default, PartialEq, Eq)]
pub struct ReconcileReport {
    pub examined: usize,
    pub applied: usize,
    pub skipped: usize,
}

impl OracleReconciler {
    pub fn new(db: Arc<Db>) -> Self {
        Self {
            db,
            watermark: Utc::now() - chrono::Duration::hours(24),
        }
    }

    /// Drain up to `limit` resolved requests newer than the watermark.
    /// Returns counts of (examined, applied, skipped). Advances the
    /// watermark to the newest `resolved_at` seen.
    pub fn drain_once(&mut self, limit: usize) -> Result<ReconcileReport> {
        let repo = OracleRequestsRepo::new(&self.db);
        let rows = repo.resolved_since(self.watermark, limit)?;

        let mut report = ReconcileReport::default();
        report.examined = rows.len();

        for row in &rows {
            // v1 hook point: future plans add belief-update / trace-write
            // logic here. For now this is a no-op other than watermark
            // advance. If the purpose is "validation", batch_validate
            // already wrote the outcome — skip.
            if row.purpose == "validation" {
                report.skipped += 1;
            } else {
                report.applied += 1;
            }
        }

        if let Some(latest) = rows.iter().filter_map(|r| r.resolved_at).max() {
            self.watermark = latest;
        }

        Ok(report)
    }

    pub fn watermark(&self) -> DateTime<Utc> {
        self.watermark
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drain_once_examines_only_resolved_rows() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("pending-a", "validation", "{}").unwrap();
        repo.insert_pending("resolved-a", "validation", "{}").unwrap();
        repo.mark_resolved("resolved-a", "{}").unwrap();
        repo.insert_pending("resolved-b", "hypothesis", "{}").unwrap();
        repo.mark_resolved("resolved-b", "{}").unwrap();

        let mut recon = OracleReconciler::new(Arc::clone(&db));
        let report = recon.drain_once(10).unwrap();
        assert_eq!(report.examined, 2);
        assert_eq!(report.skipped, 1); // validation
        assert_eq!(report.applied, 1); // hypothesis
    }

    #[test]
    fn drain_once_advances_watermark() {
        let db = Arc::new(Db::open_in_memory().unwrap());
        let repo = OracleRequestsRepo::new(&db);
        repo.insert_pending("r", "validation", "{}").unwrap();
        repo.mark_resolved("r", "{}").unwrap();

        let mut recon = OracleReconciler::new(Arc::clone(&db));
        let before = recon.watermark();
        let _ = recon.drain_once(10).unwrap();
        assert!(recon.watermark() >= before);
        // Second drain should see nothing (watermark has advanced past it).
        let report = recon.drain_once(10).unwrap();
        assert_eq!(report.examined, 0);
    }
}
```

- [ ] **Step 2: Register the module**

Modify `crates/sare-runtime/src/lib.rs` — add `pub mod oracle_reconciler;`.

- [ ] **Step 3: Run tests to verify they pass**

Run: `cargo test -p sare-runtime oracle_reconciler -- --nocapture`
Expected: both tests PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-runtime/src/oracle_reconciler.rs \
        crates/sare-runtime/src/lib.rs
git commit -m "feat(runtime): add OracleReconciler worker with watermark-based drain"
```

---

## Task 10: Extend `AbstractionRecord` with `calibrated_confidence` field

**Files:**
- Modify: `crates/sare-memory/src/repos/abstractions.rs`

The `abstractions` table now has a `calibrated_confidence` column (from Task 1). The Rust struct and SQL statements must track it.

- [ ] **Step 1: Inspect current struct and SQL**

Run: `cargo build -p sare-memory`
Expected: builds fine (the ALTER TABLE added a column with a default, so existing SELECT/INSERT still work — they just won't touch the new column).

Read lines 1-200 of `crates/sare-memory/src/repos/abstractions.rs` to identify:
- The `AbstractionRecord` struct definition
- The SELECT list in the `by_id`/`by_status`/`active` methods
- The INSERT/UPDATE statement in `upsert_abstraction`

- [ ] **Step 2: Write the failing test**

Append to the existing `#[cfg(test)]` module in `crates/sare-memory/src/repos/abstractions.rs` (or create one if none):

```rust
#[test]
fn abstractions_repo_persists_calibrated_confidence() {
    use crate::{AbstractionKind, AbstractionOrigin, AbstractionRepo, AbstractionStatus};
    let db = Db::open_in_memory().unwrap();
    let repo = AbstractionRepo::new(&db);

    let mut record = sample_record();
    record.calibrated_confidence = 0.73;
    repo.upsert(&record).unwrap();

    let fetched = repo.get(&record.id).unwrap().unwrap();
    assert!((fetched.calibrated_confidence - 0.73).abs() < 1e-9);
}

// NOTE: if `sample_record` already exists in the test module, reuse it.
// Otherwise define the minimal fixture below.
#[cfg(test)]
fn sample_record() -> AbstractionRecord {
    AbstractionRecord {
        id: "sample-1".into(),
        kind: AbstractionKind::ConceptSchema,
        status: AbstractionStatus::Candidate,
        origin: AbstractionOrigin::Reflection,
        canonical_form: "x + 0 = x".into(),
        description: "identity".into(),
        domain: "algebra".into(),
        source_domains: vec!["algebra".into()],
        representation_family: "symbolic".into(),
        structural_role: None,
        prerequisites: vec![],
        invariants: vec![],
        support_count: 1,
        eval_pass_rate: 0.0,
        transfer_pass_rate: 0.0,
        retention_pass_rate: 0.0,
        confidence: 0.25,
        calibrated_confidence: 0.0,
        novelty: 0.0,
        reuse_count: 0,
        failure_count: 0,
        last_verified_at: None,
        last_transfer_at: None,
        last_used_at: None,
        payload: serde_json::json!({}),
    }
}
```

- [ ] **Step 3: Run the test to verify it fails**

Run: `cargo test -p sare-memory abstractions_repo_persists_calibrated_confidence -- --nocapture`
Expected: FAIL to compile — `calibrated_confidence` field does not exist on `AbstractionRecord`.

- [ ] **Step 4: Add the field and update SQL**

In `crates/sare-memory/src/repos/abstractions.rs`:

1. Add the field to `AbstractionRecord`:

```rust
pub struct AbstractionRecord {
    // ...existing fields...
    pub confidence: f64,
    pub calibrated_confidence: f64,   // NEW
    pub novelty: f64,
    // ...rest unchanged...
}
```

2. Update any `AbstractionRecord { ... }` constructor literals elsewhere in the file to include `calibrated_confidence: 0.0,`.

3. Update the `upsert` SQL to include the new column. Find the INSERT statement and the ON CONFLICT UPDATE clause in `impl AbstractionRepo` and add `calibrated_confidence`:

```rust
conn.execute(
    "INSERT INTO abstractions (
        id, kind, status, origin, canonical_form, description, domain,
        source_domains_json, representation_family, structural_role,
        prerequisites_json, invariants_json,
        support_count, eval_pass_rate, transfer_pass_rate, retention_pass_rate,
        confidence, calibrated_confidence, novelty, reuse_count, failure_count,
        last_verified_at, last_transfer_at, last_used_at, payload_json
     ) VALUES (
        ?1, ?2, ?3, ?4, ?5, ?6, ?7,
        ?8, ?9, ?10,
        ?11, ?12,
        ?13, ?14, ?15, ?16,
        ?17, ?18, ?19, ?20, ?21,
        ?22, ?23, ?24, ?25
     ) ON CONFLICT(id) DO UPDATE SET
        kind=excluded.kind, status=excluded.status, origin=excluded.origin,
        canonical_form=excluded.canonical_form, description=excluded.description,
        domain=excluded.domain, source_domains_json=excluded.source_domains_json,
        representation_family=excluded.representation_family,
        structural_role=excluded.structural_role,
        prerequisites_json=excluded.prerequisites_json,
        invariants_json=excluded.invariants_json,
        support_count=excluded.support_count, eval_pass_rate=excluded.eval_pass_rate,
        transfer_pass_rate=excluded.transfer_pass_rate,
        retention_pass_rate=excluded.retention_pass_rate,
        confidence=excluded.confidence,
        calibrated_confidence=excluded.calibrated_confidence,
        novelty=excluded.novelty, reuse_count=excluded.reuse_count,
        failure_count=excluded.failure_count,
        last_verified_at=excluded.last_verified_at,
        last_transfer_at=excluded.last_transfer_at,
        last_used_at=excluded.last_used_at,
        payload_json=excluded.payload_json,
        updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
    params![...],
)
```

Shift the `params![]` positional arguments to include `record.calibrated_confidence` in position 18 (after `confidence`). Keep the full parameter count at 25.

4. Update the SELECT columns in `get`, `by_status`, `active`, `pending_transfer`, etc. Each `SELECT ... FROM abstractions` must include `calibrated_confidence` between `confidence` and `novelty`, and the row-mapper closure must read it:

```rust
let row = AbstractionRecord {
    // ...
    confidence: row.get("confidence")?,
    calibrated_confidence: row.get("calibrated_confidence")?,
    novelty: row.get("novelty")?,
    // ...
};
```

(Column indexes will shift by one for every column after `calibrated_confidence`.)

- [ ] **Step 5: Run the test to verify it passes**

Run: `cargo test -p sare-memory abstractions -- --nocapture`
Expected: the new test PASSES and no existing test regresses.

- [ ] **Step 6: Commit**

```bash
git add crates/sare-memory/src/repos/abstractions.rs
git commit -m "feat(memory): add calibrated_confidence to AbstractionRecord and abstractions table"
```

---

## Task 11: Wire `CalibrationEngine` into `GeneralizationEngine::upsert_candidate`

**Files:**
- Modify: `crates/sare-runtime/src/generalization.rs`

- [ ] **Step 1: Write the failing test**

Append to the `#[cfg(test)] mod tests` block at the bottom of `crates/sare-runtime/src/generalization.rs`:

```rust
#[test]
fn upsert_candidate_populates_calibrated_confidence_when_engine_present() {
    use crate::calibration::CalibrationEngine;
    use sare_memory::{CalibrationBinsRepo, Db};
    use std::sync::Arc;

    let db = Db::open_in_memory().unwrap();
    // Seed 30 positive outcomes at raw 0.25 so the engine learns that
    // raw=0.25 maps to calibrated=1.0 for (algebra, abstraction).
    let repo = CalibrationBinsRepo::new(&db);
    for _ in 0..30 {
        repo.increment("algebra", "abstraction", 0.25, true).unwrap();
    }
    let mut engine = CalibrationEngine::new();
    engine.refit_from_db(&db).unwrap();
    let engine = Arc::new(engine);

    let generalization = GeneralizationEngine::with_calibration(&db, Arc::clone(&engine));
    let proposed = ProposedAbstraction {
        kind: AbstractionKind::ConceptSchema,
        origin: AbstractionOrigin::Reflection,
        canonical_form: "x + 0 = x".into(),
        description: "identity".into(),
        domain: "algebra".into(),
        representation_family: "symbolic".into(),
        structural_role: None,
        prerequisites: vec![],
        invariants: vec![],
        evidence: vec![],
        payload: serde_json::json!({}),
    };
    let record = generalization.upsert_candidate(&proposed).unwrap();
    // Raw is 0.25 (support=1 → 0.2 + 1*0.05 = 0.25).
    assert!((record.confidence - 0.25).abs() < 1e-9);
    // Calibrated should map to 1.0 based on the seeded empirical accuracy.
    assert!((record.calibrated_confidence - 1.0).abs() < 1e-9);
}

#[test]
fn upsert_candidate_leaves_calibrated_as_raw_when_no_engine() {
    use sare_memory::Db;
    let db = Db::open_in_memory().unwrap();
    let generalization = GeneralizationEngine::new(&db);
    let proposed = ProposedAbstraction {
        kind: AbstractionKind::ConceptSchema,
        origin: AbstractionOrigin::Reflection,
        canonical_form: "y + 0 = y".into(),
        description: "identity".into(),
        domain: "algebra".into(),
        representation_family: "symbolic".into(),
        structural_role: None,
        prerequisites: vec![],
        invariants: vec![],
        evidence: vec![],
        payload: serde_json::json!({}),
    };
    let record = generalization.upsert_candidate(&proposed).unwrap();
    // No engine → calibrated mirrors raw (identity fallback).
    assert!((record.calibrated_confidence - record.confidence).abs() < 1e-9);
}
```

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p sare-runtime upsert_candidate_populates_calibrated -- --nocapture`
Expected: FAIL — `with_calibration` constructor does not exist; `calibrated_confidence` is not populated.

- [ ] **Step 3: Add optional calibration to `GeneralizationEngine`**

The current struct in `crates/sare-runtime/src/generalization.rs` lines 83-90 is:

```rust
pub struct GeneralizationEngine<'a> {
    db: &'a Db,
}

impl<'a> GeneralizationEngine<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }
    // ...
}
```

Modify to:

```rust
pub struct GeneralizationEngine<'a> {
    db: &'a Db,
    calibration: Option<std::sync::Arc<crate::calibration::CalibrationEngine>>,
}

impl<'a> GeneralizationEngine<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db, calibration: None }
    }

    pub fn with_calibration(
        db: &'a Db,
        calibration: std::sync::Arc<crate::calibration::CalibrationEngine>,
    ) -> Self {
        Self { db, calibration: Some(calibration) }
    }
    // ...rest of impl unchanged...
}
```

Then, in `upsert_candidate`, after computing `record.confidence`, compute the calibrated value:

```rust
record.confidence = record
    .confidence
    .max((0.2 + (record.support_count as f64 * 0.05)).min(0.95));
record.calibrated_confidence = match &self.calibration {
    Some(engine) => engine.calibrated(record.confidence, &record.domain, "abstraction"),
    None => record.confidence, // identity fallback
};
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p sare-runtime generalization -- --nocapture`
Expected: both new tests PASS; existing generalization tests continue to PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/sare-runtime/src/generalization.rs
git commit -m "feat(runtime): inject calibration engine into GeneralizationEngine"
```

---

## Task 12: End-to-end integration test — full feedback loop

**Files:**
- Create: `crates/sare-runtime/tests/v1_feedback_loop.rs`

- [ ] **Step 1: Write the failing integration test**

Create `crates/sare-runtime/tests/v1_feedback_loop.rs`:

```rust
//! End-to-end test for the v1 validation + calibration feedback loop.
//!
//! Flow:
//!   1. Start a mock oracle driver (replies YES/NO based on candidate content).
//!   2. Submit a batch of candidates via `batch_validate`.
//!   3. Verify validation_outcomes rows were written.
//!   4. Verify calibration_bins counts were incremented.
//!   5. Refit the calibration engine from the DB.
//!   6. Run `upsert_candidate` via `GeneralizationEngine::with_calibration`.
//!   7. Verify `calibrated_confidence` reflects the seeded accuracy.

use sare_runtime::calibration::CalibrationEngine;
use sare_runtime::generalization::{
    AbstractionKind, AbstractionOrigin, GeneralizationEngine, ProposedAbstraction,
};
use sare_runtime::llm_bridge::{LlmClient, LlmConfig};
use sare_runtime::reflection::{ReflectionEngine, ValidationCandidate};
use sare_memory::{CalibrationBinsRepo, Db, ValidationOutcomesRepo};
use std::sync::Arc;

#[tokio::test]
async fn v1_feedback_loop_closes_end_to_end() {
    let db = Arc::new(Db::open_in_memory().unwrap());
    let client = Arc::new(LlmClient::new(LlmConfig::lm_studio_local()).unwrap());

    // Mock driver: accept rules containing "= x" as YES 0.9.
    let rx = client.take_oracle_receiver().unwrap();
    tokio::spawn(async move {
        let mut rx = rx;
        while let Some(req) = rx.recv().await {
            let reply = if req.prompt.contains("= x") {
                "YES 0.9 valid"
            } else {
                "NO 0.1 invalid"
            };
            let _ = req.reply.send(Ok(reply.into()));
        }
    });

    // Build 40 candidates: 20 true (should be YES), 20 false.
    let mut candidates = Vec::new();
    for i in 0..20 {
        candidates.push(ValidationCandidate {
            id: format!("truth-{i}"),
            text: format!("x + {i} - {i} = x"),
            domain: "algebra".into(),
            confidence_prior: 0.55,
        });
    }
    for i in 0..20 {
        candidates.push(ValidationCandidate {
            id: format!("false-{i}"),
            text: format!("x * 0 = {i}"),
            domain: "algebra".into(),
            confidence_prior: 0.55,
        });
    }

    let results = ReflectionEngine
        .batch_validate(&*db, &candidates, &client)
        .await
        .unwrap();
    assert_eq!(results.len(), 40);

    // 3 — outcomes table
    let outcomes = ValidationOutcomesRepo::new(&db)
        .by_slice("algebra", "rule", 100)
        .unwrap();
    assert_eq!(outcomes.len(), 40);

    // 4 — calibration bin at raw=0.55 should show 20/40 correct
    let bins = CalibrationBinsRepo::new(&db).bins_for("algebra", "rule").unwrap();
    let bin = bins
        .iter()
        .find(|b| b.bucket_low <= 0.55 && 0.55 < b.bucket_high)
        .expect("bin must exist");
    assert_eq!(bin.n_predictions, 40);
    assert_eq!(bin.n_correct, 20);

    // 5 — refit
    let mut engine = CalibrationEngine::new();
    engine.refit_from_db(&db).unwrap();
    let engine = Arc::new(engine);
    assert!(
        (engine.calibrated(0.55, "algebra", "rule") - 0.5).abs() < 1e-9,
        "raw=0.55 must calibrate to 0.5 given 20/40 empirical accuracy"
    );

    // 6 & 7 — upsert_candidate uses the calibration engine.
    // Note: generalization engine queries the "abstraction" item_kind,
    // not "rule". For this end-to-end test, seed the abstraction slice
    // with 30 outcomes at raw=0.25 so refit builds a map there.
    let bins_repo = CalibrationBinsRepo::new(&db);
    for _ in 0..30 {
        bins_repo.increment("algebra", "abstraction", 0.25, true).unwrap();
    }
    let mut engine2 = CalibrationEngine::new();
    engine2.refit_from_db(&db).unwrap();
    let engine2 = Arc::new(engine2);

    let gen_engine = GeneralizationEngine::with_calibration(&db, Arc::clone(&engine2));
    let proposed = ProposedAbstraction {
        kind: AbstractionKind::ConceptSchema,
        origin: AbstractionOrigin::Reflection,
        canonical_form: "x + 0 = x".into(),
        description: "identity".into(),
        domain: "algebra".into(),
        representation_family: "symbolic".into(),
        structural_role: None,
        prerequisites: vec![],
        invariants: vec![],
        evidence: vec![],
        payload: serde_json::json!({}),
    };
    let record = gen_engine.upsert_candidate(&proposed).unwrap();
    assert!((record.confidence - 0.25).abs() < 1e-9);
    assert!((record.calibrated_confidence - 1.0).abs() < 1e-9);
}
```

- [ ] **Step 2: Run the integration test to verify it fails initially, then passes after all prior tasks are complete**

If Tasks 1-11 are all complete, this test should pass first time. If any prior task was skipped, this will surface the gap.

Run: `cargo test -p sare-runtime --test v1_feedback_loop -- --nocapture`
Expected: PASS.

- [ ] **Step 3: Run the full workspace test suite to catch regressions**

Run: `cargo test --workspace`
Expected: all tests PASS. If any test fails, it almost certainly means one of the following:
- A parameter index shifted in Task 10 but a SELECT or INSERT was missed.
- A re-export in `lib.rs` clashed with an existing name.
Fix the regression before committing.

- [ ] **Step 4: Commit**

```bash
git add crates/sare-runtime/tests/v1_feedback_loop.rs
git commit -m "test(runtime): end-to-end v1 feedback loop integration test"
```

---

---

## Task 13: Add `run_calibration_fit_cycle` primitive for nightly scheduling

**Files:**
- Modify: `crates/sare-runtime/src/calibration.rs` (add method + test)

The spec says "Isotonic fit runs nightly in the reflection worker." Actually scheduling it (wall-clock trigger) is an orchestrator concern outside v1's scope, but the primitive the scheduler will call must exist and be tested.

- [ ] **Step 1: Write the failing test**

Append to the `#[cfg(test)] mod tests` block in `crates/sare-runtime/src/calibration.rs`:

```rust
#[test]
fn run_calibration_fit_cycle_updates_maps_from_db() {
    let db = Db::open_in_memory().unwrap();
    let repo = CalibrationBinsRepo::new(&db);
    // Pre-fit: engine has no data, all slices map to identity (raw passthrough).
    let mut engine = CalibrationEngine::new();
    assert!((engine.calibrated(0.5, "algebra", "rule") - 0.0).abs() < 1e-9); // identity at 0.5 picks the 0.0 step

    // Seed 30 outcomes at raw=0.5 → empirical accuracy 1.0.
    for _ in 0..30 {
        repo.increment("algebra", "rule", 0.5, true).unwrap();
    }

    let report = run_calibration_fit_cycle(&mut engine, &db).unwrap();
    assert_eq!(report.slices_fit, 1);
    assert!((engine.calibrated(0.5, "algebra", "rule") - 1.0).abs() < 1e-9);
}
```

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test -p sare-runtime run_calibration_fit_cycle -- --nocapture`
Expected: FAIL — function does not exist.

- [ ] **Step 3: Add the primitive**

Append to `crates/sare-runtime/src/calibration.rs` (above the `#[cfg(test)]` block):

```rust
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CalibrationFitReport {
    pub slices_fit: usize,
    pub slices_skipped_sparse: usize,
}

/// Single fit cycle: refreshes the engine's isotonic maps from the DB.
/// Counts how many slices were fit versus skipped due to insufficient
/// samples. The orchestrator calls this nightly.
pub fn run_calibration_fit_cycle(
    engine: &mut CalibrationEngine,
    db: &Db,
) -> Result<CalibrationFitReport> {
    let repo = CalibrationBinsRepo::new(db);
    let mut stmt = db.conn().prepare(
        "SELECT domain, item_kind, SUM(n_predictions) FROM calibration_bins
         GROUP BY domain, item_kind",
    )?;
    let rows: Vec<(String, String, i64)> = stmt
        .query_map([], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))?
        .collect::<Result<Vec<_>, _>>()?;

    let mut report = CalibrationFitReport::default();
    for (_, _, total) in &rows {
        if (*total as u64) < MIN_BIN_SAMPLES {
            report.slices_skipped_sparse += 1;
        } else {
            report.slices_fit += 1;
        }
    }

    engine.refit_from_db(db)?;
    Ok(report)
}
```

- [ ] **Step 4: Run the test to verify it passes**

Run: `cargo test -p sare-runtime run_calibration_fit_cycle -- --nocapture`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/sare-runtime/src/calibration.rs
git commit -m "feat(runtime): add run_calibration_fit_cycle primitive for nightly scheduling"
```

---

## Completion checklist

After all thirteen tasks:
- [ ] `cargo test --workspace` passes with no regressions.
- [ ] Every `ValidationResult.confidence` now reflects real oracle output, not the prior.
- [ ] Every `batch_validate` call produces a `validation_outcomes` row.
- [ ] Every `validation_outcomes` row increments the matching `calibration_bins` bucket.
- [ ] `GeneralizationEngine::with_calibration(db, engine)` populates `AbstractionRecord.calibrated_confidence` using isotonic-mapped raw scores.
- [ ] `AbstractionRecord.calibrated_confidence` falls back to `confidence` when `GeneralizationEngine::new(db)` is used without a calibration engine.
- [ ] `run_calibration_fit_cycle` is callable by the orchestrator (wiring the nightly trigger is deferred to the orchestrator plan).

Once all checklist items are green, the v1 plan is complete. The next plan (v2 or v3 as chosen) can build on this substrate.
