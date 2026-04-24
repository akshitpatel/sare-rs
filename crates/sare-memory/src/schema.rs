//! Canonical SQLite schema for SARE persistent state.
//!
//! Replaces the 101-file `data/memory/*.json` sprawl with a single
//! versioned SQLite database. Migrations are applied at `Db::open`.
//!
//! See the Rust rewrite plan — Phase 2 / Category A.

use chrono::{DateTime, Utc};
use rusqlite::{Connection, OpenFlags};
use rusqlite_migration::{Migrations, M};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use uuid::Uuid;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub struct SchemaVersion(pub u32);

pub const CURRENT_SCHEMA_VERSION: SchemaVersion = SchemaVersion(13);

/// A learned solve episode. Each record is an append-only row in `episodes`.
/// Replaces line N of `data/memory/episodes.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct EpisodeRecord {
    pub id: Uuid,
    pub created_at: DateTime<Utc>,
    pub domain: String,
    pub solved: bool,
}

/// Known file-to-table mapping — used by the ingest importer and by the
/// `sare-cli verify-migration` command. Kept here so the schema module is
/// the single source of truth.
pub const FILE_TO_TABLE: &[(&str, &str)] = &[
    ("episodes.jsonl", "episodes"),
    ("autobiographical.json", "autobiographical_episodes"),
    ("forgetting_curve.json", "memory_curve_items"),
    ("world_model_v2.json", "facts"), // facts + causal_links + schemas + beliefs
    ("learning_monitor.json", "learning_monitor"),
    ("frontier.jsonl", "frontier"),
    ("learning_quarantine.jsonl", "quarantine"),
    ("solves.jsonl", "solves"),
    ("autonomous_trainer_stats.json", "trainer_stats"),
    ("algorithm_selector.json", "algorithm_selector_winrates"),
    ("daemon_heartbeat.json", "runtime_state"),
    ("brain_state.json", "runtime_state"),
    ("knowledge_graph.json", "kg_triples"),
    ("concept_graph.json", "concept_nodes"), // also concept_edges
    ("causal_hierarchy.json", "causal_nodes"), // also causal_links_hier
    ("commonsense.json", "commonsense_facts"),
    ("learned_transfers.json", "transfers"),
    ("composite_rules.json", "composite_rules"),
    ("concept_formation.json", "concepts"),
    ("strategy_scorecard.json", "strategy_scorecard"),
    ("frontier_tasks.jsonl", "frontier_tasks"),
];

/// Return the list of migrations applied, in order. Keep each migration
/// **append-only**: never edit a past migration in place — add a new one.
pub fn migrations() -> &'static Migrations<'static> {
    static MIG: OnceLock<Migrations<'static>> = OnceLock::new();
    MIG.get_or_init(|| {
        Migrations::new(vec![
            M::up(include_str!("migrations/v001_initial.sql")),
            M::up(include_str!("migrations/v002_learning_runtime.sql")),
            M::up(include_str!("migrations/v003_task_queue.sql")),
            M::up(include_str!("migrations/v004_task_results.sql")),
            M::up(include_str!("migrations/v005_memory_models.sql")),
            M::up(include_str!("migrations/v006_concept_formation.sql")),
            M::up(include_str!("migrations/v007_corpus_and_self_model.sql")),
            M::up(include_str!("migrations/v008_learning_autonomy.sql")),
            M::up(include_str!("migrations/v009_learning_rebalance.sql")),
            M::up(include_str!("migrations/v010_eval_runs.sql")),
            M::up(include_str!("migrations/v011_learned_transforms.sql")),
            M::up(include_str!("migrations/v012_value_heads.sql")),
            M::up(include_str!("migrations/v013_generalization.sql")),
        ])
    })
}

/// Default on-disk DB location: `<repo_root>/data/sare.db`.
pub fn default_db_path() -> PathBuf {
    PathBuf::from("data").join("sare.db")
}

/// Owned handle to the SARE SQLite database.
///
/// Opens in WAL mode (concurrent reader + single writer, no `.tmp` race),
/// applies any pending migrations, and exposes a `conn()` accessor for
/// repository modules. Repositories own their own prepared statements.
pub struct Db {
    conn: Connection,
    path: PathBuf,
}

impl Db {
    /// Open (or create) the database at `path`, enable WAL, and migrate
    /// forward to `CURRENT_SCHEMA_VERSION`.
    pub fn open(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }

        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE | OpenFlags::SQLITE_OPEN_CREATE;
        let mut conn = Connection::open_with_flags(&path, flags)?;

        // WAL + sensible sync defaults for a long-running daemon.
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        conn.pragma_update(None, "temp_store", "MEMORY")?;
        conn.pragma_update(None, "busy_timeout", 5_000i64)?;

        migrations().to_latest(&mut conn)?;

        tracing::debug!(target: "sare_memory", path = %path.display(), "db opened");
        Ok(Self { conn, path })
    }

    /// Open an in-memory database — for tests only.
    pub fn open_in_memory() -> anyhow::Result<Self> {
        let mut conn = Connection::open_in_memory()?;
        conn.pragma_update(None, "foreign_keys", "ON")?;
        migrations().to_latest(&mut conn)?;
        Ok(Self {
            conn,
            path: PathBuf::from(":memory:"),
        })
    }

    pub fn conn(&self) -> &Connection {
        &self.conn
    }

    pub fn conn_mut(&mut self) -> &mut Connection {
        &mut self.conn
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Current applied schema version (from `user_version` pragma).
    pub fn applied_version(&self) -> anyhow::Result<u32> {
        let v: u32 = self
            .conn
            .pragma_query_value(None, "user_version", |row| row.get(0))?;
        Ok(v)
    }

    /// Run an integrity check; returns `Ok("ok")` on success.
    pub fn integrity_check(&self) -> anyhow::Result<String> {
        let v: String = self
            .conn
            .query_row("PRAGMA integrity_check", [], |row| row.get(0))?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrations_apply_cleanly() {
        let db = Db::open_in_memory().expect("open in-memory db");
        assert_eq!(db.applied_version().unwrap(), CURRENT_SCHEMA_VERSION.0);
        assert_eq!(db.integrity_check().unwrap(), "ok");
        assert_eq!(db.applied_version().unwrap(), CURRENT_SCHEMA_VERSION.0);
    }

    #[test]
    fn core_tables_exist_after_migration() {
        let db = Db::open_in_memory().unwrap();
        let tables = [
            "episodes",
            "facts",
            "causal_links",
            "schemas",
            "beliefs",
            "autobiographical_episodes",
            "autobiographical_trajectories",
            "memory_curve_items",
            "runtime_state",
            "learning_monitor",
            "frontier",
            "quarantine",
            "solves",
            "trainer_stats",
            "algorithm_selector_winrates",
            "kg_triples",
            "concept_nodes",
            "concept_edges",
            "commonsense_facts",
            "transfers",
            "composite_rules",
            "kv_state",
            "concepts",
            "corpus_progress",
            "self_model",
            "abstractions",
            "abstraction_evidence",
            "transfer_opportunities",
            "prediction_ledger",
        ];
        for t in tables {
            let exists: bool = db
                .conn()
                .query_row(
                    "SELECT EXISTS(SELECT 1 FROM sqlite_master WHERE type='table' AND name=?1)",
                    [t],
                    |row| row.get(0),
                )
                .unwrap();
            assert!(exists, "expected table '{t}' to exist after migration");
        }
    }

    #[test]
    fn file_to_table_mapping_entries_are_sane() {
        for (file, table) in FILE_TO_TABLE {
            assert!(!file.is_empty(), "file path entry must not be empty");
            assert!(!table.is_empty(), "table name entry must not be empty");
        }
    }
}
