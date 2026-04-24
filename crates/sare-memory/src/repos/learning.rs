use crate::runtime_state::{RuntimeHeartbeat, RuntimeRole, RuntimeStatus};
use crate::schema::Db;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{params, params_from_iter};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RunMarker {
    pub role: RuntimeRole,
    pub pid: Option<i64>,
    pub code_version: String,
    pub status: String,
    pub booted_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransferEvent {
    pub source_domain: String,
    pub target_domain: String,
    pub source_role: String,
    pub proposed_transform: String,
    pub status: String,
    pub verified: bool,
    pub evaluation_type: String,
    pub heldout_target_wins: i64,
    pub heldout_target_tests: i64,
    pub delta: Option<f64>,
    pub verified_at: Option<DateTime<Utc>>,
    pub solve_uuid: Option<String>,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct TransferStats {
    pub runtime_transfer_attempts: i64,
    pub runtime_transfer_successes: i64,
    pub verified_transfer_runs: i64,
    pub verified_transfer_successes: i64,
    pub heldout_target_wins: i64,
    pub heldout_target_tests: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArtifactRecord {
    pub artifact_key: String,
    pub domain: String,
    pub source_kind: String,
    pub source_locator: String,
    pub title: String,
    pub verified: bool,
    pub priority_boost: f64,
    pub reused_in_solving: i64,
    pub heldout_target_wins: i64,
    pub heldout_target_tests: i64,
    pub free_solve_gain: f64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ArtifactSummary {
    pub artifact_key: String,
    pub domain: String,
    pub source_kind: String,
    pub verified: bool,
    pub priority_boost: f64,
    pub reused_in_solving: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LearningTask {
    pub task_key: String,
    pub domain: String,
    pub expression: String,
    pub source_kind: String,
    pub artifact_key: String,
    pub suite_name: String,
    pub priority: f64,
    pub heldout: bool,
    pub status: String,
    pub attempts: i64,
    pub successes: i64,
    pub last_result: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SnapshotRecord {
    pub created_at: DateTime<Utc>,
    pub scope: String,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct SnapshotArchiveReport {
    pub archived_rows: usize,
    pub deleted_rows: usize,
    pub scopes_touched: usize,
    pub vacuumed: bool,
    pub archive_dir: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GroundedSummary {
    pub tasks: i64,
    pub successes: i64,
    pub success_rate: f64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FrontierTask {
    pub task_key: String,
    pub domain: String,
    pub expression: String,
    pub source_kind: String,
    pub artifact_key: Option<String>,
    pub difficulty: f64,
    pub fail_count: i64,
    pub last_fail_at: DateTime<Utc>,
    pub next_retry_at: DateTime<Utc>,
    pub scaffold_level: i64,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StrategyScore {
    pub strategy_key: String,
    pub domain: String,
    pub difficulty_bucket: f64,
    pub attempts: i64,
    pub successes: i64,
    pub transfer_wins: i64,
    pub avg_energy_gain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RetentionSummary {
    pub due_items: i64,
    pub retained_items: i64,
    pub retention_rate: f64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SourceReuseRow {
    pub source_kind: String,
    pub artifacts: i64,
    pub verified: i64,
    pub reused_in_solving: i64,
    pub heldout_target_wins: i64,
    pub heldout_target_tests: i64,
    pub free_solve_gain: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RescueRow {
    pub domain: String,
    pub rescue_source: String,
    pub attempts: i64,
    pub rescues: i64,
    pub rescue_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskQueueSummary {
    pub pending: i64,
    pub running: i64,
    pub done: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SourceTaskCount {
    pub source_kind: String,
    pub pending: i64,
    pub running: i64,
    pub done: i64,
    pub failed: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DomainLiveRateRow {
    pub domain: String,
    pub total_episodes: i64,
    pub solved_episodes: i64,
    pub solve_rate: f64,
    pub pending_tasks: i64,
    pub running_tasks: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransferSuiteRow {
    pub suite_name: String,
    pub source_domain: String,
    pub target_domain: String,
    pub runs: i64,
    pub wins: i64,
    pub tests: i64,
    pub verified_pass_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TaskResultUpdate {
    pub task_key: String,
    pub solved: bool,
    pub status: String,
    pub result: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct StrategyOutcomeUpdate {
    pub strategy_key: String,
    pub domain: String,
    pub difficulty: f64,
    pub success: bool,
    pub energy_gain: f64,
}

pub struct LearningRepo<'a> {
    db: &'a Db,
}

const EXACT_PENDING_REPLAY_COOLDOWN_MINUTES: i64 = 120;
const EXACT_PENDING_REPLAY_THRESHOLD: i64 = 3;
const SUCCESSFUL_HELDOUT_REPLAY_COOLDOWN_MINUTES: i64 = 240;
const REPLAY_SENSITIVE_ATTEMPT_COOLDOWN_MINUTES: i64 = 240;

fn acquisition_replay_source(source_kind: &str) -> bool {
    matches!(source_kind, "dataset" | "book" | "wikipedia")
}

fn replay_sensitive_source(source_kind: &str) -> bool {
    acquisition_replay_source(source_kind)
        || matches!(
            source_kind,
            "retention_review"
                | "grounded_review"
                | "uncertainty_reduction"
                | "contradiction_probe"
                | "transfer_probe"
        )
}

impl<'a> LearningRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    pub fn write_run_marker(&self, marker: &RunMarker) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO runtime_runs (role, pid, code_version, status, booted_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                marker.role.as_str(),
                marker.pid,
                marker.code_version,
                marker.status,
                marker.booted_at.to_rfc3339(),
                marker.updated_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    pub fn upsert_heartbeat(&self, heartbeat: &RuntimeHeartbeat) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO runtime_heartbeats (role, pid, code_version, status, healthy, updated_at, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)
             ON CONFLICT (role) DO UPDATE SET
                pid = excluded.pid,
                code_version = excluded.code_version,
                status = excluded.status,
                healthy = excluded.healthy,
                updated_at = excluded.updated_at,
                payload_json = excluded.payload_json",
            params![
                heartbeat.role.as_str(),
                heartbeat.pid,
                heartbeat.code_version,
                heartbeat.status,
                heartbeat.healthy as i32,
                heartbeat.updated_at.to_rfc3339(),
                serde_json::to_string(&heartbeat.payload)?,
            ],
        )?;
        Ok(())
    }

    pub fn latest_heartbeat(&self, role: RuntimeRole) -> Result<Option<RuntimeHeartbeat>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT role, pid, code_version, status, healthy, updated_at, payload_json
             FROM runtime_heartbeats WHERE role = ?1",
        )?;
        let row = stmt
            .query_row([role.as_str()], |r| {
                let role_str: String = r.get(0)?;
                let updated_at: String = r.get(5)?;
                let payload_json: String = r.get(6)?;
                Ok(RuntimeHeartbeat {
                    role: role_str.parse().unwrap_or(RuntimeRole::Daemon),
                    pid: r.get(1)?,
                    code_version: r.get(2)?,
                    status: r.get(3)?,
                    healthy: r.get::<_, i32>(4)? != 0,
                    updated_at: parse_dt(&updated_at)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })
            .ok();
        Ok(row)
    }

    pub fn save_snapshot(&self, scope: &str, payload: &Value) -> Result<()> {
        let payload_json = serde_json::to_string(payload)?;
        self.db.conn().execute(
            "INSERT INTO learning_snapshots (scope, payload_json) VALUES (?1, ?2)",
            params![scope, payload_json],
        )?;
        self.prune_snapshot_scope(scope, snapshot_retention(scope))?;
        Ok(())
    }

    pub fn archive_and_prune_snapshots(
        &self,
        keep_default: i64,
        vacuum: bool,
    ) -> Result<SnapshotArchiveReport> {
        if self.db.path() == Path::new(":memory:") {
            return Ok(SnapshotArchiveReport::default());
        }
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT DISTINCT scope
             FROM learning_snapshots
             ORDER BY scope ASC",
        )?;
        let scopes = stmt
            .query_map([], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let mut report = SnapshotArchiveReport {
            archive_dir: self
                .snapshot_archive_root()
                .map(|dir| dir.display().to_string()),
            ..SnapshotArchiveReport::default()
        };
        for scope in scopes {
            let keep = snapshot_retention(scope.as_str()).max(keep_default);
            let scope_report = self.prune_snapshot_scope(scope.as_str(), keep)?;
            if scope_report.archived_rows > 0 || scope_report.deleted_rows > 0 {
                report.scopes_touched += 1;
                report.archived_rows += scope_report.archived_rows;
                report.deleted_rows += scope_report.deleted_rows;
            }
        }
        if vacuum && report.deleted_rows > 0 {
            self.db.conn().execute_batch("VACUUM")?;
            report.vacuumed = true;
        }
        Ok(report)
    }

    fn prune_snapshot_scope(&self, scope: &str, keep: i64) -> Result<SnapshotArchiveReport> {
        if self.db.path() == Path::new(":memory:") || keep < 0 {
            return Ok(SnapshotArchiveReport::default());
        }
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, created_at, payload_json
             FROM learning_snapshots
             WHERE scope = ?1
             ORDER BY id DESC
             LIMIT -1 OFFSET ?2",
        )?;
        let rows = stmt
            .query_map(params![scope, keep], |r| {
                Ok((
                    r.get::<_, i64>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if rows.is_empty() {
            return Ok(SnapshotArchiveReport::default());
        }

        self.archive_snapshot_rows(scope, &rows)?;

        let ids = rows
            .iter()
            .map(|(id, _, _)| id.to_string())
            .collect::<Vec<_>>();
        let mut deleted_rows = 0usize;
        for chunk in ids.chunks(256) {
            let placeholders = std::iter::repeat_n("?", chunk.len())
                .collect::<Vec<_>>()
                .join(",");
            let sql = format!("DELETE FROM learning_snapshots WHERE id IN ({placeholders})");
            deleted_rows += self
                .db
                .conn()
                .execute(&sql, params_from_iter(chunk.iter().map(|id| id.as_str())))?;
        }

        Ok(SnapshotArchiveReport {
            archived_rows: rows.len(),
            deleted_rows,
            scopes_touched: 1,
            vacuumed: false,
            archive_dir: self
                .snapshot_archive_root()
                .map(|dir| dir.display().to_string()),
        })
    }

    fn archive_snapshot_rows(&self, scope: &str, rows: &[(i64, String, String)]) -> Result<()> {
        let Some(root) = self.snapshot_archive_root() else {
            return Ok(());
        };
        fs::create_dir_all(&root)?;
        let archive_path = root.join(format!("{}.jsonl", sanitize_snapshot_scope(scope)));
        let file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&archive_path)
            .with_context(|| format!("open snapshot archive {}", archive_path.display()))?;
        let mut writer = BufWriter::new(file);
        for (id, created_at, payload_json) in rows.iter().rev() {
            let payload: Value = serde_json::from_str(payload_json).unwrap_or(Value::Null);
            let line = serde_json::to_string(&json!({
                "id": id,
                "created_at": created_at,
                "scope": scope,
                "payload": payload,
            }))?;
            writer.write_all(line.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
        Ok(())
    }

    fn snapshot_archive_root(&self) -> Option<PathBuf> {
        let db_path = self.db.path();
        if db_path == Path::new(":memory:") {
            return None;
        }
        db_path
            .parent()
            .map(|parent| parent.join("snapshot_archive"))
    }

    pub fn upsert_trainer_stat(&self, key: &str, value: &Value) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO trainer_stats (key, value_json, updated_at)
             VALUES (?1, ?2, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT (key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = excluded.updated_at",
            params![key, serde_json::to_string(value)?],
        )?;
        Ok(())
    }

    pub fn trainer_stat_scalar(&self, key: &str) -> Result<Option<f64>> {
        let mut stmt = self
            .db
            .conn()
            .prepare_cached("SELECT value_json FROM trainer_stats WHERE key = ?1 LIMIT 1")?;
        let value = stmt
            .query_row([key], |r| r.get::<_, String>(0))
            .ok()
            .and_then(|text| serde_json::from_str::<Value>(&text).ok())
            .and_then(|value| value.as_f64());
        Ok(value)
    }

    pub fn trainer_stat_scalars_by_prefix(
        &self,
        prefix: &str,
    ) -> Result<std::collections::HashMap<String, f64>> {
        let like = format!("{prefix}%");
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT key, value_json
             FROM trainer_stats
             WHERE key LIKE ?1",
        )?;
        let rows = stmt
            .query_map([like], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut out = std::collections::HashMap::new();
        for (key, raw) in rows {
            if let Ok(value) = serde_json::from_str::<Value>(&raw) {
                if let Some(score) = value.as_f64() {
                    out.insert(key.trim_start_matches(prefix).to_string(), score);
                }
            }
        }
        Ok(out)
    }

    pub fn latest_snapshot(&self, scope: &str) -> Result<Option<SnapshotRecord>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT created_at, scope, payload_json
             FROM learning_snapshots WHERE scope = ?1
             ORDER BY id DESC LIMIT 1",
        )?;
        let row = stmt
            .query_row([scope], |r| {
                let created_at: String = r.get(0)?;
                let payload_json: String = r.get(2)?;
                Ok(SnapshotRecord {
                    created_at: parse_dt(&created_at)?,
                    scope: r.get(1)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })
            .ok();
        Ok(row)
    }

    /// Return all snapshots whose scope starts with `prefix`, most-recent first.
    pub fn snapshots_with_prefix(&self, prefix: &str) -> Result<Vec<serde_json::Value>> {
        let like = format!("{prefix}%");
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT payload_json FROM learning_snapshots WHERE scope LIKE ?1 ORDER BY id DESC",
        )?;
        let rows = stmt
            .query_map(params![like], |r| r.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows
            .into_iter()
            .filter_map(|s| serde_json::from_str(&s).ok())
            .collect())
    }

    pub fn recent_snapshots(&self, scope: &str, limit: i64) -> Result<Vec<SnapshotRecord>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT created_at, scope, payload_json
             FROM learning_snapshots
             WHERE scope = ?1
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let mut rows = stmt
            .query_map(params![scope, limit], |r| {
                let created_at: String = r.get(0)?;
                let payload_json: String = r.get(2)?;
                Ok(SnapshotRecord {
                    created_at: parse_dt(&created_at)?,
                    scope: r.get(1)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        rows.reverse();
        Ok(rows)
    }

    pub fn upsert_transfer_event(&self, event: &TransferEvent) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO transfer_events
             (source_domain, target_domain, source_role, proposed_transform, status, verified,
              evaluation_type, heldout_target_wins, heldout_target_tests, delta, verified_at, solve_uuid, metadata_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
             ON CONFLICT (source_domain, target_domain, source_role, proposed_transform, evaluation_type, solve_uuid)
             DO UPDATE SET
                status = excluded.status,
                verified = excluded.verified,
                heldout_target_wins = excluded.heldout_target_wins,
                heldout_target_tests = excluded.heldout_target_tests,
                delta = excluded.delta,
                verified_at = excluded.verified_at,
                metadata_json = excluded.metadata_json",
            params![
                event.source_domain,
                event.target_domain,
                event.source_role,
                event.proposed_transform,
                event.status,
                event.verified as i32,
                event.evaluation_type,
                event.heldout_target_wins,
                event.heldout_target_tests,
                event.delta,
                event.verified_at.map(|d| d.to_rfc3339()),
                event.solve_uuid.clone().unwrap_or_default(),
                serde_json::to_string(&event.metadata)?,
            ],
        )?;
        Ok(())
    }

    pub fn set_transfer_stats(&self, stats: &TransferStats) -> Result<()> {
        self.db.conn().execute(
            "UPDATE transfer_stats SET
                runtime_transfer_attempts = ?1,
                runtime_transfer_successes = ?2,
                verified_transfer_runs = ?3,
                verified_transfer_successes = ?4,
                heldout_target_wins = ?5,
                heldout_target_tests = ?6,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE singleton_id = 1",
            params![
                stats.runtime_transfer_attempts,
                stats.runtime_transfer_successes,
                stats.verified_transfer_runs,
                stats.verified_transfer_successes,
                stats.heldout_target_wins,
                stats.heldout_target_tests,
            ],
        )?;
        Ok(())
    }

    pub fn transfer_stats(&self) -> Result<TransferStats> {
        if let Some(stats) = self.aggregate_transfer_stats_from_events()? {
            return Ok(stats);
        }
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT runtime_transfer_attempts, runtime_transfer_successes,
                    verified_transfer_runs, verified_transfer_successes,
                    heldout_target_wins, heldout_target_tests
             FROM transfer_stats WHERE singleton_id = 1",
        )?;
        let stats = stmt.query_row([], |r| {
            Ok(TransferStats {
                runtime_transfer_attempts: r.get(0)?,
                runtime_transfer_successes: r.get(1)?,
                verified_transfer_runs: r.get(2)?,
                verified_transfer_successes: r.get(3)?,
                heldout_target_wins: r.get(4)?,
                heldout_target_tests: r.get(5)?,
            })
        })?;
        Ok(stats)
    }

    fn aggregate_transfer_stats_from_events(&self) -> Result<Option<TransferStats>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('runtime', 'runtime_event') THEN 1
                    ELSE 0
                END), 0) AS runtime_attempts,
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('runtime', 'runtime_event')
                         AND (ep.solved = 1 OR te.verified = 1) THEN 1
                    ELSE 0
                END), 0) AS runtime_successes,
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('heldout', 'suite_benchmark') THEN 1
                    ELSE 0
                END), 0) AS verified_runs,
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('heldout', 'suite_benchmark')
                         AND te.verified = 1 THEN 1
                    ELSE 0
                END), 0) AS verified_successes,
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('heldout', 'suite_benchmark') THEN te.heldout_target_wins
                    ELSE 0
                END), 0) AS heldout_wins,
                COALESCE(SUM(CASE
                    WHEN te.evaluation_type IN ('heldout', 'suite_benchmark') THEN te.heldout_target_tests
                    ELSE 0
                END), 0) AS heldout_tests
             FROM transfer_events te
             LEFT JOIN episodes ep ON ep.uuid = te.solve_uuid",
        )?;
        let stats = stmt.query_row([], |r| {
            Ok(TransferStats {
                runtime_transfer_attempts: r.get(0)?,
                runtime_transfer_successes: r.get(1)?,
                verified_transfer_runs: r.get(2)?,
                verified_transfer_successes: r.get(3)?,
                heldout_target_wins: r.get(4)?,
                heldout_target_tests: r.get(5)?,
            })
        })?;
        if stats.runtime_transfer_attempts > 0
            || stats.verified_transfer_runs > 0
            || stats.heldout_target_tests > 0
        {
            Ok(Some(stats))
        } else {
            Ok(None)
        }
    }

    pub fn transfer_suite_rows(&self) -> Result<Vec<TransferSuiteRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT source_domain, target_domain, metadata_json, heldout_target_wins, heldout_target_tests
             FROM transfer_events
             WHERE evaluation_type = 'heldout'",
        )?;
        let mut rows = stmt
            .query_map([], |r| {
                let metadata_json: String = r.get(2)?;
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    serde_json::from_str::<Value>(&metadata_json).unwrap_or(Value::Null),
                    r.get::<_, i64>(3)?,
                    r.get::<_, i64>(4)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut grouped: std::collections::BTreeMap<(String, String, String), (i64, i64, i64)> =
            std::collections::BTreeMap::new();
        for (source_domain, target_domain, metadata, wins, tests) in rows.drain(..) {
            let suite_name = metadata
                .get("suite_name")
                .and_then(Value::as_str)
                .unwrap_or("unspecified_suite")
                .to_string();
            let entry = grouped
                .entry((suite_name, source_domain, target_domain))
                .or_insert((0, 0, 0));
            entry.0 += 1;
            entry.1 += wins;
            entry.2 += tests;
        }
        Ok(grouped
            .into_iter()
            .map(
                |((suite_name, source_domain, target_domain), (runs, wins, tests))| {
                    TransferSuiteRow {
                        suite_name,
                        source_domain,
                        target_domain,
                        runs,
                        wins,
                        tests,
                        verified_pass_rate: if tests > 0 {
                            wins as f64 / tests as f64
                        } else {
                            0.0
                        },
                    }
                },
            )
            .collect())
    }

    pub fn upsert_artifact(&self, artifact: &ArtifactRecord) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO acquisition_artifacts
             (artifact_key, domain, source_kind, source_locator, title, verified, priority_boost,
              reused_in_solving, heldout_target_wins, heldout_target_tests, free_solve_gain, payload_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT (artifact_key) DO UPDATE SET
                domain = excluded.domain,
                source_kind = excluded.source_kind,
                source_locator = excluded.source_locator,
                title = excluded.title,
                verified = excluded.verified,
                priority_boost = excluded.priority_boost,
                reused_in_solving = excluded.reused_in_solving,
                heldout_target_wins = excluded.heldout_target_wins,
                heldout_target_tests = excluded.heldout_target_tests,
                free_solve_gain = excluded.free_solve_gain,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at",
            params![
                artifact.artifact_key,
                artifact.domain,
                artifact.source_kind,
                artifact.source_locator,
                artifact.title,
                artifact.verified as i32,
                artifact.priority_boost,
                artifact.reused_in_solving,
                artifact.heldout_target_wins,
                artifact.heldout_target_tests,
                artifact.free_solve_gain,
                serde_json::to_string(&artifact.payload)?,
            ],
        )?;
        Ok(())
    }

    pub fn source_reuse_rows(&self) -> Result<Vec<SourceReuseRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT source_kind,
                    COUNT(*) AS artifacts,
                    SUM(verified) AS verified,
                    SUM(reused_in_solving) AS reused_in_solving,
                    SUM(heldout_target_wins) AS heldout_target_wins,
                    SUM(heldout_target_tests) AS heldout_target_tests,
                    SUM(free_solve_gain) AS free_solve_gain
             FROM acquisition_artifacts
             GROUP BY source_kind
             ORDER BY artifacts DESC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok(SourceReuseRow {
                    source_kind: r.get(0)?,
                    artifacts: r.get(1)?,
                    verified: r.get::<_, Option<i64>>(2)?.unwrap_or(0),
                    reused_in_solving: r.get::<_, Option<i64>>(3)?.unwrap_or(0),
                    heldout_target_wins: r.get::<_, Option<i64>>(4)?.unwrap_or(0),
                    heldout_target_tests: r.get::<_, Option<i64>>(5)?.unwrap_or(0),
                    free_solve_gain: r.get::<_, Option<f64>>(6)?.unwrap_or(0.0),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn verified_artifacts_for_domain(&self, domain: &str) -> Result<Vec<ArtifactSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT artifact_key, domain, source_kind, verified, priority_boost, reused_in_solving
             FROM acquisition_artifacts
             WHERE domain = ?1 AND verified = 1
             ORDER BY priority_boost DESC, reused_in_solving DESC, artifact_key ASC",
        )?;
        let rows = stmt
            .query_map([domain], |r| {
                Ok(ArtifactSummary {
                    artifact_key: r.get(0)?,
                    domain: r.get(1)?,
                    source_kind: r.get(2)?,
                    verified: r.get::<_, i32>(3)? != 0,
                    priority_boost: r.get(4)?,
                    reused_in_solving: r.get(5)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn record_artifact_reuse(
        &self,
        artifact_key: &str,
        solved: bool,
        heldout_target_wins: i64,
        heldout_target_tests: i64,
        free_solve_gain: f64,
    ) -> Result<()> {
        self.db.conn().execute(
            "UPDATE acquisition_artifacts
             SET reused_in_solving = reused_in_solving + 1,
                 heldout_target_wins = heldout_target_wins + ?2,
                 heldout_target_tests = heldout_target_tests + ?3,
                 free_solve_gain = free_solve_gain + ?4,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE artifact_key = ?1",
            params![
                artifact_key,
                if solved { heldout_target_wins } else { 0 },
                heldout_target_tests,
                free_solve_gain,
            ],
        )?;
        Ok(())
    }

    pub fn upsert_learning_task(&self, task: &LearningTask) -> Result<()> {
        if task.status == "pending" {
            if self.pending_task_replay_cooldown_hit(task)? {
                return Ok(());
            }
            let existing = self
                .db
                .conn()
                .query_row(
                    "SELECT task_key
                 FROM learning_tasks
                 WHERE domain = ?1
                   AND expression = ?2
                   AND status IN ('pending', 'running')
                   AND task_key != ?3
                 ORDER BY priority DESC, updated_at DESC
                 LIMIT 1",
                    params![task.domain, task.expression, task.task_key],
                    |r| r.get::<_, String>(0),
                )
                .ok();
            if let Some(existing_key) = existing {
                self.db.conn().execute(
                    "UPDATE learning_tasks
                     SET priority = MAX(priority, ?2),
                         heldout = MAX(heldout, ?3),
                         updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                     WHERE task_key = ?1",
                    params![existing_key, task.priority, task.heldout as i32],
                )?;
                return Ok(());
            }
        }
        self.db.conn().execute(
            "INSERT INTO learning_tasks
             (task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT (task_key) DO UPDATE SET
                domain = excluded.domain,
                expression = excluded.expression,
                source_kind = excluded.source_kind,
                artifact_key = excluded.artifact_key,
                suite_name = excluded.suite_name,
                priority = MAX(learning_tasks.priority, excluded.priority),
                heldout = MAX(learning_tasks.heldout, excluded.heldout),
                status = CASE
                    WHEN excluded.status = 'pending'
                     AND learning_tasks.status IN ('done', 'failed', 'running')
                    THEN learning_tasks.status
                    ELSE excluded.status
                END,
                attempts = CASE
                    WHEN excluded.status = 'pending'
                     AND learning_tasks.status IN ('done', 'failed', 'running')
                    THEN learning_tasks.attempts
                    ELSE excluded.attempts
                END,
                successes = CASE
                    WHEN excluded.status = 'pending'
                     AND learning_tasks.status IN ('done', 'failed', 'running')
                    THEN learning_tasks.successes
                    ELSE excluded.successes
                END,
                last_result_json = CASE
                    WHEN excluded.status = 'pending'
                     AND learning_tasks.status IN ('done', 'failed', 'running')
                    THEN learning_tasks.last_result_json
                    ELSE excluded.last_result_json
                END,
                updated_at = excluded.updated_at",
            params![
                task.task_key,
                task.domain,
                task.expression,
                task.source_kind,
                task.artifact_key,
                task.suite_name,
                task.priority,
                task.heldout as i32,
                task.status,
                task.attempts,
                task.successes,
                serde_json::to_string(&task.last_result)?,
            ],
        )?;
        Ok(())
    }

    pub fn pending_task_replay_cooldown_hit(&self, task: &LearningTask) -> Result<bool> {
        if task.status != "pending" || task.source_kind == "file_learning" {
            return Ok(false);
        }
        let recent_attempts = self.recent_expression_attempt_count(
            &task.domain,
            &task.expression,
            EXACT_PENDING_REPLAY_COOLDOWN_MINUTES,
        )?;
        if recent_attempts >= EXACT_PENDING_REPLAY_THRESHOLD {
            return Ok(true);
        }
        if replay_sensitive_source(&task.source_kind) {
            let canonical_attempts = self.recent_canonical_expression_count(
                &task.domain,
                &task.expression,
                REPLAY_SENSITIVE_ATTEMPT_COOLDOWN_MINUTES,
                false,
            )?;
            if canonical_attempts >= EXACT_PENDING_REPLAY_THRESHOLD {
                return Ok(true);
            }
        }
        Ok(self.recent_success_cooldown_hit(task)?)
    }

    fn recent_success_cooldown_hit(&self, task: &LearningTask) -> Result<bool> {
        if !task.heldout || !replay_sensitive_source(&task.source_kind) {
            return Ok(false);
        }
        let recent_successes = self.recent_expression_success_count(
            &task.domain,
            &task.expression,
            SUCCESSFUL_HELDOUT_REPLAY_COOLDOWN_MINUTES,
        )?;
        if recent_successes >= 1 {
            return Ok(true);
        }
        let canonical = canonical_replay_expression(&task.expression);
        if canonical.is_empty() || canonical == normalize_learning_expression(&task.expression) {
            return Ok(false);
        }
        let canonical_successes = self.recent_canonical_expression_count(
            &task.domain,
            &task.expression,
            SUCCESSFUL_HELDOUT_REPLAY_COOLDOWN_MINUTES,
            true,
        )?;
        Ok(canonical_successes >= 1)
    }

    fn recent_canonical_expression_count(
        &self,
        domain: &str,
        expression: &str,
        minutes: i64,
        solved_only: bool,
    ) -> Result<i64> {
        let canonical = canonical_replay_expression(expression);
        if canonical.is_empty() {
            return Ok(0);
        }
        let window = format!("-{minutes} minutes");
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT problem, solved
             FROM episodes
             WHERE domain = ?1
               AND created_at >= datetime('now', ?2)",
        )?;
        let rows = stmt.query_map(params![domain, window], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, bool>(1)?))
        })?;
        let mut count = 0i64;
        for row in rows {
            let (problem, solved) = row?;
            if solved_only && !solved {
                continue;
            }
            if canonical_replay_expression(&problem) == canonical {
                count += 1;
            }
        }
        Ok(count)
    }

    pub fn recent_expression_attempt_count(
        &self,
        domain: &str,
        expression: &str,
        minutes: i64,
    ) -> Result<i64> {
        let normalized = normalize_learning_expression(expression);
        if normalized.is_empty() {
            return Ok(0);
        }
        let window = format!("-{minutes} minutes");
        Ok(self.db.conn().query_row(
            "SELECT COUNT(*)
             FROM episodes
             WHERE domain = ?1
               AND created_at >= datetime('now', ?2)
               AND lower(trim(problem)) = ?3",
            params![domain, window, normalized],
            |r| r.get(0),
        )?)
    }

    pub fn recent_expression_success_count(
        &self,
        domain: &str,
        expression: &str,
        minutes: i64,
    ) -> Result<i64> {
        let normalized = normalize_learning_expression(expression);
        if normalized.is_empty() {
            return Ok(0);
        }
        let window = format!("-{minutes} minutes");
        Ok(self.db.conn().query_row(
            "SELECT COUNT(*)
             FROM episodes
             WHERE domain = ?1
               AND solved = 1
               AND created_at >= datetime('now', ?2)
               AND lower(trim(problem)) = ?3",
            params![domain, window, normalized],
            |r| r.get(0),
        )?)
    }

    pub fn learning_task(&self, task_key: &str) -> Result<Option<LearningTask>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT 
                task_key, domain, expression, source_kind, artifact_key,
                suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks WHERE task_key = ?1",
        )?;
        let mut rows = stmt.query_map([task_key], |row| {
            Ok(LearningTask {
                task_key: row.get(0)?,
                domain: row.get(1)?,
                expression: row.get(2)?,
                source_kind: row.get(3)?,
                artifact_key: row.get(4)?,
                suite_name: row.get(5)?,
                priority: row.get(6)?,
                heldout: row.get(7)?,
                status: row.get(8)?,
                attempts: row.get(9)?,
                successes: row.get(10)?,
                last_result: {
                    let raw: String = row.get(11)?;
                    serde_json::from_str(&raw).unwrap_or(Value::Null)
                },
            })
        })?;
        if let Some(row) = rows.next() {
            Ok(Some(row?))
        } else {
            Ok(None)
        }
    }

    pub fn pending_learning_tasks(&self, limit: i64) -> Result<Vec<LearningTask>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks
             WHERE status = 'pending'
             ORDER BY priority DESC, created_at ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |r| {
                let last_result_json: String = r.get(11)?;
                Ok(LearningTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    suite_name: r.get(5)?,
                    priority: r.get(6)?,
                    heldout: r.get::<_, i32>(7)? != 0,
                    status: r.get(8)?,
                    attempts: r.get(9)?,
                    successes: r.get(10)?,
                    last_result: serde_json::from_str(&last_result_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn pending_learning_tasks_excluding_sources(
        &self,
        limit: i64,
        excluded_sources: &[String],
    ) -> Result<Vec<LearningTask>> {
        if excluded_sources.is_empty() {
            return self.pending_learning_tasks(limit);
        }

        let placeholders = (0..excluded_sources.len())
            .map(|_| "?")
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks
             WHERE status = 'pending' AND source_kind NOT IN ({})
             ORDER BY priority DESC, created_at ASC
             LIMIT ?{}",
            placeholders,
            excluded_sources.len() + 1,
        );
        let mut stmt = self.db.conn().prepare_cached(&sql)?;
        let mut args: Vec<String> = excluded_sources.to_vec();
        args.push(limit.to_string());
        let rows = stmt
            .query_map(params_from_iter(args.iter()), |r| {
                let last_result_json: String = r.get(11)?;
                Ok(LearningTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    suite_name: r.get(5)?,
                    priority: r.get(6)?,
                    heldout: r.get::<_, i32>(7)? != 0,
                    status: r.get(8)?,
                    attempts: r.get(9)?,
                    successes: r.get(10)?,
                    last_result: serde_json::from_str(&last_result_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn pending_tasks_by_domain_excluding_sources(
        &self,
        domain: &str,
        limit: i64,
        excluded_sources: &[String],
    ) -> Result<Vec<LearningTask>> {
        if excluded_sources.is_empty() {
            return self.pending_tasks_by_domain(domain, limit);
        }

        let placeholders = (0..excluded_sources.len())
            .map(|_| "?")
            .collect::<Vec<_>>()
            .join(", ");
        let sql = format!(
            "SELECT task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks
             WHERE status = 'pending' AND domain = ?1 AND source_kind NOT IN ({})
             ORDER BY priority DESC, created_at ASC
             LIMIT ?{}",
            placeholders,
            excluded_sources.len() + 2,
        );
        let mut stmt = self.db.conn().prepare_cached(&sql)?;
        let mut args = vec![domain.to_string()];
        args.extend(excluded_sources.iter().cloned());
        args.push(limit.to_string());
        let rows = stmt
            .query_map(params_from_iter(args.iter()), |r| {
                let last_result_json: String = r.get(11)?;
                Ok(LearningTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    suite_name: r.get(5)?,
                    priority: r.get(6)?,
                    heldout: r.get::<_, i32>(7)? != 0,
                    status: r.get(8)?,
                    attempts: r.get(9)?,
                    successes: r.get(10)?,
                    last_result: serde_json::from_str(&last_result_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn pending_tasks_by_domain(&self, domain: &str, limit: i64) -> Result<Vec<LearningTask>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks
             WHERE status = 'pending' AND domain = ?1
             ORDER BY priority DESC, created_at ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![domain, limit], |r| {
                let last_result_json: String = r.get(11)?;
                Ok(LearningTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    suite_name: r.get(5)?,
                    priority: r.get(6)?,
                    heldout: r.get::<_, i32>(7)? != 0,
                    status: r.get(8)?,
                    attempts: r.get(9)?,
                    successes: r.get(10)?,
                    last_result: serde_json::from_str(&last_result_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn pending_tasks_by_source(
        &self,
        source_kind: &str,
        limit: i64,
    ) -> Result<Vec<LearningTask>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT task_key, domain, expression, source_kind, artifact_key, suite_name, priority, heldout, status, attempts, successes, last_result_json
             FROM learning_tasks
             WHERE status = 'pending' AND source_kind = ?1
             ORDER BY priority DESC, created_at ASC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![source_kind, limit], |r| {
                let last_result_json: String = r.get(11)?;
                Ok(LearningTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    suite_name: r.get(5)?,
                    priority: r.get(6)?,
                    heldout: r.get::<_, i32>(7)? != 0,
                    status: r.get(8)?,
                    attempts: r.get(9)?,
                    successes: r.get(10)?,
                    last_result: serde_json::from_str(&last_result_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn source_task_counts(&self, limit: i64) -> Result<Vec<SourceTaskCount>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT source_kind,
                    SUM(CASE WHEN status = 'pending' THEN 1 ELSE 0 END) AS pending,
                    SUM(CASE WHEN status = 'running' THEN 1 ELSE 0 END) AS running,
                    SUM(CASE WHEN status = 'done' THEN 1 ELSE 0 END) AS done,
                    SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS failed
             FROM learning_tasks
             GROUP BY source_kind
             ORDER BY pending DESC, failed DESC, source_kind ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |row| {
                Ok(SourceTaskCount {
                    source_kind: row.get(0)?,
                    pending: row.get::<_, Option<i64>>(1)?.unwrap_or(0),
                    running: row.get::<_, Option<i64>>(2)?.unwrap_or(0),
                    done: row.get::<_, Option<i64>>(3)?.unwrap_or(0),
                    failed: row.get::<_, Option<i64>>(4)?.unwrap_or(0),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn artifact_records_for_domain(
        &self,
        domain: &str,
        limit: i64,
    ) -> Result<Vec<ArtifactRecord>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT artifact_key, domain, source_kind, source_locator, title, verified,
                    priority_boost, reused_in_solving, heldout_target_wins, heldout_target_tests,
                    free_solve_gain, payload_json
             FROM acquisition_artifacts
             WHERE domain = ?1 AND verified = 1
             ORDER BY heldout_target_wins DESC, reused_in_solving DESC, updated_at DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![domain, limit], |row| {
                let payload_json: String = row.get(11)?;
                Ok(ArtifactRecord {
                    artifact_key: row.get(0)?,
                    domain: row.get(1)?,
                    source_kind: row.get(2)?,
                    source_locator: row.get(3)?,
                    title: row.get(4)?,
                    verified: row.get::<_, i32>(5)? != 0,
                    priority_boost: row.get(6)?,
                    reused_in_solving: row.get(7)?,
                    heldout_target_wins: row.get(8)?,
                    heldout_target_tests: row.get(9)?,
                    free_solve_gain: row.get(10)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn reprioritize_learning_tasks(&self) -> Result<()> {
        let reuse_rows = self.source_reuse_rows()?;
        let mut source_scores = std::collections::HashMap::new();
        for row in reuse_rows {
            let score = if row.verified > 0 {
                row.free_solve_gain
                    + row.reused_in_solving as f64
                    + (row.heldout_target_wins as f64 * 0.5)
            } else {
                0.0
            };
            source_scores.insert(row.source_kind, score);
        }
        let source_priors = self.trainer_stat_scalars_by_prefix("source_expected_gain::")?;
        let domain_priors = self.trainer_stat_scalars_by_prefix("domain_expected_gain::")?;
        let mut concept_stmt = self.db.conn().prepare_cached(
            "SELECT domain, COUNT(*) AS concept_count
             FROM concepts
             GROUP BY domain",
        )?;
        let concept_rows = concept_stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let concept_counts = concept_rows
            .into_iter()
            .collect::<std::collections::HashMap<_, _>>();

        let mut stmt = self.db.conn().prepare_cached(
            "SELECT lt.task_key,
                    lt.domain,
                    lt.source_kind,
                    lt.heldout,
                    lt.attempts,
                    lt.successes,
                    COALESCE(aa.priority_boost, 0.0) AS artifact_priority,
                    COALESCE(aa.verified, 0) AS artifact_verified,
                    COALESCE(aa.payload_json, 'null') AS artifact_payload
             FROM learning_tasks lt
             LEFT JOIN acquisition_artifacts aa
               ON aa.artifact_key = lt.artifact_key
             WHERE status IN ('pending', 'failed')",
        )?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, i32>(3)? != 0,
                    r.get::<_, i64>(4)?,
                    r.get::<_, i64>(5)?,
                    r.get::<_, f64>(6)?,
                    r.get::<_, i32>(7)? != 0,
                    r.get::<_, String>(8)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (
            task_key,
            domain,
            source_kind,
            heldout,
            attempts,
            successes,
            artifact_priority,
            artifact_verified,
            artifact_payload,
        ) in rows
        {
            let artifact_payload: Value =
                serde_json::from_str(&artifact_payload).unwrap_or(Value::Null);
            let weak_domain_boost = match domain.as_str() {
                "mathematics" | "physics" | "chemistry" | "technology" | "word_problems"
                | "code" | "knowledge" | "encyclopedia" => 1.0,
                _ => 0.2,
            };
            let heldout_boost = if heldout { 0.75 } else { 0.0 };
            let source_score = source_scores.get(&source_kind).copied().unwrap_or(0.0);
            let source_prior = source_priors.get(&source_kind).copied().unwrap_or(0.0);
            let domain_prior = domain_priors.get(&domain).copied().unwrap_or(0.0);
            let concept_boost =
                concept_counts.get(&domain).copied().unwrap_or(0).min(12) as f64 * 0.05;
            let reliability = if attempts > 0 {
                successes as f64 / attempts as f64
            } else {
                0.5
            };
            let boredom_penalty = if successes > 10 { -1000.0 } else { 0.0 };
            let source_multiplier = match source_kind.as_str() {
                // Frontier sources should compete, not dominate by presence alone.
                "file_learning" => 1.15,
                "hard_problem" => 1.08,
                _ => 1.0,
            };
            let failed_frontier_boost = if attempts > 0 && successes == 0 {
                if symbolic_bias_domain(&domain) {
                    0.15
                } else {
                    1.2
                }
            } else {
                0.0
            };
            let symbolic_frontier_penalty = if symbolic_bias_domain(&domain)
                && matches!(source_kind.as_str(), "file_learning" | "hard_problem")
            {
                -2.8
            } else {
                0.0
            };
            let verification = artifact_payload
                .get("verification")
                .and_then(Value::as_str)
                .unwrap_or("");
            let candidate_kind = artifact_payload
                .get("candidate_kind")
                .and_then(Value::as_str)
                .unwrap_or("");
            let verification_boost = if artifact_verified {
                match candidate_kind {
                    "inconsistency" => 1.25,
                    "analogy" => 1.1,
                    "procedure" => 0.9,
                    "relation" => 0.75,
                    "causal_claim" => 1.05,
                    _ => 0.5,
                }
            } else if verification == "blocked" {
                -1.25
            } else {
                0.0
            };
            let base_priority = weak_domain_boost
                + heldout_boost
                + source_score
                + source_prior
                + domain_prior
                + artifact_priority
                + verification_boost
                + concept_boost
                + (1.0 - reliability)
                + failed_frontier_boost
                + symbolic_frontier_penalty
                + boredom_penalty;
            let priority = (base_priority * source_multiplier).max(0.001);
            self.db.conn().execute(
                "UPDATE learning_tasks
                 SET priority = ?2,
                     updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE task_key = ?1",
                params![task_key, priority],
            )?;
        }
        Ok(())
    }

    pub fn set_learning_task_status(&self, task_key: &str, status: &str) -> Result<()> {
        self.db.conn().execute(
            "UPDATE learning_tasks
             SET status = ?2,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE task_key = ?1",
            params![task_key, status],
        )?;
        Ok(())
    }

    pub fn set_learning_tasks_status(&self, task_keys: &[String], status: &str) -> Result<()> {
        if task_keys.is_empty() {
            return Ok(());
        }
        self.db
            .conn()
            .execute_batch("BEGIN IMMEDIATE TRANSACTION")?;
        let result = (|| -> Result<()> {
            let mut stmt = self.db.conn().prepare_cached(
                "UPDATE learning_tasks
                 SET status = ?2,
                     updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE task_key = ?1",
            )?;
            for task_key in task_keys {
                stmt.execute(params![task_key, status])?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.db.conn().execute_batch("COMMIT")?;
                Ok(())
            }
            Err(err) => {
                let _ = self.db.conn().execute_batch("ROLLBACK");
                Err(err)
            }
        }
    }

    pub fn requeue_running_tasks(&self, reason: &Value) -> Result<usize> {
        let reason_json = serde_json::to_string(reason)?;
        let updated = self.db.conn().execute(
            "UPDATE learning_tasks
             SET status = 'pending',
                 last_result_json = ?1,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE status = 'running'",
            params![reason_json],
        )?;
        Ok(updated)
    }

    pub fn mark_learning_tasks_obsolete(&self, task_keys: &[String], reason: &Value) -> Result<()> {
        if task_keys.is_empty() {
            return Ok(());
        }
        let reason_json = serde_json::to_string(reason)?;
        self.db
            .conn()
            .execute_batch("BEGIN IMMEDIATE TRANSACTION")?;
        let result = (|| -> Result<()> {
            let mut stmt = self.db.conn().prepare_cached(
                "UPDATE learning_tasks
                 SET status = 'obsolete',
                     last_result_json = ?2,
                     updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE task_key = ?1",
            )?;
            for task_key in task_keys {
                stmt.execute(params![task_key, reason_json])?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.db.conn().execute_batch("COMMIT")?;
                Ok(())
            }
            Err(err) => {
                let _ = self.db.conn().execute_batch("ROLLBACK");
                Err(err)
            }
        }
    }

    pub fn record_task_result(
        &self,
        task_key: &str,
        solved: bool,
        status: &str,
        result: &Value,
    ) -> Result<()> {
        self.db.conn().execute(
            "UPDATE learning_tasks
             SET status = ?2,
                 attempts = attempts + 1,
                 successes = successes + ?3,
                 last_result_json = ?4,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE task_key = ?1",
            params![
                task_key,
                status,
                if solved { 1 } else { 0 },
                serde_json::to_string(result)?
            ],
        )?;
        Ok(())
    }

    pub fn record_task_results_batch(&self, updates: &[TaskResultUpdate]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        self.db
            .conn()
            .execute_batch("BEGIN IMMEDIATE TRANSACTION")?;
        let result = (|| -> Result<()> {
            let mut stmt = self.db.conn().prepare_cached(
                "UPDATE learning_tasks
                 SET status = ?2,
                     attempts = attempts + 1,
                     successes = successes + ?3,
                     last_result_json = ?4,
                     updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
                 WHERE task_key = ?1",
            )?;
            for update in updates {
                stmt.execute(params![
                    update.task_key,
                    update.status,
                    if update.solved { 1 } else { 0 },
                    serde_json::to_string(&update.result)?,
                ])?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.db.conn().execute_batch("COMMIT")?;
                Ok(())
            }
            Err(err) => {
                let _ = self.db.conn().execute_batch("ROLLBACK");
                Err(err)
            }
        }
    }

    pub fn task_queue_summary(&self) -> Result<TaskQueueSummary> {
        let count_for = |status: &str| -> Result<i64> {
            Ok(self.db.conn().query_row(
                "SELECT COUNT(*) FROM learning_tasks WHERE status = ?1",
                [status],
                |r| r.get(0),
            )?)
        };
        Ok(TaskQueueSummary {
            pending: count_for("pending")?,
            running: count_for("running")?,
            done: count_for("done")?,
        })
    }

    pub fn live_domain_rates(&self, limit: i64) -> Result<Vec<DomainLiveRateRow>> {
        let mut pending_by_domain = std::collections::HashMap::<String, (i64, i64)>::new();
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, status, COUNT(*) AS count
             FROM learning_tasks
             WHERE status IN ('pending', 'running')
             GROUP BY domain, status",
        )?;
        for row in stmt.query_map([], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, i64>(2)?,
            ))
        })? {
            let (domain, status, count) = row?;
            let entry = pending_by_domain.entry(domain).or_insert((0, 0));
            match status.as_str() {
                "pending" => entry.0 += count,
                "running" => entry.1 += count,
                _ => {}
            }
        }

        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain,
                    COUNT(*) AS total_episodes,
                    SUM(CASE WHEN solved = 1 THEN 1 ELSE 0 END) AS solved_episodes
             FROM episodes
             GROUP BY domain
             ORDER BY total_episodes DESC, domain ASC
             LIMIT ?1",
        )?;
        let mut rows = stmt
            .query_map([limit], |r| {
                let domain: String = r.get(0)?;
                let total_episodes: i64 = r.get(1)?;
                let solved_episodes: i64 = r.get::<_, Option<i64>>(2)?.unwrap_or(0);
                Ok((domain, total_episodes, solved_episodes))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        if rows.is_empty() {
            // Fall back to task domains so the scheduler still has signal on a cold start.
            let mut task_domains: Vec<(String, i64)> = pending_by_domain
                .iter()
                .map(|(domain, (pending, running))| (domain.clone(), *pending + *running))
                .collect();
            task_domains.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            rows = task_domains
                .into_iter()
                .take(limit.max(0) as usize)
                .map(|(domain, _)| (domain, 0, 0))
                .collect();
        }

        Ok(rows
            .into_iter()
            .map(|(domain, total_episodes, solved_episodes)| {
                let (pending_tasks, running_tasks) =
                    pending_by_domain.get(&domain).copied().unwrap_or((0, 0));
                DomainLiveRateRow {
                    domain,
                    total_episodes,
                    solved_episodes,
                    solve_rate: if total_episodes > 0 {
                        solved_episodes as f64 / total_episodes as f64
                    } else {
                        0.0
                    },
                    pending_tasks,
                    running_tasks,
                }
            })
            .collect())
    }

    pub fn record_rescue(&self, domain: &str, rescue_source: &str, success: bool) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO rescue_stats (domain, rescue_source, attempts, rescues, updated_at)
             VALUES (?1, ?2, 1, ?3, strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
             ON CONFLICT (domain, rescue_source) DO UPDATE SET
                attempts = attempts + 1,
                rescues = rescues + excluded.rescues,
                updated_at = excluded.updated_at",
            params![domain, rescue_source, if success { 1 } else { 0 }],
        )?;
        Ok(())
    }

    pub fn rescue_rows(&self) -> Result<Vec<RescueRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, rescue_source, attempts, rescues FROM rescue_stats
             ORDER BY domain ASC, attempts DESC",
        )?;
        let rows = stmt
            .query_map([], |r| {
                let attempts: i64 = r.get(2)?;
                let rescues: i64 = r.get(3)?;
                Ok(RescueRow {
                    domain: r.get(0)?,
                    rescue_source: r.get(1)?,
                    attempts,
                    rescues,
                    rescue_rate: if attempts > 0 {
                        rescues as f64 / attempts as f64
                    } else {
                        0.0
                    },
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn save_grounded_summary(&self, summary: &GroundedSummary) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO grounded_learning (tasks, successes, success_rate, payload_json)
             VALUES (?1, ?2, ?3, ?4)",
            params![
                summary.tasks,
                summary.successes,
                summary.success_rate,
                serde_json::to_string(&summary.payload)?
            ],
        )?;
        Ok(())
    }

    pub fn latest_grounded_summary(&self) -> Result<Option<GroundedSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT tasks, successes, success_rate, payload_json
             FROM grounded_learning ORDER BY id DESC LIMIT 1",
        )?;
        let row = stmt
            .query_row([], |r| {
                let payload_json: String = r.get(3)?;
                Ok(GroundedSummary {
                    tasks: r.get(0)?,
                    successes: r.get(1)?,
                    success_rate: r.get(2)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })
            .ok();
        Ok(row)
    }

    pub fn save_retention_summary(&self, summary: &RetentionSummary) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO retention_summaries (due_items, retained_items, retention_rate, payload_json)
             VALUES (?1, ?2, ?3, ?4)",
            params![summary.due_items, summary.retained_items, summary.retention_rate, serde_json::to_string(&summary.payload)?],
        )?;
        Ok(())
    }

    pub fn latest_retention_summary(&self) -> Result<Option<RetentionSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT due_items, retained_items, retention_rate, payload_json
             FROM retention_summaries ORDER BY id DESC LIMIT 1",
        )?;
        let row = stmt
            .query_row([], |r| {
                let payload_json: String = r.get(3)?;
                Ok(RetentionSummary {
                    due_items: r.get(0)?,
                    retained_items: r.get(1)?,
                    retention_rate: r.get(2)?,
                    payload: serde_json::from_str(&payload_json).unwrap_or(Value::Null),
                })
            })
            .ok();
        Ok(row)
    }

    pub fn grounded_review_summary(&self) -> Result<Option<GroundedSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT
                COALESCE(SUM(attempts), 0),
                COALESCE(SUM(successes), 0)
             FROM learning_tasks
             WHERE source_kind = 'grounded_review'",
        )?;
        let (tasks, successes): (i64, i64) = stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        if tasks == 0 {
            return Ok(None);
        }
        Ok(Some(GroundedSummary {
            tasks,
            successes,
            success_rate: successes as f64 / tasks as f64,
            payload: json!({"source": "learning_tasks", "kind": "grounded_review"}),
        }))
    }

    pub fn semantic_grounding_summary(&self) -> Result<Option<GroundedSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT
                COUNT(*),
                COALESCE(SUM(CASE WHEN solved = 1 THEN 1 ELSE 0 END), 0)
             FROM episodes
             WHERE json_extract(metadata_json, '$.algorithm_used') = 'semantic_grounding'",
        )?;
        let (tasks, successes): (i64, i64) = stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        if tasks == 0 {
            return Ok(None);
        }
        Ok(Some(GroundedSummary {
            tasks,
            successes,
            success_rate: successes as f64 / tasks as f64,
            payload: json!({"source": "episodes", "kind": "semantic_grounding"}),
        }))
    }

    pub fn grounded_learning_summary(&self) -> Result<Option<GroundedSummary>> {
        match (
            self.semantic_grounding_summary()?,
            self.grounded_review_summary()?,
        ) {
            (Some(episodes), Some(tasks)) => Ok(Some(GroundedSummary {
                tasks: episodes.tasks,
                successes: episodes.successes,
                success_rate: episodes.success_rate,
                payload: json!({
                    "source": "episodes",
                    "kind": "semantic_grounding",
                    "task_grounded_review": {
                        "tasks": tasks.tasks,
                        "successes": tasks.successes,
                        "success_rate": tasks.success_rate,
                    },
                }),
            })),
            (Some(episodes), None) => Ok(Some(episodes)),
            (None, Some(tasks)) => Ok(Some(tasks)),
            (None, None) => Ok(None),
        }
    }

    pub fn retention_review_summary(&self) -> Result<Option<RetentionSummary>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT
                COALESCE(SUM(attempts), 0),
                COALESCE(SUM(successes), 0)
             FROM learning_tasks
             WHERE source_kind = 'retention_review'",
        )?;
        let (due_items, retained_items): (i64, i64) =
            stmt.query_row([], |r| Ok((r.get(0)?, r.get(1)?)))?;
        if due_items == 0 {
            return Ok(None);
        }
        Ok(Some(RetentionSummary {
            due_items,
            retained_items,
            retention_rate: retained_items as f64 / due_items as f64,
            payload: json!({"source": "learning_tasks", "kind": "retention_review"}),
        }))
    }

    pub fn learning_overview(&self) -> Result<Value> {
        let transfer = self.transfer_stats()?;
        let source_reuse = self.source_reuse_rows()?;
        let rescue = self.rescue_rows()?;
        let tasks = self.task_queue_summary()?;
        let grounded = self
            .latest_grounded_summary()?
            .or_else(|| self.grounded_learning_summary().ok().flatten());
        let retention = self.latest_retention_summary()?;
        let runtime = self.latest_heartbeat(RuntimeRole::Daemon)?;
        let snapshot = self.latest_snapshot("runtime")?;
        Ok(json!({
            "runtime": runtime,
            "transfer": transfer,
            "source_reuse": source_reuse,
            "transform_rescue": rescue,
            "task_queue": tasks,
            "grounded": grounded,
            "retention": retention,
            "latest_snapshot": snapshot,
        }))
    }

    pub fn runtime_status(&self, role: RuntimeRole) -> Result<Option<RuntimeStatus>> {
        Ok(self.latest_heartbeat(role)?.map(|hb| RuntimeStatus {
            role: hb.role,
            healthy: hb.healthy,
            updated_at: hb.updated_at,
            pid: hb.pid,
            code_version: hb.code_version,
            status: hb.status,
            payload: hb.payload,
        }))
    }

    pub fn upsert_frontier_task(&self, task: &FrontierTask) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO frontier_tasks (
                task_key, domain, expression, source_kind, artifact_key,
                difficulty, fail_count, last_fail_at, next_retry_at,
                scaffold_level, metadata
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
            ON CONFLICT(task_key) DO UPDATE SET
                fail_count = ?7,
                last_fail_at = ?8,
                next_retry_at = ?9,
                scaffold_level = ?10,
                metadata = ?11",
            params![
                task.task_key,
                task.domain,
                task.expression,
                task.source_kind,
                task.artifact_key,
                task.difficulty,
                task.fail_count,
                task.last_fail_at,
                task.next_retry_at,
                task.scaffold_level,
                task.metadata.to_string()
            ],
        )?;
        Ok(())
    }

    pub fn frontier_task(&self, task_key: &str) -> Result<Option<FrontierTask>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT
                task_key, domain, expression, source_kind, artifact_key,
                difficulty, fail_count, last_fail_at, next_retry_at,
                scaffold_level, metadata
             FROM frontier_tasks
             WHERE task_key = ?1",
        )?;
        let row = stmt
            .query_row([task_key], |r| {
                Ok(FrontierTask {
                    task_key: r.get(0)?,
                    domain: r.get(1)?,
                    expression: r.get(2)?,
                    source_kind: r.get(3)?,
                    artifact_key: r.get(4)?,
                    difficulty: r.get(5)?,
                    fail_count: r.get(6)?,
                    last_fail_at: r.get(7)?,
                    next_retry_at: r.get(8)?,
                    scaffold_level: r.get(9)?,
                    metadata: {
                        let raw: String = r.get(10)?;
                        serde_json::from_str(&raw).unwrap_or(Value::Null)
                    },
                })
            })
            .ok();
        Ok(row)
    }

    pub fn pending_frontier_tasks(&self, limit: i64) -> Result<Vec<FrontierTask>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT 
                task_key, domain, expression, source_kind, artifact_key,
                difficulty, fail_count, last_fail_at, next_retry_at,
                scaffold_level, metadata
             FROM frontier_tasks
             WHERE next_retry_at <= ?1
             ORDER BY fail_count DESC, next_retry_at ASC
             LIMIT ?2",
        )?;
        let now = Utc::now();
        let rows = stmt.query_map(params![now, limit], |r| {
            Ok(FrontierTask {
                task_key: r.get(0)?,
                domain: r.get(1)?,
                expression: r.get(2)?,
                source_kind: r.get(3)?,
                artifact_key: r.get(4)?,
                difficulty: r.get(5)?,
                fail_count: r.get(6)?,
                last_fail_at: r.get(7)?,
                next_retry_at: r.get(8)?,
                scaffold_level: r.get(9)?,
                metadata: {
                    let raw: String = r.get(10)?;
                    serde_json::from_str(&raw).unwrap_or(Value::Null)
                },
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn delete_frontier_task(&self, task_key: &str) -> Result<()> {
        self.db
            .conn()
            .execute("DELETE FROM frontier_tasks WHERE task_key = ?1", [task_key])?;
        Ok(())
    }

    pub fn record_strategy_outcome(
        &self,
        strategy_key: &str,
        domain: &str,
        difficulty: f64,
        success: bool,
        energy_gain: f64,
    ) -> Result<()> {
        let bucket = (difficulty * 10.0).round() / 10.0;
        self.db.conn().execute(
            "INSERT INTO strategy_scorecard (
                strategy_key, domain, difficulty_bucket, attempts, successes, avg_energy_gain
            ) VALUES (?1, ?2, ?3, 1, ?4, ?5)
            ON CONFLICT(strategy_key, domain, difficulty_bucket) DO UPDATE SET
                avg_energy_gain = (avg_energy_gain * attempts + ?5) / (attempts + 1),
                successes = successes + ?4,
                attempts = attempts + 1",
            params![
                strategy_key,
                domain,
                bucket,
                if success { 1 } else { 0 },
                energy_gain
            ],
        )?;
        Ok(())
    }

    pub fn record_strategy_outcomes_batch(&self, updates: &[StrategyOutcomeUpdate]) -> Result<()> {
        if updates.is_empty() {
            return Ok(());
        }
        self.db
            .conn()
            .execute_batch("BEGIN IMMEDIATE TRANSACTION")?;
        let result = (|| -> Result<()> {
            let mut stmt = self.db.conn().prepare_cached(
                "INSERT INTO strategy_scorecard (
                    strategy_key, domain, difficulty_bucket, attempts, successes, avg_energy_gain
                ) VALUES (?1, ?2, ?3, 1, ?4, ?5)
                ON CONFLICT(strategy_key, domain, difficulty_bucket) DO UPDATE SET
                    avg_energy_gain = (avg_energy_gain * attempts + ?5) / (attempts + 1),
                    successes = successes + ?4,
                    attempts = attempts + 1",
            )?;
            for update in updates {
                let bucket = (update.difficulty * 10.0).round() / 10.0;
                stmt.execute(params![
                    update.strategy_key,
                    update.domain,
                    bucket,
                    if update.success { 1 } else { 0 },
                    update.energy_gain,
                ])?;
            }
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.db.conn().execute_batch("COMMIT")?;
                Ok(())
            }
            Err(err) => {
                let _ = self.db.conn().execute_batch("ROLLBACK");
                Err(err)
            }
        }
    }

    pub fn frontier_counts(&self) -> Result<(i64, i64)> {
        let conn = self.db.conn();
        let total: i64 = conn.query_row("SELECT COUNT(*) FROM frontier_tasks", [], |r| r.get(0))?;
        let pending: i64 = conn.query_row(
            "SELECT COUNT(*) FROM frontier_tasks WHERE next_retry_at <= ?1",
            params![Utc::now()],
            |r| r.get(0),
        )?;
        Ok((total, pending))
    }

    pub fn strategy_scorecard_summary(&self, limit: i64) -> Result<Vec<Value>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT 
                strategy_key,
                SUM(attempts) as total_attempts,
                SUM(successes) as total_successes,
                AVG(avg_energy_gain) as avg_gain
             FROM strategy_scorecard
             GROUP BY strategy_key
             ORDER BY (CAST(SUM(successes) AS FLOAT) / SUM(attempts)) DESC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map([limit], |r| {
            let attempts: i64 = r.get(1)?;
            let successes: i64 = r.get(2)?;
            Ok(json!({
                "strategy": r.get::<_, String>(0)?,
                "attempts": attempts,
                "successes": successes,
                "win_rate": if attempts > 0 { successes as f64 / attempts as f64 } else { 0.0 },
                "avg_gain": r.get::<_, f64>(3)?,
            }))
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn parse_dt(value: &str) -> rusqlite::Result<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(value)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
        })
}

fn snapshot_retention(scope: &str) -> i64 {
    match scope {
        "runtime"
        | "learning_live"
        | "learning_audit"
        | "dashboard_payload"
        | "runtime_intelligence"
        | "working_memory"
        | "working_attention_training"
        | "world_model_revision"
        | "hypothesis_feedback"
        | "workspace_focus" => 64,
        "workspace_focus_history"
        | "latent_memory"
        | "generalization_eval_verification"
        | "generalization_retention"
        | "candidate_verification"
        | "embeddings_index" => 32,
        "file_learning_import" | "file_learning_folder_import" => 8,
        _ => 16,
    }
}

fn sanitize_snapshot_scope(scope: &str) -> String {
    let mut out = String::with_capacity(scope.len());
    for ch in scope.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "snapshot".to_string()
    } else {
        out
    }
}

fn normalize_learning_expression(expression: &str) -> String {
    expression
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_ascii_lowercase()
}

fn canonical_replay_expression(expression: &str) -> String {
    let mut current = expression.trim().to_string();
    for _ in 0..8 {
        let next = unwrap_replay_prompt(&current);
        if next == current {
            break;
        }
        current = next;
    }
    normalize_learning_expression(&current)
}

fn unwrap_replay_prompt(expression: &str) -> String {
    let trimmed = expression.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("Restate this idea in different words:") {
        return rest.trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("Using evidence, explain why") {
        return rest.trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded relation check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded causal check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded procedure check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded concrete-case check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded critique check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply the same idea to a fresh ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply this ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Explain in words what relationship ") {
        if let Some(core) = rest.strip_suffix(" expresses") {
            return core.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Give a real-world case where ") {
        if let Some(core) = rest.strip_suffix(" matters") {
            return core.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Write the core relationship symbolically for:") {
        return rest.trim().to_string();
    }
    if lower.starts_with("identify the implementation pattern for this ")
        && lower.contains(" in code:")
    {
        if let Some((_, rhs)) = trimmed.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    trimmed.to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{schema::Db, ConceptFormationRepo, ConceptRule, Episode, EpisodesRepo};
    use chrono::Utc;
    use tempfile::tempdir;

    #[test]
    fn repo_roundtrips_transfer_stats_and_heartbeat() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.set_transfer_stats(&TransferStats {
            runtime_transfer_attempts: 3,
            runtime_transfer_successes: 1,
            verified_transfer_runs: 2,
            verified_transfer_successes: 1,
            heldout_target_wins: 4,
            heldout_target_tests: 6,
        })
        .unwrap();
        let stats = repo.transfer_stats().unwrap();
        assert_eq!(stats.runtime_transfer_attempts, 3);

        repo.upsert_heartbeat(&RuntimeHeartbeat {
            role: RuntimeRole::Daemon,
            pid: Some(123),
            code_version: "abc".into(),
            status: "running".into(),
            healthy: true,
            updated_at: Utc::now(),
            payload: json!({"solves_attempted": 10}),
        })
        .unwrap();
        let hb = repo.latest_heartbeat(RuntimeRole::Daemon).unwrap().unwrap();
        assert_eq!(hb.pid, Some(123));
        assert_eq!(hb.status, "running");
    }

    #[test]
    fn transfer_stats_prefer_aggregated_events_when_present() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.set_transfer_stats(&TransferStats::default()).unwrap();

        let solved = Episode::new("technology", "transfer-solved", true);
        let solved_uuid = solved.uuid.to_string();
        EpisodesRepo::new(&db).insert(&solved).unwrap();

        let failed = Episode::new("physics", "transfer-failed", false);
        let failed_uuid = failed.uuid.to_string();
        EpisodesRepo::new(&db).insert(&failed).unwrap();

        repo.upsert_transfer_event(&TransferEvent {
            source_domain: "physics".into(),
            target_domain: "technology".into(),
            source_role: "daemon".into(),
            proposed_transform: "semantic_grounding".into(),
            status: "verified".into(),
            verified: true,
            evaluation_type: "heldout".into(),
            heldout_target_wins: 1,
            heldout_target_tests: 1,
            delta: Some(0.4),
            verified_at: Some(Utc::now()),
            solve_uuid: Some(solved_uuid),
            metadata: json!({"source_kind": "transfer_probe", "solved": true}),
        })
        .unwrap();

        repo.upsert_transfer_event(&TransferEvent {
            source_domain: "chemistry".into(),
            target_domain: "knowledge".into(),
            source_role: "daemon".into(),
            proposed_transform: "semantic_grounding".into(),
            status: "linked".into(),
            verified: false,
            evaluation_type: "heldout".into(),
            heldout_target_wins: 0,
            heldout_target_tests: 1,
            delta: Some(0.0),
            verified_at: None,
            solve_uuid: Some(failed_uuid),
            metadata: json!({"source_kind": "transfer_probe", "solved": false}),
        })
        .unwrap();

        let stats = repo.transfer_stats().unwrap();
        assert_eq!(stats.runtime_transfer_attempts, 0);
        assert_eq!(stats.runtime_transfer_successes, 0);
        assert_eq!(stats.verified_transfer_runs, 2);
        assert_eq!(stats.verified_transfer_successes, 1);
        assert_eq!(stats.heldout_target_wins, 1);
        assert_eq!(stats.heldout_target_tests, 2);
    }

    #[test]
    fn repo_aggregates_reuse_and_rescue_rows() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "a".into(),
            domain: "mathematics".into(),
            source_kind: "dataset".into(),
            source_locator: "gsm8k".into(),
            title: "sample".into(),
            verified: true,
            priority_boost: 1.0,
            reused_in_solving: 2,
            heldout_target_wins: 1,
            heldout_target_tests: 2,
            free_solve_gain: 0.5,
            payload: Value::Null,
        })
        .unwrap();
        repo.record_rescue("mathematics", "general_solver_rescue", true)
            .unwrap();
        let reuse = repo.source_reuse_rows().unwrap();
        let verified = repo.verified_artifacts_for_domain("mathematics").unwrap();
        let rescue = repo.rescue_rows().unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "t1".into(),
            domain: "mathematics".into(),
            expression: "2 + 2".into(),
            source_kind: "dataset".into(),
            artifact_key: "a".into(),
            suite_name: "mathematics_to_word_problems".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        let queue = repo.task_queue_summary().unwrap();
        assert_eq!(reuse[0].reused_in_solving, 2);
        assert_eq!(verified[0].artifact_key, "a");
        assert_eq!(rescue[0].rescues, 1);
        assert_eq!(queue.pending, 1);
    }

    #[test]
    fn save_snapshot_keeps_recent_rows_in_sqlite_and_archives_older_rows() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("sare.db");
        let db = Db::open(&db_path).unwrap();
        let repo = LearningRepo::new(&db);

        for i in 0..70 {
            repo.save_snapshot("runtime", &json!({ "tick": i }))
                .unwrap();
        }

        let recent = repo.recent_snapshots("runtime", 100).unwrap();
        assert_eq!(recent.len(), 64);
        assert_eq!(recent.first().unwrap().payload["tick"], 6);
        assert_eq!(recent.last().unwrap().payload["tick"], 69);

        let archive_path = dir.path().join("snapshot_archive").join("runtime.jsonl");
        assert!(archive_path.exists(), "expected {}", archive_path.display());
        let archive = std::fs::read_to_string(&archive_path).unwrap();
        let archived = archive.lines().collect::<Vec<_>>();
        assert_eq!(archived.len(), 6);
        let first: Value = serde_json::from_str(archived.first().unwrap()).unwrap();
        let last: Value = serde_json::from_str(archived.last().unwrap()).unwrap();
        assert_eq!(first["payload"]["tick"], 0);
        assert_eq!(last["payload"]["tick"], 5);
    }

    #[test]
    fn archive_and_prune_snapshots_moves_existing_history_to_jsonl() {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("sare.db");
        let db = Db::open(&db_path).unwrap();
        let repo = LearningRepo::new(&db);

        for i in 0..12 {
            db.conn()
                .execute(
                    "INSERT INTO learning_snapshots (scope, payload_json) VALUES (?1, ?2)",
                    params![
                        "file_learning_import",
                        serde_json::to_string(&json!({ "row": i })).unwrap()
                    ],
                )
                .unwrap();
        }

        let report = repo.archive_and_prune_snapshots(8, false).unwrap();
        assert_eq!(report.archived_rows, 4);
        assert_eq!(report.deleted_rows, 4);

        let recent = repo.recent_snapshots("file_learning_import", 32).unwrap();
        assert_eq!(recent.len(), 8);
        assert_eq!(recent.first().unwrap().payload["row"], 4);
        assert_eq!(recent.last().unwrap().payload["row"], 11);

        let archive_path = dir
            .path()
            .join("snapshot_archive")
            .join("file_learning_import.jsonl");
        let archive = std::fs::read_to_string(&archive_path).unwrap();
        assert!(archive.lines().count() >= 4);
    }

    #[test]
    fn reprioritize_tasks_prefers_verified_reused_sources_and_weak_domains() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "math::dataset".into(),
            domain: "mathematics".into(),
            source_kind: "dataset".into(),
            source_locator: "gsm8k".into(),
            title: "math dataset".into(),
            verified: true,
            priority_boost: 1.0,
            reused_in_solving: 3,
            heldout_target_wins: 2,
            heldout_target_tests: 3,
            free_solve_gain: 1.5,
            payload: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::math".into(),
            domain: "mathematics".into(),
            expression: "2 + 2".into(),
            source_kind: "dataset".into(),
            artifact_key: "math::dataset".into(),
            suite_name: "mathematics_to_word_problems".into(),
            priority: 0.1,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::general".into(),
            domain: "general".into(),
            expression: "x + 0".into(),
            source_kind: "wikipedia".into(),
            artifact_key: "general::wiki".into(),
            suite_name: "general_suite".into(),
            priority: 5.0,
            heldout: false,
            status: "pending".into(),
            attempts: 2,
            successes: 2,
            last_result: Value::Null,
        })
        .unwrap();

        repo.reprioritize_learning_tasks().unwrap();
        let pending = repo.pending_learning_tasks(10).unwrap();
        assert_eq!(pending[0].task_key, "task::math");
    }

    #[test]
    fn reprioritize_tasks_uses_bootstrapped_learning_policy_priors() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_trainer_stat("source_expected_gain::failure_replay", &json!(0.9))
            .unwrap();
        repo.upsert_trainer_stat("domain_expected_gain::logic", &json!(0.8))
            .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::logic".into(),
            domain: "logic".into(),
            expression: "not not A".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "logic::replay".into(),
            suite_name: "python_bootstrap".into(),
            priority: 0.1,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::general".into(),
            domain: "general".into(),
            expression: "x + 0".into(),
            source_kind: "dataset".into(),
            artifact_key: "general::dataset".into(),
            suite_name: "general".into(),
            priority: 0.1,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        repo.reprioritize_learning_tasks().unwrap();
        let pending = repo.pending_learning_tasks(10).unwrap();
        assert_eq!(pending[0].task_key, "task::logic");
    }

    #[test]
    fn reprioritize_tasks_uses_artifact_and_concept_feedback() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "math::boosted".into(),
            domain: "mathematics".into(),
            source_kind: "file_learning".into(),
            source_locator: "tmp.md#1".into(),
            title: "Boosted task".into(),
            verified: true,
            priority_boost: 2.5,
            reused_in_solving: 1,
            heldout_target_wins: 1,
            heldout_target_tests: 1,
            free_solve_gain: 1.0,
            payload: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::boosted".into(),
            domain: "mathematics".into(),
            expression: "2 + 2".into(),
            source_kind: "file_learning".into(),
            artifact_key: "math::boosted".into(),
            suite_name: "file_learning".into(),
            priority: 0.1,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "task::plain".into(),
            domain: "general".into(),
            expression: "x + 0".into(),
            source_kind: "dataset".into(),
            artifact_key: "general::plain".into(),
            suite_name: "general".into(),
            priority: 0.1,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        ConceptFormationRepo::new(&db)
            .upsert_concept(&ConceptRule {
                domain: "mathematics".into(),
                concept_name: "file_pattern::addition".into(),
                transform_chain: vec!["simplify_constants".into()],
                abstraction_level: 1,
                verified_count: 3,
                state: "promoted".into(),
                heldout_wins: 0,
                heldout_tests: 0,
                cross_context_wins: 0,
                created_at: Utc::now(),
                updated_at: Utc::now(),
            })
            .unwrap();

        repo.reprioritize_learning_tasks().unwrap();
        let pending = repo.pending_learning_tasks(10).unwrap();
        assert_eq!(pending[0].task_key, "task::boosted");
        assert!(pending[0].priority > pending[1].priority);
    }

    #[test]
    fn task_summaries_reflect_grounded_and_retention_reviews() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_learning_task(&LearningTask {
            task_key: "retention::1".into(),
            domain: "mathematics".into(),
            expression: "2 + 2".into(),
            source_kind: "retention_review".into(),
            artifact_key: "retention::mathematics".into(),
            suite_name: "retention::mathematics".into(),
            priority: 1.0,
            heldout: true,
            status: "done".into(),
            attempts: 2,
            successes: 1,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "grounded::1".into(),
            domain: "physics".into(),
            expression: "x * 1".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "grounded::physics".into(),
            suite_name: "grounded::physics".into(),
            priority: 1.0,
            heldout: true,
            status: "done".into(),
            attempts: 3,
            successes: 2,
            last_result: Value::Null,
        })
        .unwrap();

        let retention = repo.retention_review_summary().unwrap().unwrap();
        let grounded = repo.grounded_review_summary().unwrap().unwrap();
        assert_eq!(retention.due_items, 2);
        assert_eq!(retention.retained_items, 1);
        assert_eq!(grounded.tasks, 3);
        assert_eq!(grounded.successes, 2);
    }

    #[test]
    fn live_domain_rates_reflect_episode_history_and_queue_pressure() {
        let db = Db::open_in_memory().unwrap();
        let episodes = EpisodesRepo::new(&db);
        episodes.insert(&Episode::new("logic", "a", true)).unwrap();
        episodes.insert(&Episode::new("logic", "b", false)).unwrap();
        episodes
            .insert(&Episode::new("algebra", "c", true))
            .unwrap();

        let repo = LearningRepo::new(&db);
        repo.upsert_learning_task(&LearningTask {
            task_key: "logic::pending".into(),
            domain: "logic".into(),
            expression: "p".into(),
            source_kind: "dataset".into(),
            artifact_key: "logic::artifact".into(),
            suite_name: "logic".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let rates = repo.live_domain_rates(10).unwrap();
        assert_eq!(rates[0].domain, "logic");
        assert!((rates[0].solve_rate - 0.5).abs() < 1e-9);
        assert_eq!(rates[0].pending_tasks, 1);
    }

    #[test]
    fn excluded_pending_queries_scan_the_real_queue_not_just_the_head() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);

        for idx in 0..20 {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("retention::{idx}"),
                domain: "mathematics".into(),
                expression: "2 + 2".into(),
                source_kind: "retention_review".into(),
                artifact_key: format!("retention::{idx}"),
                suite_name: "retention".into(),
                priority: 100.0 - idx as f64,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        repo.upsert_learning_task(&LearningTask {
            task_key: "generalization::tail".into(),
            domain: "logic".into(),
            expression: "a or (not a)".into(),
            source_kind: "concept_generalization".into(),
            artifact_key: "generalization::tail".into(),
            suite_name: "concepts".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let tasks = repo
            .pending_learning_tasks_excluding_sources(3, &["retention_review".into()])
            .unwrap();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].task_key, "generalization::tail");
    }

    #[test]
    fn semantic_grounding_summary_reads_from_episode_history() {
        let db = Db::open_in_memory().unwrap();
        let episodes = EpisodesRepo::new(&db);

        let mut grounded = Episode::new("technology", "pipeline batching", true);
        grounded.metadata = json!({"algorithm_used": "semantic_grounding"});
        episodes.insert(&grounded).unwrap();

        let mut failed = Episode::new("technology", "replica lag", false);
        failed.metadata = json!({"algorithm_used": "semantic_grounding"});
        episodes.insert(&failed).unwrap();

        let plain = Episode::new("logic", "a or not a", true);
        episodes.insert(&plain).unwrap();

        let summary = LearningRepo::new(&db)
            .semantic_grounding_summary()
            .unwrap()
            .unwrap();
        assert_eq!(summary.tasks, 2);
        assert_eq!(summary.successes, 1);
        assert!((summary.success_rate - 0.5).abs() < 1e-9);
        assert_eq!(
            summary.payload.get("kind").and_then(Value::as_str),
            Some("semantic_grounding")
        );
    }

    #[test]
    fn grounded_learning_summary_prefers_episode_execution_metrics() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let episodes = EpisodesRepo::new(&db);

        repo.upsert_learning_task(&LearningTask {
            task_key: "grounded::task".into(),
            domain: "physics".into(),
            expression: "Explain pressure changes".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "artifact::grounded".into(),
            suite_name: "grounded::physics".into(),
            priority: 1.0,
            heldout: true,
            status: "failed".into(),
            attempts: 10,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let mut solved = Episode::new("knowledge", "concrete grounded answer", true);
        solved.metadata = json!({"algorithm_used": "semantic_grounding"});
        episodes.insert(&solved).unwrap();

        let summary = repo.grounded_learning_summary().unwrap().unwrap();
        assert_eq!(summary.tasks, 1);
        assert_eq!(summary.successes, 1);
        assert_eq!(summary.success_rate, 1.0);
        assert_eq!(
            summary.payload.get("source").and_then(Value::as_str),
            Some("episodes")
        );
        assert_eq!(
            summary
                .payload
                .get("task_grounded_review")
                .and_then(|v| v.get("tasks"))
                .and_then(Value::as_i64),
            Some(10)
        );
    }

    #[test]
    fn mark_learning_tasks_obsolete_removes_them_from_pending_queue() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);

        for key in ["task::stale", "task::keep"] {
            repo.upsert_learning_task(&LearningTask {
                task_key: key.into(),
                domain: "technology".into(),
                expression: if key == "task::stale" {
                    "x * 1100".into()
                } else {
                    "cache miss latency".into()
                },
                source_kind: "grounded_review".into(),
                artifact_key: format!("artifact::{key}"),
                suite_name: "grounded::technology".into(),
                priority: 1.0,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        repo.mark_learning_tasks_obsolete(
            &["task::stale".into()],
            &json!({
                "reason": "stale_thin_symbolic_cleanup",
            }),
        )
        .unwrap();

        let pending = repo.pending_learning_tasks(10).unwrap();
        assert_eq!(pending.len(), 1);
        assert_eq!(pending[0].task_key, "task::keep");

        let stale = repo.learning_task("task::stale").unwrap().unwrap();
        assert_eq!(stale.status, "obsolete");
        assert_eq!(
            stale.last_result.get("reason").and_then(Value::as_str),
            Some("stale_thin_symbolic_cleanup")
        );
    }

    #[test]
    fn upsert_learning_task_skips_recent_exact_replay_for_pending_insert() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let episodes = EpisodesRepo::new(&db);

        for _ in 0..EXACT_PENDING_REPLAY_THRESHOLD {
            episodes
                .insert(&Episode::new("logic", "not (a and false)", true))
                .unwrap();
        }

        repo.upsert_learning_task(&LearningTask {
            task_key: "logic::replay".into(),
            domain: "logic".into(),
            expression: "not (a and false)".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "artifact::logic::replay".into(),
            suite_name: "logic::cooldown".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        assert!(repo.learning_task("logic::replay").unwrap().is_none());

        repo.upsert_learning_task(&LearningTask {
            task_key: "logic::fresh".into(),
            domain: "logic".into(),
            expression: "not (a or b)".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "artifact::logic::fresh".into(),
            suite_name: "logic::cooldown".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        assert!(repo.learning_task("logic::fresh").unwrap().is_some());
    }

    #[test]
    fn upsert_learning_task_skips_recent_success_for_heldout_acquisition_prompt() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let episodes = EpisodesRepo::new(&db);

        episodes
            .insert(&Episode::new(
                "technology",
                "A request pipeline trades latency for throughput when batching is enabled",
                true,
            ))
            .unwrap();

        repo.upsert_learning_task(&LearningTask {
            task_key: "technology::dataset::repeat".into(),
            domain: "technology".into(),
            expression: "A request pipeline trades latency for throughput when batching is enabled"
                .into(),
            source_kind: "dataset".into(),
            artifact_key: "artifact::technology::dataset".into(),
            suite_name: "science_to_technology".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        assert!(repo
            .learning_task("technology::dataset::repeat")
            .unwrap()
            .is_none());

        repo.upsert_learning_task(&LearningTask {
            task_key: "technology::dataset::fresh".into(),
            domain: "technology".into(),
            expression:
                "A service must isolate one noisy shard before scaling the rest of the cluster"
                    .into(),
            source_kind: "dataset".into(),
            artifact_key: "artifact::technology::dataset".into(),
            suite_name: "science_to_technology".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        assert!(repo
            .learning_task("technology::dataset::fresh")
            .unwrap()
            .is_some());
    }

    #[test]
    fn upsert_learning_task_skips_recent_success_for_grounded_review_prompt_wrapper() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let episodes = EpisodesRepo::new(&db);

        episodes
            .insert(&Episode::new("chemistry", "PV = nRT", true))
            .unwrap();

        repo.upsert_learning_task(&LearningTask {
            task_key: "chemistry::grounded::repeat".into(),
            domain: "chemistry".into(),
            expression:
                "Grounded relation check: identify the concrete entities and relation for this chemistry claim: PV = nRT"
                    .into(),
            source_kind: "grounded_review".into(),
            artifact_key: "artifact::chemistry::grounded".into(),
            suite_name: "grounded::chemistry".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        assert!(repo
            .learning_task("chemistry::grounded::repeat")
            .unwrap()
            .is_none());
    }

    #[test]
    fn pending_task_replay_cooldown_uses_canonical_seed_for_wrapped_transfer_prompts() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let episodes = EpisodesRepo::new(&db);

        for problem in [
            "cell membranes control diffusion",
            "Restate this idea in different words: cell membranes control diffusion",
            "Grounded relation check: identify the concrete entities and relation for this encyclopedia claim: cell membranes control diffusion",
        ] {
            episodes
                .insert(&Episode::new("encyclopedia", problem, false))
                .unwrap();
        }

        let task = LearningTask {
            task_key: "encyclopedia::transfer::repeat".into(),
            domain: "encyclopedia".into(),
            expression:
                "Apply the same idea to a fresh encyclopedia case: cell membranes control diffusion"
                    .into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "artifact::encyclopedia::transfer".into(),
            suite_name: "transfer::encyclopedia".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        assert!(repo.pending_task_replay_cooldown_hit(&task).unwrap());
    }

    #[test]
    fn requeue_running_tasks_restores_pending_queue_after_restart() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_learning_task(&LearningTask {
            task_key: "restart::running".into(),
            domain: "chemistry".into(),
            expression: "Explain when free energy predicts that a reaction will proceed".into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "artifact::restart".into(),
            suite_name: "restart".into(),
            priority: 1.0,
            heldout: true,
            status: "running".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let recovered = repo
            .requeue_running_tasks(&json!({"reason": "test_boot_recovery"}))
            .unwrap();
        assert_eq!(recovered, 1);
        let task = repo.learning_task("restart::running").unwrap().unwrap();
        assert_eq!(task.status, "pending");
        assert_eq!(task.last_result["reason"], "test_boot_recovery");
    }
}
