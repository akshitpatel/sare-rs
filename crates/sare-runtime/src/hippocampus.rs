//! Hippocampus — sleep-mode consolidation and episode replay.
//!
//! When the system is idle (no learning cycles for SLEEP_THRESHOLD cycles),
//! it enters sleep mode: clusters recent failures, re-enqueues hard problems,
//! decays forgetting-curve items, and calls the Consolidator.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, EpisodesRepo, LearningRepo, LearningTask};
use serde_json::json;

const SLEEP_THRESHOLD_CYCLES: u64 = 20;
const MAX_EPISODES: i64 = 200;
const MAX_CLUSTERS: usize = 10;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FailureCluster {
    pub signature: String,
    pub count: usize,
    pub sample_problems: Vec<String>,
    pub avg_final_energy: f64,
    pub avg_transform_steps: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SleepReport {
    pub timestamp_secs: f64,
    pub episodes_processed: usize,
    pub failures_clustered: usize,
    pub clusters_found: usize,
    pub retries_queued: usize,
    pub forgetting_at_risk: usize,
    pub due_reviews_queued: usize,
    pub dream_events_replayed: usize,
    pub dream_causal_edges_found: usize,
    pub rules_protected: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum HippocampusState {
    Awake,
    Sleeping,
}

pub struct Hippocampus {
    pub state: HippocampusState,
    cycles_since_activity: u64,
    pub episodes_replayed: u64,
    pub failure_clusters: Vec<FailureCluster>,
    pub last_sleep_report: Option<SleepReport>,
}

impl Hippocampus {
    pub fn new() -> Self {
        Self {
            state: HippocampusState::Awake,
            cycles_since_activity: 0,
            episodes_replayed: 0,
            failure_clusters: Vec::new(),
            last_sleep_report: None,
        }
    }

    /// Call after every productive daemon cycle (solve attempts > 0).
    pub fn ping_active(&mut self) {
        self.cycles_since_activity = 0;
        if self.state == HippocampusState::Sleeping {
            self.state = HippocampusState::Awake;
            tracing::info!("hippocampus: woke up due to activity");
        }
    }

    /// Call every daemon cycle. Returns true if a sleep cycle fired.
    pub fn tick(&mut self, db: &Db) -> Result<bool> {
        self.cycles_since_activity += 1;
        if self.cycles_since_activity >= SLEEP_THRESHOLD_CYCLES
            && self.state == HippocampusState::Awake
        {
            self.state = HippocampusState::Sleeping;
            tracing::info!(
                "hippocampus: entering sleep mode after {} idle cycles",
                self.cycles_since_activity
            );
            self.run_sleep_cycle(db)?;
            return Ok(true);
        }
        Ok(false)
    }

    pub fn run_sleep_cycle(&mut self, db: &Db) -> Result<SleepReport> {
        tracing::info!("hippocampus: sleep cycle starting");

        let er = EpisodesRepo::new(db);
        let failures = er.all_recent_failures(MAX_EPISODES)?;
        let successes = er.recent_successes(MAX_EPISODES)?;
        let total_processed = failures.len() + successes.len();

        let clusters = cluster_failures(&failures);
        let clusters_found = clusters.len();
        self.failure_clusters = clusters.clone();

        // Re-enqueue representative problems via the rescue mechanism
        let lr = LearningRepo::new(db);
        let mut retries_queued = 0usize;
        for cluster in &clusters {
            for problem in cluster.sample_problems.iter().take(2) {
                if lr
                    .record_rescue(&cluster.signature, "hippocampus_replay", false)
                    .is_ok()
                {
                    retries_queued += 1;
                }
                // Also re-prioritize any matching learning task
                let _ = lr.set_learning_task_status(problem, "pending");
            }
        }

        let (forgetting_at_risk, due_reviews_queued) = self
            .decay_forgetting_curve_and_queue_reviews(db)
            .unwrap_or((0, 0));
        let consolidation = crate::consolidation::Consolidator.run(db)?;

        let report = SleepReport {
            timestamp_secs: unix_secs(),
            episodes_processed: total_processed,
            failures_clustered: failures.len(),
            clusters_found,
            retries_queued,
            forgetting_at_risk,
            due_reviews_queued,
            dream_events_replayed: consolidation.dream_events_replayed,
            dream_causal_edges_found: consolidation.dream_causal_edges_found,
            rules_protected: consolidation.rules_protected,
        };

        LearningRepo::new(db)
            .save_snapshot("hippocampus_sleep", &serde_json::to_value(&report)?)?;

        tracing::info!(
            "hippocampus: sleep done — {} episodes, {} clusters, {} retries, {} reviews, {} at-risk",
            report.episodes_processed,
            report.clusters_found,
            report.retries_queued,
            report.due_reviews_queued,
            report.forgetting_at_risk,
        );

        self.episodes_replayed += total_processed as u64;
        self.last_sleep_report = Some(report.clone());
        self.cycles_since_activity = 0;
        self.state = HippocampusState::Awake;
        Ok(report)
    }

    fn decay_forgetting_curve_and_queue_reviews(&self, db: &Db) -> Result<(usize, usize)> {
        let now = unix_secs();
        let at_risk: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM memory_curve_items WHERE strength < 0.3",
                [],
                |row| row.get(0),
            )
            .unwrap_or(0);
        let _ = db.conn().execute(
            "UPDATE memory_curve_items \
             SET strength = MAX(0.0, strength * EXP(-0.1 * (((?1 - last_reviewed)/86400.0) / MAX(stability, 0.1)))) \
             WHERE (?1 - last_reviewed) > 0.0",
            rusqlite::params![now],
        );

        let mut stmt = db.conn().prepare(
            "SELECT item_id, item_type, domain, strength, due_at
             FROM memory_curve_items
             WHERE due_at <= ?1 OR strength < 0.3
             ORDER BY strength ASC, due_at ASC
             LIMIT 12",
        )?;
        let due_items = stmt
            .query_map(rusqlite::params![now], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, f64>(3)?,
                    row.get::<_, f64>(4)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        let lr = LearningRepo::new(db);
        let mut queued = 0usize;
        for (item_id, item_type, domain, strength, due_at) in due_items {
            lr.upsert_learning_task(&LearningTask {
                task_key: format!("forgetting_review::{item_id}"),
                domain: domain.clone(),
                expression: item_id.clone(),
                source_kind: "grounded_review".into(),
                artifact_key: item_id.clone(),
                suite_name: "forgetting_curve".into(),
                priority: (1.2 + (0.35 - strength).max(0.0)).clamp(1.2, 2.0),
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "reason": "forgetting_curve_review",
                    "item_type": item_type,
                    "strength": strength,
                    "due_at": due_at,
                }),
            })?;
            queued += 1;
        }

        Ok((at_risk as usize, queued))
    }

    pub fn status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "state": match self.state {
                HippocampusState::Awake => "awake",
                HippocampusState::Sleeping => "sleeping",
            },
            "cycles_since_activity": self.cycles_since_activity,
            "episodes_replayed": self.episodes_replayed,
            "failure_clusters": self.failure_clusters.len(),
            "last_sleep_report": self.last_sleep_report,
        })
    }
}

impl Default for Hippocampus {
    fn default() -> Self {
        Self::new()
    }
}

fn cluster_failures(episodes: &[sare_memory::Episode]) -> Vec<FailureCluster> {
    let mut by_sig: HashMap<String, FailureCluster> = HashMap::new();
    for ep in episodes {
        // Use domain + step-count bucket as the signature
        let steps_bucket = (ep.steps / 3) * 3; // round to nearest 3
        let sig = format!("domain:{}|steps:{}", ep.domain, steps_bucket);
        let entry = by_sig.entry(sig.clone()).or_insert_with(|| FailureCluster {
            signature: sig,
            count: 0,
            sample_problems: Vec::new(),
            avg_final_energy: 0.0,
            avg_transform_steps: 0.0,
        });
        entry.count += 1;
        let n = entry.count as f64;
        if let Some(fe) = ep.final_energy {
            entry.avg_final_energy += (fe - entry.avg_final_energy) / n;
        }
        entry.avg_transform_steps += (ep.transforms.len() as f64 - entry.avg_transform_steps) / n;
        if entry.sample_problems.len() < 3 {
            entry.sample_problems.push(ep.problem.clone());
        }
    }
    let mut clusters: Vec<_> = by_sig.into_values().collect();
    clusters.sort_by(|a, b| b.count.cmp(&a.count));
    clusters.truncate(MAX_CLUSTERS);
    clusters
}

fn unix_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::LearningRepo;

    #[test]
    fn sleep_cycle_queues_due_reviews_and_uses_all_recent_failures() {
        let db = Db::open_in_memory().unwrap();
        let episodes = EpisodesRepo::new(&db);

        let mut failure = sare_memory::Episode::new("biology", "cell_membrane", false);
        failure.steps = 7;
        failure.transforms = vec!["membrane_diffusion".into()];
        episodes.insert(&failure).unwrap();

        db.conn()
            .execute(
                "INSERT INTO memory_curve_items
                 (item_id, item_type, domain, strength, stability, leitner_box, review_count, last_reviewed, registered_at, due_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                rusqlite::params![
                    "cell_membrane",
                    "problem",
                    "biology",
                    0.2_f64,
                    1.0_f64,
                    1_i64,
                    1_i64,
                    unix_secs() - 86_400.0,
                    unix_secs() - 172_800.0,
                    unix_secs() - 10.0,
                ],
            )
            .unwrap();

        let mut hippocampus = Hippocampus::new();
        let report = hippocampus.run_sleep_cycle(&db).unwrap();

        assert_eq!(report.failures_clustered, 1);
        assert!(report.due_reviews_queued >= 1);
        let tasks = LearningRepo::new(&db)
            .pending_tasks_by_source("grounded_review", 10)
            .unwrap();
        assert!(tasks
            .iter()
            .any(|task| task.task_key == "forgetting_review::cell_membrane"));
    }
}
