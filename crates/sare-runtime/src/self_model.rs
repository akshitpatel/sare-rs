//! Durable self-model snapshot engine — Phase 1, Days 1–30.
//!
//! The `SelfModelSnapshot` describes SARE's understanding of its own learning
//! state: weak domains, overfit domains, unstable concepts, high-value sources,
//! strategy reliability, and corpus ROI. It is built deterministically from
//! DB state and persisted every [`SelfModelEngine::UPDATE_INTERVAL_SECS`].
//!
//! ## Design rules
//! - The snapshot is **read at the start of every orchestrator cycle** to seed
//!   curriculum and acquisition decisions.
//! - It is **written after each cycle** if the interval has elapsed.
//! - The LLM/oracle never writes to the self-model; it may only read it
//!   to suggest hypotheses (assist-only).
//! - All scoring is deterministic, derived from episode, concept, and trainer_stat rows.

use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::params;
use sare_memory::{ConceptFormationRepo, Db, EpisodesRepo, LearningRepo, WorldModelRepo};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use crate::meta::MetaPlanner;
use crate::EmbeddingsIndex;

// ── Domain / Source scoring structs ──────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainScore {
    pub domain: String,
    /// Mean solve-rate over recent episodes.
    pub solve_rate: f64,
    /// Number of pending tasks queued for this domain.
    pub pending_tasks: i64,
    /// How many concepts in this domain are unstable (recently blocked).
    pub unstable_concept_count: usize,
    /// Priority score (higher = needs more attention right now).
    pub priority: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SourceScore {
    pub source_id: String,
    /// Expected gain from this source (from trainer_stats).
    pub expected_gain: f64,
    /// ROI from concept formation: promoted / (promoted + blocked + 1).
    pub concept_roi: f64,
    /// Combined usefulness score.
    pub usefulness: f64,
}

// ── SelfModelSnapshot ─────────────────────────────────────────────────────────

/// A complete durable snapshot of SARE's self-assessment.
/// Persisted to the `self_model` table and read at each cycle start.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SelfModelSnapshot {
    pub created_at: DateTime<Utc>,
    /// Domains where solve-rate is below 0.4. Weakness repair lane focuses here.
    pub weak_domains: Vec<DomainScore>,
    /// Domains where solve-rate > 0.85 — curriculum should diversify away.
    pub overfit_domains: Vec<DomainScore>,
    /// Concepts that were blocked in recent cycles (key: `domain::concept_name`).
    pub unstable_concepts: Vec<String>,
    /// Beliefs marked by consolidation as structurally unstable or split candidates.
    pub unstable_beliefs: Vec<String>,
    /// Sources ranked by usefulness composite score.
    pub high_value_sources: Vec<SourceScore>,
    /// Sources that repeatedly produce weak reuse / low held-out value.
    pub low_value_sources: Vec<SourceScore>,
    /// Transform name → reliability score (solve-success ratio when used as rescue).
    pub strategy_reliability: HashMap<String, f64>,
    /// Corpus id → ROI score from `CorpusProgressRepo`.
    pub corpus_roi: HashMap<String, f64>,
    /// Exploration pressure: 1.0 = fully explore new domains, 0.0 = exploit known.
    pub exploration_pressure: f64,
    /// Exploitation pressure (complement of exploration).
    pub exploitation_pressure: f64,
    /// System-wide average solve rate at snapshot time.
    pub system_solve_rate: f64,
    /// Concepts that look strong locally but fail to transfer broadly.
    pub deceptive_concepts: Vec<String>,
    /// Domains with repeated failed transfer attempts.
    pub transfer_failure_pressure: HashMap<String, f64>,
    /// Size of the lightweight semantic memory index.
    #[serde(default)]
    pub semantic_memory_docs: u64,
    /// How often semantic-memory transfer probes have succeeded recently.
    #[serde(default)]
    pub semantic_transfer_support: f64,
    /// Count of cross-representation semantic transfer probes seen recently.
    #[serde(default)]
    pub semantic_cross_representation_support: u64,
    /// Average learned utility across semantic-memory documents.
    #[serde(default)]
    pub semantic_learning_value: f64,
    /// Average transfer value across semantic-memory documents.
    #[serde(default)]
    pub semantic_transfer_value: f64,
}

impl SelfModelSnapshot {
    /// Whether the system is in a predominantly weak state (needs exploration).
    pub fn is_weak(&self) -> bool {
        self.weak_domains.len() > self.overfit_domains.len()
    }

    /// Top N weak domains by priority.
    pub fn top_weak_domains(&self, n: usize) -> &[DomainScore] {
        &self.weak_domains[..n.min(self.weak_domains.len())]
    }
}

// ── SelfModelEngine ───────────────────────────────────────────────────────────

pub struct SelfModelEngine;

impl SelfModelEngine {
    /// Default interval between snapshot writes.
    pub const UPDATE_INTERVAL_SECS: u64 = 300;

    /// Build a fresh snapshot from current DB state.
    pub fn build_snapshot(db: &Db, meta: &MetaPlanner) -> Result<SelfModelSnapshot> {
        let episodes_repo = EpisodesRepo::new(db);
        let learning_repo = LearningRepo::new(db);
        let concept_repo = ConceptFormationRepo::new(db);
        let world_repo = WorldModelRepo::new(db);

        // 1. Collect live domain solve-rates.
        let live_rates = learning_repo.live_domain_rates(64)?;
        let pending_by_domain: HashMap<String, i64> = {
            let tasks = learning_repo.pending_learning_tasks(500)?;
            let mut m = HashMap::new();
            for t in tasks {
                *m.entry(t.domain).or_default() += 1i64;
            }
            m
        };

        // 2. Concept stability — blocked/unstable concepts are first-class signals,
        // with low verified_count used only as a weaker fallback.
        let all_concepts = concept_repo.top_concepts(200)?;
        let concept_scores = concept_repo.concept_scores(200)?;
        let unstable_concepts: Vec<String> = all_concepts
            .iter()
            .filter_map(|c| {
                if matches!(c.state.as_str(), "blocked" | "unstable") || c.verified_count < 3 {
                    Some(format!("{}::{}", c.domain, c.concept_name))
                } else {
                    None
                }
            })
            .collect();
        let deceptive_concepts: Vec<String> = all_concepts
            .iter()
            .filter(|c| c.heldout_tests >= 3 && c.heldout_wins >= 2 && c.cross_context_wins == 0)
            .map(|c| format!("{}::{}", c.domain, c.concept_name))
            .collect();
        let mut unstable_beliefs = Vec::new();
        for row in &live_rates {
            for belief in world_repo.beliefs_by_domain(&row.domain)? {
                if belief.strength.starts_with("split_candidate:")
                    || belief.strength.starts_with("sleep_decay:")
                {
                    unstable_beliefs.push(format!("{}::{}", belief.domain, belief.key));
                }
            }
        }
        let transfer_failure_pressure = transfer_failure_pressure(db)?;
        let semantic_stats = EmbeddingsIndex::load_ready(db, 2_000)
            .ok()
            .map(|idx| idx.stats())
            .unwrap_or_else(|| serde_json::json!({}));
        let semantic_memory_docs = semantic_stats
            .get("total_docs")
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let semantic_learning_value = semantic_stats
            .get("avg_learning_value")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let semantic_transfer_value = semantic_stats
            .get("avg_transfer_value")
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0);
        let semantic_transfer_rows =
            learning_repo.pending_tasks_by_source("transfer_probe", 256)?;
        let semantic_transfer_support_count = semantic_transfer_rows
            .iter()
            .filter(|task| {
                task.last_result
                    .get("generator_kind")
                    .and_then(serde_json::Value::as_str)
                    == Some("semantic_memory_transfer")
            })
            .count() as u64;
        let semantic_cross_representation_support = semantic_transfer_rows
            .iter()
            .filter(|task| {
                task.last_result
                    .get("semantic_representation_family")
                    .and_then(serde_json::Value::as_str)
                    .is_some()
            })
            .count() as u64;
        let semantic_transfer_support = if semantic_memory_docs == 0 {
            0.0
        } else {
            (semantic_transfer_support_count as f64 / semantic_memory_docs as f64).min(1.0)
        };

        // 3. Domain scoring.
        let mut weak_domains: Vec<DomainScore> = Vec::new();
        let mut overfit_domains: Vec<DomainScore> = Vec::new();
        let mut total_solve = 0f64;
        let mut total_domains = 0usize;

        for row in &live_rates {
            let pending = *pending_by_domain.get(&row.domain).unwrap_or(&0);
            let unstable = unstable_concepts
                .iter()
                .filter(|k| k.starts_with(&row.domain))
                .count();
            let unstable_belief_count = unstable_beliefs
                .iter()
                .filter(|k| k.starts_with(&row.domain))
                .count();
            let avg_concept_strength = {
                let strengths: Vec<f64> = concept_scores
                    .iter()
                    .filter(|score| score.domain == row.domain)
                    .map(|score| score.strength)
                    .collect();
                if strengths.is_empty() {
                    0.0
                } else {
                    strengths.iter().sum::<f64>() / strengths.len() as f64
                }
            };

            // Priority mirrors MetaEngine but uses self-model context.
            let phase_priority = meta
                .domain_states
                .get(&row.domain)
                .map(|s| match s.phase {
                    crate::meta::LearningPhase::Bootstrap => 2.0,
                    crate::meta::LearningPhase::Exploration => 1.5,
                    crate::meta::LearningPhase::Exploitation => 1.0,
                    crate::meta::LearningPhase::Mastery => 0.5,
                    crate::meta::LearningPhase::Generalisation => 0.25,
                })
                .unwrap_or(1.0);

            let mut priority = (1.0 - row.solve_rate) * phase_priority
                + pending as f64 * 0.05
                + unstable as f64 * 0.1
                + unstable_belief_count as f64 * 0.08
                + (1.0 - avg_concept_strength) * 0.35;
            priority += transfer_failure_pressure
                .get(&row.domain)
                .copied()
                .unwrap_or(0.0)
                .min(0.6);
            if symbolic_bias_domain(&row.domain) {
                if row.solve_rate >= 0.6 {
                    priority *= 0.12;
                } else {
                    priority *= 0.32;
                }
            } else {
                priority *= 1.15;
                if pending > 0 {
                    priority += 0.15;
                }
            }

            let score = DomainScore {
                domain: row.domain.clone(),
                solve_rate: row.solve_rate,
                pending_tasks: pending,
                unstable_concept_count: unstable,
                priority,
            };

            total_solve += row.solve_rate;
            total_domains += 1;

            if row.solve_rate < 0.4 || (!symbolic_bias_domain(&row.domain) && pending > 0) {
                weak_domains.push(score);
            } else if row.solve_rate > 0.85 {
                overfit_domains.push(score);
            }
        }

        weak_domains.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        overfit_domains.sort_by(|a, b| {
            b.solve_rate
                .partial_cmp(&a.solve_rate)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        // 4. Strategy reliability from trainer_stat rows.
        let rescue_rows = learning_repo.rescue_rows()?;
        let mut strategy_reliability: HashMap<String, f64> = HashMap::new();
        for row in rescue_rows {
            strategy_reliability.insert(row.domain.clone(), row.rescue_rate);
        }

        // 5. Source usefulness from trainer_stats.
        let (high_value_sources, low_value_sources) = build_source_scores(&learning_repo)?;

        // 6. Corpus ROI from corpus_progress (if available).
        let corpus_roi = {
            let repo = sare_memory::CorpusProgressRepo::new(db);
            repo.roi_by_corpus()
                .unwrap_or_default()
                .into_iter()
                .map(|r| (r.corpus_id, r.roi))
                .collect()
        };

        // 7. Exploration / exploitation pressure.
        let system_solve_rate = if total_domains > 0 {
            total_solve / total_domains as f64
        } else {
            0.0
        };
        // High solve-rate → more exploitation (focus on what works).
        // Low solve-rate → more exploration (try new strategies).
        let exploitation_pressure = system_solve_rate.powi(2).clamp(0.0, 1.0);
        let exploration_pressure = (1.0 - exploitation_pressure).clamp(0.0, 1.0);

        // 8. Failure-sourced unstable concept signals from recent episodes.
        let _ = episodes_repo.all_recent_failures(50)?;

        Ok(SelfModelSnapshot {
            created_at: Utc::now(),
            weak_domains,
            overfit_domains,
            unstable_concepts,
            unstable_beliefs,
            high_value_sources,
            low_value_sources,
            strategy_reliability,
            corpus_roi,
            exploration_pressure,
            exploitation_pressure,
            system_solve_rate,
            deceptive_concepts,
            transfer_failure_pressure,
            semantic_memory_docs,
            semantic_transfer_support,
            semantic_cross_representation_support,
            semantic_learning_value,
            semantic_transfer_value,
        })
    }

    /// Persist a snapshot to the `self_model` table.
    pub fn save(db: &Db, snapshot: &SelfModelSnapshot) -> Result<()> {
        let payload = serde_json::to_string(snapshot)?;
        db.conn()
            .prepare_cached("INSERT INTO self_model (created_at, payload) VALUES (?1, ?2)")?
            .execute(rusqlite::params![snapshot.created_at.to_rfc3339(), payload,])?;
        Ok(())
    }

    /// Load the latest snapshot from the `self_model` table.
    pub fn load_latest(db: &Db) -> Result<Option<SelfModelSnapshot>> {
        let result = db.conn().query_row(
            "SELECT payload FROM self_model ORDER BY created_at DESC LIMIT 1",
            [],
            |row| row.get::<_, String>(0),
        );
        match result {
            Ok(payload) => {
                let snapshot: SelfModelSnapshot = serde_json::from_str(&payload)?;
                Ok(Some(snapshot))
            }
            Err(rusqlite::Error::QueryReturnedNoRows) => Ok(None),
            Err(e) => Err(e.into()),
        }
    }

    /// Prune old self-model rows, keeping only the most recent N.
    pub fn prune(db: &Db, keep_n: usize) -> Result<usize> {
        let deleted: usize = db.conn().execute(
            "DELETE FROM self_model WHERE id NOT IN (
                SELECT id FROM self_model ORDER BY created_at DESC LIMIT ?1
             )",
            rusqlite::params![keep_n as i64],
        )?;
        Ok(deleted)
    }
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

// ── Source scoring helper ─────────────────────────────────────────────────────

fn build_source_scores(
    learning_repo: &LearningRepo,
) -> Result<(Vec<SourceScore>, Vec<SourceScore>)> {
    let source_reuse = learning_repo.source_reuse_rows()?;
    let mut scores: Vec<SourceScore> = source_reuse
        .into_iter()
        .map(|row| {
            let concept_roi = if row.heldout_target_tests > 0 {
                row.heldout_target_wins as f64 / row.heldout_target_tests as f64
            } else {
                0.5 // neutral if no heldout signal
            };
            let reuse_rate = if row.artifacts > 0 {
                row.reused_in_solving as f64 / row.artifacts as f64
            } else {
                0.0
            };
            let expected_gain = reuse_rate * 0.5 + concept_roi * 0.5;
            let usefulness = (expected_gain + concept_roi) / 2.0;
            SourceScore {
                source_id: row.source_kind,
                expected_gain,
                concept_roi,
                usefulness,
            }
        })
        .collect();
    scores.sort_by(|a, b| {
        b.usefulness
            .partial_cmp(&a.usefulness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let high_value_sources = scores.iter().take(8).cloned().collect();
    let mut low_value_sources = scores
        .iter()
        .filter(|score| score.usefulness < 0.4)
        .cloned()
        .collect::<Vec<_>>();
    low_value_sources.sort_by(|a, b| {
        a.usefulness
            .partial_cmp(&b.usefulness)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    low_value_sources.truncate(8);
    Ok((high_value_sources, low_value_sources))
}

fn transfer_failure_pressure(db: &Db) -> Result<HashMap<String, f64>> {
    let mut stmt = db.conn().prepare_cached(
        "SELECT source_domain,
                SUM(CASE WHEN verified = 0 THEN 1 ELSE 0 END) AS failed,
                COUNT(*) AS total
         FROM transfer_events
         GROUP BY source_domain",
    )?;
    let rows = stmt
        .query_map(params![], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, i64>(2)?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;
    Ok(rows
        .into_iter()
        .map(|(domain, failed, total)| {
            let pressure = if total > 0 {
                failed as f64 / total as f64
            } else {
                0.0
            };
            (domain, pressure)
        })
        .collect())
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::Db;

    #[test]
    fn build_and_save_snapshot_round_trips() {
        let db = Db::open_in_memory().unwrap();
        let mut meta = MetaPlanner::new();
        meta.load_from_db(&db).unwrap();

        let snapshot = SelfModelEngine::build_snapshot(&db, &meta).unwrap();
        SelfModelEngine::save(&db, &snapshot).unwrap();

        let loaded = SelfModelEngine::load_latest(&db).unwrap();
        assert!(loaded.is_some());
        let loaded = loaded.unwrap();
        // System solve rate should be 0.0 for an empty DB.
        assert_eq!(loaded.system_solve_rate, 0.0);
    }

    #[test]
    fn load_latest_returns_none_for_empty_db() {
        let db = Db::open_in_memory().unwrap();
        let result = SelfModelEngine::load_latest(&db).unwrap();
        assert!(result.is_none());
    }

    #[test]
    fn prune_keeps_only_n_snapshots() {
        let db = Db::open_in_memory().unwrap();
        let meta = MetaPlanner::new();
        for _ in 0..5 {
            let s = SelfModelEngine::build_snapshot(&db, &meta).unwrap();
            SelfModelEngine::save(&db, &s).unwrap();
        }
        let deleted = SelfModelEngine::prune(&db, 3).unwrap();
        assert_eq!(deleted, 2);
        // Verify only 3 remain.
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM self_model", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 3);
    }

    #[test]
    fn exploration_pressure_is_high_for_empty_db() {
        let db = Db::open_in_memory().unwrap();
        let meta = MetaPlanner::new();
        let snap = SelfModelEngine::build_snapshot(&db, &meta).unwrap();
        // No episodes → solve_rate = 0 → exploration_pressure should be high.
        assert!(snap.exploration_pressure > 0.9);
    }
}
