use anyhow::Result;
use chrono::Utc;
use sare_ingest::WorldModelDelta;
use sare_memory::{AbstractionRepo, AbstractionStatus, Db, LearningRepo, WorldModelRepo};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;

use crate::acquisition::AcquisitionPlanner;
use crate::learning_policy::AutonomousQuotas;
use crate::meta::MetaEngine;
use crate::orchestrator::{AutonomyConfig, GroundedFailureBreakdown};
use crate::self_model::SelfModelSnapshot;
use crate::synthesizer::TransformSynthesizer;
use crate::CurriculumBroker;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WorkerKind {
    Acquisition,
    Planner,
    Learner,
    Transfer,
    Synthesizer,
    Retention,
    WorldModel,
}

impl WorkerKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            WorkerKind::Acquisition => "acquisition",
            WorkerKind::Planner => "planner",
            WorkerKind::Learner => "learner",
            WorkerKind::Transfer => "transfer",
            WorkerKind::Synthesizer => "synthesizer",
            WorkerKind::Retention => "retention",
            WorkerKind::WorldModel => "world_model",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum WorkerSignalKind {
    BacklogPressure,
    ReplayPressure,
    NoveltyPressure,
    TransferPressure,
    RetentionPressure,
    SurprisePressure,
    AcquisitionPressure,
    FrontierPressure,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerSignal {
    pub worker: WorkerKind,
    pub kind: WorkerSignalKind,
    pub domain: Option<String>,
    pub source_kind: Option<String>,
    pub salience: f64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerProposal {
    pub worker: WorkerKind,
    pub action: String,
    pub priority: f64,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct WorkerBacklog {
    pub pending: usize,
    pub running: usize,
    pub blocked: usize,
    pub stale: usize,
    pub coverage: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerHealth {
    pub status: String,
    pub consecutive_failures: usize,
    pub last_tick_at: Option<String>,
    pub last_useful_output_at: Option<String>,
    pub last_error: Option<String>,
    pub stalled: bool,
}

impl Default for WorkerHealth {
    fn default() -> Self {
        Self {
            status: "idle".into(),
            consecutive_failures: 0,
            last_tick_at: None,
            last_useful_output_at: None,
            last_error: None,
            stalled: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerDecisionBudget {
    pub worker: WorkerKind,
    pub max_proposals: usize,
    pub max_commits: usize,
    pub novelty_reserve: usize,
    pub maintenance_reserve: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkerSnapshot {
    pub worker: WorkerKind,
    pub health: WorkerHealth,
    pub backlog: WorkerBacklog,
    pub signals: Vec<WorkerSignal>,
    pub proposals: Vec<WorkerProposal>,
    pub payload: Value,
}

#[derive(Debug, Clone, Default)]
pub struct WorkerRuntimeState {
    pub status: String,
    pub consecutive_failures: usize,
    pub last_tick_at: Option<String>,
    pub last_useful_output_at: Option<String>,
    pub last_error: Option<String>,
}

impl WorkerRuntimeState {
    pub fn health(&self) -> WorkerHealth {
        WorkerHealth {
            status: if self.status.is_empty() {
                "idle".into()
            } else {
                self.status.clone()
            },
            consecutive_failures: self.consecutive_failures,
            last_tick_at: self.last_tick_at.clone(),
            last_useful_output_at: self.last_useful_output_at.clone(),
            last_error: self.last_error.clone(),
            stalled: self.consecutive_failures >= 3,
        }
    }

    pub fn note_tick(&mut self) {
        self.last_tick_at = Some(Utc::now().to_rfc3339());
        if self.status.is_empty() {
            self.status = "idle".into();
        }
    }

    pub fn note_useful_output(&mut self) {
        self.last_useful_output_at = Some(Utc::now().to_rfc3339());
        self.status = "healthy".into();
        self.consecutive_failures = 0;
        self.last_error = None;
    }

    pub fn note_failure(&mut self, error: &str) {
        self.last_tick_at = Some(Utc::now().to_rfc3339());
        self.consecutive_failures += 1;
        self.status = "degraded".into();
        self.last_error = Some(error.to_string());
    }
}

pub fn default_worker_states() -> HashMap<WorkerKind, WorkerRuntimeState> {
    worker_kinds()
        .into_iter()
        .map(|worker| (worker, WorkerRuntimeState::default()))
        .collect()
}

pub fn worker_kinds() -> [WorkerKind; 7] {
    [
        WorkerKind::Acquisition,
        WorkerKind::Planner,
        WorkerKind::Learner,
        WorkerKind::Transfer,
        WorkerKind::Synthesizer,
        WorkerKind::Retention,
        WorkerKind::WorldModel,
    ]
}

pub fn worker_budget(worker: WorkerKind, batch_size: usize) -> WorkerDecisionBudget {
    match worker {
        WorkerKind::Acquisition => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: 2,
            maintenance_reserve: 0,
        },
        WorkerKind::Planner => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: (batch_size / 3).max(2),
            maintenance_reserve: 0,
        },
        WorkerKind::Learner => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: (batch_size / 4).max(1),
            maintenance_reserve: 0,
        },
        WorkerKind::Transfer => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: 1,
            maintenance_reserve: 0,
        },
        WorkerKind::Synthesizer => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: 1,
            maintenance_reserve: 0,
        },
        WorkerKind::Retention => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: 0,
            maintenance_reserve: 2,
        },
        WorkerKind::WorldModel => WorkerDecisionBudget {
            worker,
            max_proposals: 2,
            max_commits: 1,
            novelty_reserve: 0,
            maintenance_reserve: 1,
        },
    }
}

pub struct AcquisitionWorker;
pub struct PlannerWorker;
pub struct LearnerWorker;
pub struct TransferWorker;
pub struct SynthesizerWorker;
pub struct RetentionWorker;
pub struct WorldModelWorker;

impl AcquisitionWorker {
    pub fn tick(
        &self,
        db: &Db,
        planner: &AcquisitionPlanner,
        health: WorkerHealth,
    ) -> Result<WorkerSnapshot> {
        let repo = LearningRepo::new(db);
        let suggestions = planner.weak_domain_defaults();
        let source_counts = repo.source_task_counts(32)?;
        let acquisition_pending: usize = source_counts
            .iter()
            .filter(|row| matches!(row.source_kind.as_str(), "book" | "dataset" | "wikipedia"))
            .map(|row| row.pending.max(0) as usize)
            .sum();
        let coverage = suggestions
            .iter()
            .map(|row| row.domain.clone())
            .collect::<std::collections::HashSet<_>>()
            .len();
        let stalled = acquisition_pending == 0;
        let mut signals = Vec::new();
        if stalled {
            signals.push(WorkerSignal {
                worker: WorkerKind::Acquisition,
                kind: WorkerSignalKind::AcquisitionPressure,
                domain: None,
                source_kind: None,
                salience: 0.72,
                payload: json!({"reason": "acquisition_backlog_empty", "coverage": coverage}),
            });
        }
        let proposals = vec![WorkerProposal {
            worker: WorkerKind::Acquisition,
            action: "refresh_acquisition_backlog".into(),
            priority: if stalled { 0.92 } else { 0.54 },
            payload: json!({
                "domain_coverage": coverage,
                "pending": acquisition_pending,
                "top_domains": suggestions.iter().take(4).map(|row| row.domain.clone()).collect::<Vec<_>>(),
            }),
        }];
        Ok(WorkerSnapshot {
            worker: WorkerKind::Acquisition,
            health,
            backlog: WorkerBacklog {
                pending: acquisition_pending,
                running: 0,
                blocked: 0,
                stale: 0,
                coverage,
            },
            signals,
            proposals,
            payload: json!({
                "suggestions": suggestions.into_iter().take(6).map(|row| json!({
                    "domain": row.domain,
                    "source_kind": row.source_kind,
                    "priority_boost": row.priority_boost,
                })).collect::<Vec<_>>(),
            }),
        })
    }
}

impl PlannerWorker {
    pub fn tick(
        &self,
        db: &Db,
        broker: &CurriculumBroker,
        acquisition: &AcquisitionPlanner,
        meta: &MetaEngine,
        self_model: &SelfModelSnapshot,
        policy: &AutonomousQuotas,
        wm_delta: &WorldModelDelta,
        autonomy: &AutonomyConfig,
        batch_size: usize,
        health: WorkerHealth,
    ) -> Result<WorkerSnapshot> {
        let curriculum = broker.plan_cycle(
            db,
            acquisition,
            meta,
            self_model,
            policy,
            wm_delta,
            autonomy,
            batch_size,
        )?;
        let mut focus = curriculum.focus_domains.clone();
        focus.sort();
        focus.dedup();
        let novelty_reserve = curriculum
            .tasks
            .iter()
            .filter(|entry| {
                entry.rationale.contains("novel") || entry.rationale.contains("generalization")
            })
            .count();
        let replay_penalty = policy
            .replay_family_penalty
            .values()
            .copied()
            .fold(0.0, f64::max);
        Ok(WorkerSnapshot {
            worker: WorkerKind::Planner,
            health,
            backlog: WorkerBacklog {
                pending: curriculum.tasks.len(),
                running: 0,
                blocked: 0,
                stale: 0,
                coverage: focus.len(),
            },
            signals: vec![
                WorkerSignal {
                    worker: WorkerKind::Planner,
                    kind: WorkerSignalKind::NoveltyPressure,
                    domain: focus.first().cloned(),
                    source_kind: None,
                    salience: (novelty_reserve as f64 / batch_size.max(1) as f64).clamp(0.0, 1.0),
                    payload: json!({"novelty_reserve": novelty_reserve, "focus_domains": focus}),
                },
                WorkerSignal {
                    worker: WorkerKind::Planner,
                    kind: WorkerSignalKind::ReplayPressure,
                    domain: None,
                    source_kind: None,
                    salience: replay_penalty.min(1.0),
                    payload: json!({"max_replay_penalty": replay_penalty}),
                },
            ],
            proposals: vec![WorkerProposal {
                worker: WorkerKind::Planner,
                action: "refresh_curriculum".into(),
                priority: 0.88,
                payload: json!({
                    "task_count": curriculum.tasks.len(),
                    "focus_domains": curriculum.focus_domains,
                    "lane_targets": curriculum.lane_targets,
                    "novelty_reserve": novelty_reserve,
                }),
            }],
            payload: serde_json::to_value(curriculum)?,
        })
    }
}

impl LearnerWorker {
    pub fn tick(
        &self,
        db: &Db,
        batch_size: usize,
        truth_blocked: bool,
        hotspot_count: usize,
        max_repeat: usize,
        health: WorkerHealth,
    ) -> Result<WorkerSnapshot> {
        let repo = LearningRepo::new(db);
        let queue = repo.task_queue_summary()?;
        let replay_pending: usize = repo
            .source_task_counts(32)?
            .into_iter()
            .filter(|row| {
                matches!(
                    row.source_kind.as_str(),
                    "failure_replay" | "grounded_review" | "retention_review" | "transfer_probe"
                )
            })
            .map(|row| row.pending.max(0) as usize)
            .sum();
        let linked_solves: i64 = db.conn().query_row(
            "SELECT COUNT(*)
             FROM prediction_ledger
             WHERE solved = 1
               AND (abstraction_id IS NOT NULL OR transfer_opportunity_id IS NOT NULL)",
            [],
            |row| row.get(0),
        )?;
        let queue_depth = queue.pending.max(0) + queue.running.max(0);
        let replay_load = if queue_depth > 0 {
            replay_pending as f64 / queue_depth as f64
        } else {
            0.0
        };
        let mut execute_priority = if queue.pending > 0 { 0.96 } else { 0.15 };
        if queue.pending > 0 && truth_blocked {
            let repeat_penalty = if max_repeat >= 12 {
                0.42
            } else if max_repeat >= 8 {
                0.30
            } else if hotspot_count >= 6 {
                0.18
            } else {
                0.08
            };
            let replay_penalty = (replay_load * 0.18).clamp(0.0, 0.18);
            execute_priority =
                (execute_priority - repeat_penalty - replay_penalty).clamp(0.34, 0.92);
        }
        Ok(WorkerSnapshot {
            worker: WorkerKind::Learner,
            health,
            backlog: WorkerBacklog {
                pending: queue.pending.max(0) as usize,
                running: queue.running.max(0) as usize,
                blocked: replay_pending,
                stale: 0,
                coverage: batch_size,
            },
            signals: vec![WorkerSignal {
                worker: WorkerKind::Learner,
                kind: WorkerSignalKind::BacklogPressure,
                domain: None,
                source_kind: None,
                salience: ((queue.pending + queue.running) as f64 / batch_size.max(1) as f64)
                    .clamp(0.0, 1.0),
                payload: json!({
                    "pending": queue.pending,
                    "running": queue.running,
                    "replay_pending": replay_pending,
                }),
            }],
            proposals: vec![WorkerProposal {
                worker: WorkerKind::Learner,
                action: "execute_cycle_batch".into(),
                priority: execute_priority,
                payload: json!({
                    "pending": queue.pending,
                    "running": queue.running,
                    "batch_size": batch_size,
                    "linked_solves": linked_solves,
                    "truth_blocked": truth_blocked,
                    "hotspot_count": hotspot_count,
                    "max_repeat": max_repeat,
                    "replay_load": replay_load,
                }),
            }],
            payload: json!({
                "task_queue": queue,
                "linked_solves": linked_solves,
                "truth_blocked": truth_blocked,
                "hotspot_count": hotspot_count,
                "max_repeat": max_repeat,
            }),
        })
    }
}

impl TransferWorker {
    pub fn tick(&self, db: &Db, health: WorkerHealth) -> Result<WorkerSnapshot> {
        let abstraction_repo = AbstractionRepo::new(db);
        let pending_transfer = abstraction_repo.pending_transfer(128)?;
        let eval_verified = abstraction_repo.by_status(AbstractionStatus::EvalVerified, 128)?;
        let by_distance = transfer_distance_counts(&pending_transfer);
        let pair_diversity = pending_transfer
            .iter()
            .map(|op| format!("{}::{}", op.source_domain, op.target_domain))
            .collect::<std::collections::HashSet<_>>()
            .len();
        Ok(WorkerSnapshot {
            worker: WorkerKind::Transfer,
            health,
            backlog: WorkerBacklog {
                pending: pending_transfer.len(),
                running: 0,
                blocked: 0,
                stale: 0,
                coverage: pair_diversity,
            },
            signals: vec![WorkerSignal {
                worker: WorkerKind::Transfer,
                kind: WorkerSignalKind::TransferPressure,
                domain: None,
                source_kind: None,
                salience: (pending_transfer.len() as f64 / 64.0).clamp(0.0, 1.0),
                payload: json!({
                    "eval_verified": eval_verified.len(),
                    "by_distance": by_distance,
                    "pair_diversity": pair_diversity,
                }),
            }],
            proposals: vec![
                WorkerProposal {
                    worker: WorkerKind::Transfer,
                    action: "verify_abstractions".into(),
                    priority: if !eval_verified.is_empty() {
                        0.82
                    } else {
                        0.25
                    },
                    payload: json!({"eval_verified": eval_verified.len()}),
                },
                WorkerProposal {
                    worker: WorkerKind::Transfer,
                    action: "spawn_transfer_tasks".into(),
                    priority: if !pending_transfer.is_empty() {
                        0.86
                    } else {
                        0.3
                    },
                    payload: json!({"pending_transfer": pending_transfer.len(), "by_distance": by_distance}),
                },
            ],
            payload: json!({
                "pending_transfer": pending_transfer.iter().take(8).map(|op| json!({
                    "id": op.id,
                    "source_domain": op.source_domain,
                    "target_domain": op.target_domain,
                    "distance": op.distance,
                    "confidence": op.confidence,
                })).collect::<Vec<_>>(),
                "by_distance": by_distance,
                "pair_diversity": pair_diversity,
            }),
        })
    }
}

impl SynthesizerWorker {
    pub fn tick(&self, db: &Db, health: WorkerHealth) -> Result<WorkerSnapshot> {
        let aged_sources = TransformSynthesizer.aged_frontier_sources(db, 12)?;
        let payload = TransformSynthesizer.summary_json(db);
        Ok(WorkerSnapshot {
            worker: WorkerKind::Synthesizer,
            health,
            backlog: WorkerBacklog {
                pending: aged_sources.len(),
                running: 0,
                blocked: 0,
                stale: 0,
                coverage: aged_sources
                    .iter()
                    .map(|source| source.domain.clone())
                    .collect::<std::collections::HashSet<_>>()
                    .len(),
            },
            signals: vec![WorkerSignal {
                worker: WorkerKind::Synthesizer,
                kind: WorkerSignalKind::FrontierPressure,
                domain: aged_sources.first().map(|source| source.domain.clone()),
                source_kind: None,
                salience: (aged_sources.len() as f64 / 12.0).clamp(0.0, 1.0),
                payload: json!({"aged_sources": aged_sources.len()}),
            }],
            proposals: vec![WorkerProposal {
                worker: WorkerKind::Synthesizer,
                action: "mine_frontier_synthesis".into(),
                priority: if !aged_sources.is_empty() { 0.74 } else { 0.2 },
                payload: json!({
                    "aged_sources": aged_sources.iter().take(6).map(|source| json!({
                        "domain": source.domain,
                        "source_kind": format!("{:?}", source.source_kind),
                        "count": source.expressions.len(),
                    })).collect::<Vec<_>>(),
                }),
            }],
            payload,
        })
    }
}

impl RetentionWorker {
    pub fn tick(&self, db: &Db, health: WorkerHealth) -> Result<WorkerSnapshot> {
        let repo = LearningRepo::new(db);
        let retention = repo.retention_review_summary()?;
        let source_counts = repo.source_task_counts(24)?;
        let pending_retention = source_counts
            .iter()
            .find(|row| row.source_kind == "retention_review")
            .map(|row| row.pending.max(0) as usize)
            .unwrap_or(0);
        let active = AbstractionRepo::new(db).active(128)?.len();
        Ok(WorkerSnapshot {
            worker: WorkerKind::Retention,
            health,
            backlog: WorkerBacklog {
                pending: pending_retention,
                running: 0,
                blocked: 0,
                stale: 0,
                coverage: active,
            },
            signals: vec![WorkerSignal {
                worker: WorkerKind::Retention,
                kind: WorkerSignalKind::RetentionPressure,
                domain: None,
                source_kind: Some("retention_review".into()),
                salience: (pending_retention as f64 / 48.0).clamp(0.0, 1.0),
                payload: json!({
                    "pending_retention": pending_retention,
                    "active_abstractions": active,
                    "retention_summary": retention,
                }),
            }],
            proposals: vec![WorkerProposal {
                worker: WorkerKind::Retention,
                action: "run_retention_review".into(),
                priority: if active > 0 { 0.78 } else { 0.22 },
                payload: json!({
                    "pending_retention": pending_retention,
                    "active_abstractions": active,
                }),
            }],
            payload: json!({
                "retention_summary": retention,
                "active_abstractions": active,
            }),
        })
    }
}

impl WorldModelWorker {
    pub fn tick(
        &self,
        db: &Db,
        last_wm_delta: &WorldModelDelta,
        breakdown: Option<&GroundedFailureBreakdown>,
        health: WorkerHealth,
    ) -> Result<WorkerSnapshot> {
        let repo = WorldModelRepo::new(db);
        let world = repo.report()?;
        let actionable_domains = repo.actionable_gap_reports(6)?;
        let top_gap_score = actionable_domains
            .first()
            .map(|report| report.gap_score)
            .unwrap_or(0.0);
        let pressure = last_wm_delta.surprise_score.max(
            breakdown
                .map(|row| (row.no_candidate + row.verifier_mismatch + row.route_rejected) as f64)
                .unwrap_or(0.0),
        );
        let priority = if !actionable_domains.is_empty() {
            (0.32 + (top_gap_score * 0.6) + (pressure / 10.0)).clamp(0.18, 0.92)
        } else if pressure > 0.0 {
            0.76
        } else {
            0.18
        };
        Ok(WorkerSnapshot {
            worker: WorkerKind::WorldModel,
            health,
            backlog: WorkerBacklog {
                pending: actionable_domains.len(),
                running: 0,
                blocked: 0,
                stale: 0,
                coverage: world.schema_count.max(0) as usize,
            },
            signals: vec![WorkerSignal {
                worker: WorkerKind::WorldModel,
                kind: WorkerSignalKind::SurprisePressure,
                domain: None,
                source_kind: None,
                salience: ((pressure / 4.0) + top_gap_score).clamp(0.0, 1.0),
                payload: json!({
                    "surprise_score": last_wm_delta.surprise_score,
                    "weak_causal_links": world.weak_causal_links,
                    "beliefs": world.belief_count,
                    "actionable_domains": actionable_domains.iter().map(|report| json!({
                        "domain": report.domain,
                        "gap_score": report.gap_score,
                        "weak_causal_links": report.weak_causal_links,
                        "bootstrap_hypothesis_count": report.bootstrap_hypothesis_count,
                        "unsupported_facts": report.unsupported_facts,
                    })).collect::<Vec<_>>(),
                }),
            }],
            proposals: vec![WorkerProposal {
                worker: WorkerKind::WorldModel,
                action: "revise_world_model".into(),
                priority,
                payload: json!({
                    "surprise_score": last_wm_delta.surprise_score,
                    "weak_causal_links": world.weak_causal_links,
                    "bootstrap_hypothesis_count": world.bootstrap_hypothesis_count,
                    "actionable_domains": actionable_domains.iter().map(|report| json!({
                        "domain": report.domain,
                        "gap_score": report.gap_score,
                        "weak_causal_links": report.weak_causal_links,
                        "bootstrap_hypothesis_count": report.bootstrap_hypothesis_count,
                        "unsupported_facts": report.unsupported_facts,
                    })).collect::<Vec<_>>(),
                }),
            }],
            payload: serde_json::to_value(world)?,
        })
    }
}

fn transfer_distance_counts(opportunities: &[sare_memory::TransferOpportunity]) -> Value {
    let mut counts = HashMap::<String, usize>::new();
    for opportunity in opportunities {
        let key = match opportunity.distance {
            sare_memory::TransferDistance::Near => "near",
            sare_memory::TransferDistance::Mid => "mid",
            sare_memory::TransferDistance::Far => "far",
        };
        *counts.entry(key.to_string()).or_default() += 1;
    }
    json!(counts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::LearningTask;

    #[test]
    fn learner_priority_drops_when_truth_is_blocked() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_learning_task(&LearningTask {
                task_key: "technology::blocked".into(),
                domain: "technology".into(),
                expression: "Explain queue depth growth under coordination overhead".into(),
                source_kind: "grounded_review".into(),
                artifact_key: "artifact::technology::blocked".into(),
                suite_name: "heldout".into(),
                priority: 1.0,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({}),
            })
            .unwrap();

        let healthy = WorkerHealth::default();
        let blocked = LearnerWorker
            .tick(&db, 12, true, 8, 12, healthy.clone())
            .unwrap();
        let normal = LearnerWorker.tick(&db, 12, false, 0, 0, healthy).unwrap();

        let blocked_priority = blocked.proposals[0].priority;
        let normal_priority = normal.proposals[0].priority;
        assert!(blocked_priority < normal_priority);
        assert!(blocked_priority < 0.96);
    }
}
