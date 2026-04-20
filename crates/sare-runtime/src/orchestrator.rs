use anyhow::Result;
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashMap};
use std::hash::{Hash, Hasher};

use sare_memory::{
    ConceptFormationRepo, Db, EpisodesRepo, GroundedSummary, LearningRepo, RescueRow,
    RetentionSummary, RunMarker, RuntimeHeartbeat, RuntimeRole, RuntimeStatus, SnapshotRecord,
    SourceReuseRow, SourceTaskCount, StrategyOutcomeUpdate, TaskQueueSummary, TaskResultUpdate,
    TransferEvent, TransferStats, TransferSuiteRow, WorldModelRepo,
};

use crate::acquisition::{AcquisitionPlanner, AcquisitionSuggestion};
use crate::affective::AffectiveEnergy;
use crate::agent::AgentSociety;
use crate::cognition::{CognitionContext, CognitionEngine};
use crate::consolidation::Consolidator;
use crate::curriculum::{CurriculumBroker, CurriculumPlan};
use crate::developmental_curriculum::DevelopmentalCurriculum;
use crate::embeddings::EmbeddingsIndex;
use crate::goal_setter::GoalSetter;
use crate::homeostasis::{DopamineState, DopamineSystem, HomeostaticState, HomeostaticSystem};
use crate::latent_memory::LatentMemory;
use crate::meta::MetaEngine;
use crate::reflection::ReflectionEngine;
use crate::self_model::{SelfModelEngine, SelfModelSnapshot};
use crate::social::{SocialConsensus, SocialCoordinator};
use crate::solver::{LearnCycleReport, SolveItem, SolveLoop};
use crate::synthesizer::TransformSynthesizer;
use crate::task_generator::InternalTaskGenerator;
use crate::working_memory::WorkingMemoryEngine;
use crate::world::WorldSimulator;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomyConfig {
    pub tier1_always_on: bool,
    pub tier2_enabled: bool,
    pub tier3_enabled: bool,
    pub tier2_batch_cap: usize,
    pub tier3_batch_cap: usize,
    pub surprise_threshold: f64,
    pub concept_promotion_pass_rate: f64,
    pub self_model_update_interval_secs: u64,
    pub retention_max_share: f64,
    pub generalization_min_share: f64,
    pub uncertainty_min_share: f64,
    pub fallback_exclude_sources: Vec<String>,
    pub generalization_spawn_per_promotion: usize,
    pub uncertainty_spawn_per_surprise: usize,
}

impl Default for AutonomyConfig {
    fn default() -> Self {
        Self {
            tier1_always_on: true,
            tier2_enabled: true,
            tier3_enabled: true,
            tier2_batch_cap: 500,
            tier3_batch_cap: 200,
            surprise_threshold: 2.0,
            concept_promotion_pass_rate: 0.5,
            self_model_update_interval_secs: 300,
            retention_max_share: 0.15,
            generalization_min_share: 0.40,
            uncertainty_min_share: 0.25,
            fallback_exclude_sources: vec!["retention_review".into()],
            generalization_spawn_per_promotion: 4,
            uncertainty_spawn_per_surprise: 4,
        }
    }
}

#[derive(Debug, Clone)]
pub struct OrchestratorConfig {
    pub role: RuntimeRole,
    pub pid: Option<i64>,
    pub code_version: String,
    pub snapshot_interval_seconds: i64,
    pub autonomy: AutonomyConfig,
}

impl Default for OrchestratorConfig {
    fn default() -> Self {
        Self {
            role: RuntimeRole::Cli,
            pid: None,
            code_version: env!("CARGO_PKG_VERSION").to_string(),
            snapshot_interval_seconds: 900,
            autonomy: AutonomyConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeOverview {
    pub status: RuntimeStatus,
    pub learning_live: Value,
    pub learning_audit: Value,
    pub dashboard: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeTruthSnapshot {
    pub generated_at: chrono::DateTime<Utc>,
    pub status: RuntimeStatus,
    pub transfer: TransferStats,
    pub grounded: Option<GroundedSummary>,
    pub retention: Option<RetentionSummary>,
    pub task_queue: TaskQueueSummary,
    pub source_reuse: Vec<SourceReuseRow>,
    pub rescue: Vec<RescueRow>,
    pub transfer_suites: Vec<TransferSuiteRow>,
    pub acquisition_plan: Vec<AcquisitionSuggestion>,
    pub curriculum: CurriculumPlan,
    pub developmental: Value,
    pub live_domain_rates: HashMap<String, f64>,
    pub latest_snapshot: Option<SnapshotRecord>,
    pub grounded_failure_breakdown: Option<GroundedFailureBreakdown>,
    pub truth_gate_report: TruthGateReport,
    pub truth_gate_passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RepeatedExpressionHotspot {
    pub expression: String,
    pub domain: String,
    pub count: usize,
    pub solved: usize,
    pub failed: usize,
    pub formulaic: bool,
    pub symbolic_domain: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RepeatedExpressionLeakReport {
    pub recent_events: usize,
    pub hotspot_count: usize,
    pub duplicate_events: usize,
    pub duplicate_ratio: f64,
    pub formulaic_hotspots: usize,
    pub max_repeat: usize,
    pub score: f64,
    pub top_hotspots: Vec<RepeatedExpressionHotspot>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransferQualityReport {
    pub runtime_attempts: i64,
    pub runtime_successes: i64,
    pub runtime_success_rate: f64,
    pub verified_runs: i64,
    pub verified_successes: i64,
    pub verified_success_rate: f64,
    pub heldout_target_wins: i64,
    pub heldout_target_tests: i64,
    pub heldout_pass_rate: f64,
    pub verification_coverage: f64,
    pub evidence_missing: bool,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GroundedLearningReport {
    pub grounded_success_rate: f64,
    pub non_symbolic_queue_share: f64,
    pub active_non_symbolic_domains: usize,
    pub active_symbolic_domains: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct GroundedFailureBreakdown {
    pub attempted_grounded: usize,
    pub solved_grounded: usize,
    pub semantically_empty: usize,
    pub no_evidence: usize,
    pub no_candidate: usize,
    pub verifier_mismatch: usize,
    pub route_rejected: usize,
    pub verified_candidates: usize,
    pub composed_candidates: usize,
}

impl GroundedFailureBreakdown {
    fn total_failures(&self) -> usize {
        self.semantically_empty
            + self.no_evidence
            + self.no_candidate
            + self.verifier_mismatch
            + self.route_rejected
    }

    fn grounded_pressure_bonus(&self) -> i64 {
        let repair_pressure =
            self.no_candidate + self.verifier_mismatch + self.route_rejected + self.no_evidence;
        ((repair_pressure as i64) * 3).min(48)
    }

    fn uncertainty_pressure_bonus(&self) -> i64 {
        let uncertainty_pressure = self.no_candidate + self.verifier_mismatch + self.route_rejected;
        ((uncertainty_pressure as i64) * 2).min(36)
    }

    fn should_refresh_self_model(&self) -> bool {
        self.no_candidate + self.verifier_mismatch + self.route_rejected >= 4
            || self.total_failures() >= 6
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SymbolicDominanceReport {
    pub recent_symbolic_episode_share: f64,
    pub formulaic_hotspot_share: f64,
    pub repeated_symbolic_hotspots: usize,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TruthGateReport {
    pub passed: bool,
    pub status: String,
    pub score: f64,
    pub reasons: Vec<String>,
    pub repeated_expression_leak: RepeatedExpressionLeakReport,
    pub verified_transfer: TransferQualityReport,
    pub grounded_learning: GroundedLearningReport,
    pub symbolic_dominance: SymbolicDominanceReport,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PredictiveSnapshot {
    pub total_predictions: usize,
    pub correct_predictions: usize,
    pub average_surprise_by_domain: HashMap<String, f64>,
    pub top_domain: Option<String>,
    pub top_domain_surprise: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Default)]
pub struct WorkspaceFocus {
    pub module: String,
    pub domain: Option<String>,
    pub source_kind: Option<String>,
    pub score: f64,
    pub content: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainSnapshot {
    pub generated_at: chrono::DateTime<Utc>,
    pub runtime: RuntimeStatus,
    pub truth: RuntimeTruthSnapshot,
    pub memory_systems: Value,
    pub homeostasis: HomeostaticState,
    pub dopamine: DopamineState,
    pub predictive: PredictiveSnapshot,
    pub overnight_delta: Value,
    pub last_cycle: Option<LearnCycleReport>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DaemonCycleSummary {
    pub report: LearnCycleReport,
    pub cycle_batch_size: usize,
    pub corpus_slices: usize,
    pub solve_rate: f64,
    pub truth_gate_passed: bool,
}

pub struct Orchestrator {
    pub config: OrchestratorConfig,
    pub solve_loop: SolveLoop,
    pub acquisition_planner: AcquisitionPlanner,
    pub curriculum_broker: CurriculumBroker,
    pub cognition_engine: CognitionEngine,
    pub reflection_engine: ReflectionEngine,
    pub meta_engine: MetaEngine,
    pub world_simulator: WorldSimulator,
    pub agent_society: AgentSociety,
    pub social_coordinator: SocialCoordinator,
    pub homeostasis: HomeostaticSystem,
    pub dopamine: DopamineSystem,
    pub goal_setter: GoalSetter,
    pub affective: AffectiveEnergy,
    pub task_generator: InternalTaskGenerator,
    /// Manages tiered autonomous ingestion.
    pub corpus_manager: sare_ingest::CorpusManager,
    /// Cached self-model snapshot — refreshed every UPDATE_INTERVAL_SECS.
    pub cached_self_model: Option<SelfModelSnapshot>,
    pub frontier_manager: crate::frontier_manager::FrontierManager,
    /// Last world model delta from ingestion.
    pub last_wm_delta: sare_ingest::WorldModelDelta,
    pub workspace_focus: Option<WorkspaceFocus>,
    last_cycle_at: Option<chrono::DateTime<Utc>>,
    last_snapshot_at: Option<chrono::DateTime<Utc>>,
    last_self_model_at: Option<chrono::DateTime<Utc>>,
}

impl Orchestrator {
    pub fn new(config: OrchestratorConfig) -> Self {
        let _inject_path = std::env::current_dir()
            .unwrap_or_default()
            .join("sources")
            .join("inject");
        Self {
            config,
            solve_loop: SolveLoop::default(),
            acquisition_planner: AcquisitionPlanner,
            curriculum_broker: CurriculumBroker,
            cognition_engine: CognitionEngine,
            reflection_engine: ReflectionEngine,
            meta_engine: MetaEngine,
            world_simulator: WorldSimulator,
            agent_society: AgentSociety,
            social_coordinator: SocialCoordinator,
            homeostasis: HomeostaticSystem::new(),
            dopamine: DopamineSystem::new(),
            goal_setter: GoalSetter::default(),
            affective: AffectiveEnergy::default(),
            task_generator: InternalTaskGenerator,
            corpus_manager: sare_ingest::CorpusManager::default_with_inject(
                std::path::PathBuf::from("sources/inject"),
            ),
            frontier_manager: crate::frontier_manager::FrontierManager,
            cached_self_model: None,
            last_wm_delta: sare_ingest::WorldModelDelta::default(),
            workspace_focus: None,
            last_cycle_at: None,
            last_snapshot_at: None,
            last_self_model_at: None,
        }
    }

    pub fn boot(&mut self, db: &Db) -> Result<RuntimeStatus> {
        let repo = LearningRepo::new(db);
        let now = Utc::now();
        self.homeostasis = HomeostaticSystem::load_or_default(db)?;
        self.dopamine = DopamineSystem::load_or_default(db)?;
        self.goal_setter = GoalSetter::load(db).unwrap_or_default();
        self.affective = AffectiveEnergy::load(db).unwrap_or_default();
        self.corpus_manager.load_progress(db)?;
        self.cached_self_model = SelfModelEngine::load_latest(db)?;
        self.last_cycle_at = Some(now);
        self.last_self_model_at = Some(now);
        repo.upsert_heartbeat(&RuntimeHeartbeat {
            role: self.config.role.clone(),
            pid: self.config.pid,
            code_version: self.config.code_version.clone(),
            status: "booting".into(),
            healthy: true,
            updated_at: now,
            payload: json!({}),
        })?;
        repo.write_run_marker(&RunMarker {
            role: self.config.role.clone(),
            pid: self.config.pid,
            code_version: self.config.code_version.clone(),
            status: "booting".into(),
            booted_at: now,
            updated_at: now,
        })?;
        let status = self.upsert_status(
            db,
            "booting",
            true,
            json!({"booted_at": now.to_rfc3339(), "role": self.config.role.as_str()}),
        )?;
        self.ensure_seed_learning_state(db)?;
        self.homeostasis.persist(db)?;
        self.dopamine.persist(db)?;
        self.goal_setter.save(db)?;
        self.affective.save(db)?;
        Ok(status)
    }

    pub fn set_workspace_focus(&mut self, db: &Db, focus: Option<WorkspaceFocus>) -> Result<()> {
        self.workspace_focus = focus.clone();
        LearningRepo::new(db).save_snapshot(
            "workspace_focus",
            &match focus {
                Some(focus) => serde_json::to_value(focus)?,
                None => Value::Null,
            },
        )?;
        Ok(())
    }

    pub fn run_learn_cycle(&mut self, db: &Db, items: &[SolveItem]) -> Result<LearnCycleReport> {
        self.upsert_status(db, "running", true, json!({"phase": "learn_cycle"}))?;
        self.plan_weak_domain_artifacts(db, items)?;
        let report = self.solve_loop.run_batch(db, items)?;
        let grounded_failure_breakdown = grounded_failure_breakdown(&report);
        self.persist_learning_state(db, &report)?;
        LearningRepo::new(db).save_snapshot(
            "grounded_failure_breakdown",
            &serde_json::to_value(&grounded_failure_breakdown)?,
        )?;
        self.maybe_seed_maintenance_tasks(db, Some(&grounded_failure_breakdown))?;
        self.maybe_write_snapshot(db, Some(&report))?;
        self.upsert_status(
            db,
            "running",
            true,
            json!({
                "phase": "idle",
                "solves_attempted": report.stats.attempted,
                "solves_succeeded": report.stats.solved,
                "grounded_failure_breakdown": grounded_failure_breakdown,
            }),
        )?;
        Ok(report)
    }

    fn run_task_queue_cycle_internal(
        &mut self,
        db: &Db,
        limit: usize,
        write_snapshot: bool,
        seed_maintenance: bool,
    ) -> Result<LearnCycleReport> {
        self.upsert_status(db, "running", true, json!({"phase": "task_queue"}))?;
        self.plan_weak_domain_artifacts(db, &[])?;
        let repo = LearningRepo::new(db);
        if seed_maintenance {
            self.maybe_seed_maintenance_tasks(db, None)?;
        }
        let purged = self.purge_stale_pending_tasks(db)?;
        if purged > 0 {
            repo.save_snapshot(
                "stale_queue_cleanup",
                &json!({
                    "purged": purged,
                    "status": "obsolete",
                    "reason": "stale_thin_symbolic_cleanup",
                }),
            )?;
        }
        repo.reprioritize_learning_tasks()?;
        let self_model = self.cached_self_model.as_ref().cloned().unwrap_or_default();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            db,
            &self_model,
            &self.last_wm_delta,
        )?;

        let curriculum = self.curriculum_broker.plan_cycle(
            db,
            &self.acquisition_planner,
            &self.meta_engine,
            &self_model,
            &policy,
            &self.last_wm_delta,
            &self.config.autonomy,
            limit,
        )?;
        let mut tasks: Vec<_> = curriculum
            .tasks
            .iter()
            .cloned()
            .map(|entry| entry.task)
            .collect();
        tasks.sort_by(|a, b| {
            self.compute_information_value(db, b, &policy)
                .unwrap_or(b.priority)
                .partial_cmp(
                    &self
                        .compute_information_value(db, a, &policy)
                        .unwrap_or(a.priority),
                )
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let task_keys: Vec<String> = tasks.iter().map(|task| task.task_key.clone()).collect();
        repo.set_learning_tasks_status(&task_keys, "running")?;
        let items: Vec<SolveItem> = tasks.iter().cloned().map(task_to_solve_item).collect();
        let report = match self.solve_loop.run_batch(db, &items) {
            Ok(report) => report,
            Err(error) => {
                reset_tasks_to_pending(&repo, &tasks)?;
                return Err(error);
            }
        };
        let grounded_failure_breakdown = grounded_failure_breakdown(&report);
        self.persist_learning_state(db, &report)?;
        repo.save_snapshot(
            "grounded_failure_breakdown",
            &serde_json::to_value(&grounded_failure_breakdown)?,
        )?;
        if seed_maintenance {
            self.maybe_seed_maintenance_tasks(db, Some(&grounded_failure_breakdown))?;
        }
        if !tasks.is_empty() {
            let mut hypothesis_feedback_events = Vec::new();
            let mut task_result_updates = Vec::with_capacity(tasks.len());
            let mut strategy_updates = Vec::with_capacity(tasks.len());
            for (task, item) in tasks.iter().zip(report.per_item.iter()) {
                let merged_result = merge_task_result_metadata(&task.last_result, item);
                task_result_updates.push(TaskResultUpdate {
                    task_key: task.task_key.clone(),
                    solved: item.solved,
                    status: if item.solved { "done" } else { "failed" }.to_string(),
                    result: merged_result.clone(),
                });
                if let Some(event) =
                    apply_hypothesis_feedback(db, &task.domain, &merged_result, item.solved)?
                {
                    hypothesis_feedback_events.push(event);
                }

                // Credit assignment for strategy
                let algo = &item.algorithm_used;
                let energy_gain = item
                    .initial_energy
                    .zip(item.final_energy)
                    .map(|(i, f)| (i - f).max(0.0))
                    .unwrap_or(0.0);
                strategy_updates.push(StrategyOutcomeUpdate {
                    strategy_key: algo.clone(),
                    domain: task.domain.clone(),
                    difficulty: 0.5,
                    success: item.solved,
                    energy_gain,
                });

                // If failed, move to persistent frontier
                if !item.solved
                    && (task.source_kind == "file_learning" || task.source_kind == "hard_problem")
                {
                    let _ = crate::frontier_manager::FrontierManager::introduce_to_frontier(
                        db,
                        &task.task_key,
                    );
                }
            }
            repo.record_task_results_batch(&task_result_updates)?;
            repo.record_strategy_outcomes_batch(&strategy_updates)?;
            if !hypothesis_feedback_events.is_empty() {
                repo.save_snapshot(
                    "hypothesis_feedback",
                    &json!({
                        "count": hypothesis_feedback_events.len(),
                        "events": hypothesis_feedback_events,
                    }),
                )?;
            }
        }
        if write_snapshot {
            self.maybe_write_snapshot(db, Some(&report))?;
        }
        self.upsert_status(
            db,
            "running",
            true,
            json!({
                "phase": "idle",
                "focus_domains": curriculum.focus_domains,
                "lane_targets": curriculum.lane_targets,
                "lane_distribution": curriculum.lane_distribution,
                "queue_items": items.len(),
                "solves_attempted": report.stats.attempted,
                "solves_succeeded": report.stats.solved,
                "grounded_failure_breakdown": grounded_failure_breakdown,
            }),
        )?;
        Ok(report)
    }

    fn compute_information_value(
        &self,
        db: &Db,
        task: &sare_memory::LearningTask,
        policy: &crate::learning_policy::AutonomousQuotas,
    ) -> Result<f64> {
        let world_repo = WorldModelRepo::new(db);
        let source_gain = policy
            .source_expected_gain
            .get(&task.source_kind)
            .copied()
            .unwrap_or(0.52);
        let mut score = task.priority + (source_gain - 0.5) * 2.2;
        let goal_bonus = policy
            .goal_weights
            .get(&task.domain)
            .copied()
            .map(|weight| (weight - 1.0).max(0.0) * 1.1)
            .unwrap_or(0.0);
        let curiosity_bonus = policy
            .curiosity_weights
            .get(&task.domain)
            .copied()
            .unwrap_or(0.0)
            .min(1.2);
        score += goal_bonus + curiosity_bonus;
        if policy.workspace_focus_domain.as_deref() == Some(task.domain.as_str()) {
            score += (0.25 + policy.workspace_focus_score * 0.55).min(1.0);
        }
        if policy.workspace_focus_source.as_deref() == Some(task.source_kind.as_str()) {
            score += 0.22;
        }

        if task.heldout {
            score += 0.35;
        }

        if matches!(
            task.source_kind.as_str(),
            "grounded_review" | "uncertainty_reduction" | "contradiction_probe" | "transfer_probe"
        ) {
            score += 0.45;
        }

        if let Ok(gap) = world_repo.causal_gap_report(&task.domain) {
            score += gap.gap_score.min(1.0) * 0.7;
            score += gap.mirrored_belief_ratio.min(1.0) * 0.45;
            if matches!(
                task.source_kind.as_str(),
                "grounded_review" | "uncertainty_reduction" | "contradiction_probe"
            ) {
                score += (gap.unsupported_facts.min(3) as f64) * 0.12;
                score += (gap.weak_causal_links.min(3) as f64) * 0.12;
            }
        }

        if let Some(generator_kind) = task
            .last_result
            .get("generator_kind")
            .and_then(Value::as_str)
        {
            if matches!(
                generator_kind,
                "world_model_repair"
                    | "distribution_shift_probe"
                    | "cross_representation_followup"
                    | "semantic_memory_transfer"
                    | "latent_memory_transfer"
                    | "hypothesis_probe"
            ) {
                score += 0.55;
            }
            if generator_kind.contains("concept_generalization")
                && symbolic_bias_domain(&task.domain)
            {
                score -= 0.35;
            }
        }

        if symbolic_bias_domain(&task.domain)
            && matches!(
                task.source_kind.as_str(),
                "failure_replay" | "concept_generalization"
            )
        {
            score -= 0.5;
        }

        Ok(score)
    }

    pub fn run_task_queue_cycle(&mut self, db: &Db, limit: usize) -> Result<LearnCycleReport> {
        self.run_task_queue_cycle_internal(db, limit, true, true)
    }

    pub fn status(&self, db: &Db) -> Result<RuntimeStatus> {
        let repo = LearningRepo::new(db);
        Ok(repo
            .runtime_status(self.config.role.clone())?
            .unwrap_or(RuntimeStatus {
                role: self.config.role.clone(),
                healthy: false,
                updated_at: Utc::now(),
                pid: self.config.pid,
                code_version: self.config.code_version.clone(),
                status: "unknown".into(),
                payload: Value::Null,
            }))
    }

    pub fn learning_live(&self, db: &Db) -> Result<Value> {
        let repo = LearningRepo::new(db);
        let transfer = repo.transfer_stats()?;
        let latest_snapshot = repo.latest_snapshot("runtime")?;
        let latest_grounded = repo.latest_grounded_summary()?;
        let latest_retention = repo.latest_retention_summary()?;
        let grounded_failure_breakdown = self.latest_grounded_failure_breakdown(db)?;
        let truth_gate = self.learning_truth_gate(db)?;
        let acquisition_plan = self.recommended_acquisition(db)?;
        let task_queue = repo.task_queue_summary()?;
        let developmental = self.developmental_status(db)?;
        let self_model = self.cached_self_model.as_ref().cloned().unwrap_or_default();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            db,
            &self_model,
            &self.last_wm_delta,
        )?;
        let curriculum = self.curriculum_broker.plan_cycle(
            db,
            &self.acquisition_planner,
            &self.meta_engine,
            &self_model,
            &policy,
            &self.last_wm_delta,
            &self.config.autonomy,
            8,
        )?;
        let (frontier_total, frontier_pending) = repo.frontier_counts().unwrap_or((0, 0));
        let strategy_scorecard = repo.strategy_scorecard_summary(10).unwrap_or_default();
        Ok(json!({
            "source_of_truth": "runtime_snapshot",
            "measured": latest_snapshot.is_some(),
            "goal_setter": self.goal_setter.status_json(),
            "affective": self.affective.stats(),
            "workspace_focus": self.workspace_focus,
            "transfer_runtime": {
                "attempts": transfer.runtime_transfer_attempts,
                "successes": transfer.runtime_transfer_successes,
            },
            "transfer_verified": {
                "runs": transfer.verified_transfer_runs,
                "successes": transfer.verified_transfer_successes,
                "heldout_target_wins": transfer.heldout_target_wins,
                "heldout_target_tests": transfer.heldout_target_tests,
            },
            "grounded": latest_grounded,
            "retention": latest_retention,
            "acquisition_plan": acquisition_plan,
            "curriculum": curriculum,
            "developmental_curriculum": developmental,
            "autonomy_state": {
                "frontier": {
                    "total": frontier_total,
                    "pending": frontier_pending,
                },
                "strategy_scorecard": strategy_scorecard,
            },
            "task_queue": task_queue,
            "latest_snapshot": latest_snapshot,
            "grounded_failure_breakdown": grounded_failure_breakdown,
            "truth_gate": truth_gate,
        }))
    }

    pub fn learning_audit(&self, db: &Db) -> Result<Value> {
        let repo = LearningRepo::new(db);
        let transfer = repo.transfer_stats()?;
        let rescue_rows = repo.rescue_rows()?;
        let source_reuse = repo.source_reuse_rows()?;
        let latest_snapshot = repo.latest_snapshot("runtime")?;
        let grounded_failure_breakdown = self.latest_grounded_failure_breakdown(db)?;
        let truth_gate = self.learning_truth_gate(db)?;
        let acquisition_plan = self.recommended_acquisition(db)?;
        let task_queue = repo.task_queue_summary()?;
        let developmental = self.developmental_status(db)?;
        let transfer_suites = repo.transfer_suite_rows()?;
        let self_model = self.cached_self_model.as_ref().cloned().unwrap_or_default();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            db,
            &self_model,
            &self.last_wm_delta,
        )?;
        let curriculum = self.curriculum_broker.plan_cycle(
            db,
            &self.acquisition_planner,
            &self.meta_engine,
            &self_model,
            &policy,
            &self.last_wm_delta,
            &self.config.autonomy,
            8,
        )?;
        let intelligence = self.runtime_intelligence(db, &curriculum)?;
        let heldout_pass_rate = if transfer.heldout_target_tests > 0 {
            transfer.heldout_target_wins as f64 / transfer.heldout_target_tests as f64
        } else {
            0.0
        };
        let recent_runtime = repo.recent_snapshots("runtime", 24)?;
        let recent_hypothesis_feedback = repo.recent_snapshots("hypothesis_feedback", 24)?;
        let recent_world_revisions = repo.recent_snapshots("world_model_revision", 24)?;
        let recent_working_attention_training =
            repo.recent_snapshots("working_attention_training", 24)?;
        let latest_working_attention_training =
            repo.latest_snapshot("working_attention_training")?;
        let live_domain_count = repo.live_domain_rates(64)?.len();
        let long_run_stress = json!({
            "runtime_cycles": recent_runtime.len(),
            "hypothesis_feedback_events": recent_hypothesis_feedback.iter().map(|s| {
                s.payload.get("count").and_then(Value::as_u64).unwrap_or(0)
            }).sum::<u64>(),
            "world_revision_events": recent_world_revisions.len(),
            "active_domain_diversity": live_domain_count,
            "heldout_pass_rate": heldout_pass_rate,
            "verified_transfer_successes": transfer.verified_transfer_successes,
            "runtime_transfer_attempts": transfer.runtime_transfer_attempts,
            "working_attention_trains": recent_working_attention_training.len(),
            "working_attention_samples": latest_working_attention_training
                .as_ref()
                .and_then(|s| s.payload.get("samples_used"))
                .and_then(Value::as_u64)
                .unwrap_or(0),
            "working_attention_mae": latest_working_attention_training
                .as_ref()
                .and_then(|s| s.payload.get("training_mae"))
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        });
        Ok(json!({
            "source_of_truth": "sqlite",
            "measured": true,
            "goal_setter": self.goal_setter.status_json(),
            "affective": self.affective.stats(),
            "workspace_focus": self.workspace_focus,
            "heldout_pass_rate": heldout_pass_rate,
            "transfer": {
                "runtime": transfer,
                "verified_pass_rate": heldout_pass_rate,
            },
            "transfer_suites": transfer_suites,
            "transform_rescue": rescue_rows,
            "source_reuse": source_reuse,
            "acquisition_plan": acquisition_plan,
            "curriculum": curriculum,
            "developmental_curriculum": developmental,
            "intelligence": intelligence,
            "task_queue": task_queue,
            "latest_snapshot": latest_snapshot,
            "grounded_failure_breakdown": grounded_failure_breakdown,
            "long_run_stress": long_run_stress,
            "truth_gate": truth_gate,
        }))
    }

    pub fn learning_truth_gate(&self, db: &Db) -> Result<TruthGateReport> {
        let transfer = self.verified_transfer_quality(db)?;
        let grounded = self.grounded_learning_score(db)?;
        let replay = self.repeated_expression_leak(db)?;
        let symbolic = self.symbolic_dominance_score(db, &replay)?;

        let replay_blocked = replay.score >= 0.55 || replay.max_repeat >= 6;
        let symbolic_blocked = symbolic.score >= 0.68 && replay.hotspot_count > 0;
        let enough_generalization = transfer.score >= 0.35 || grounded.score >= 0.55;

        let passed = !replay_blocked && !symbolic_blocked && enough_generalization;
        let score = (((1.0 - replay.score) * 0.35)
            + (transfer.score * 0.25)
            + (grounded.score * 0.25)
            + ((1.0 - symbolic.score) * 0.15))
            * 100.0;

        let mut reasons = Vec::new();
        if replay_blocked {
            reasons.push(format!(
                "high repeat leakage: {} hotspots, max {}x replay",
                replay.hotspot_count, replay.max_repeat
            ));
        }
        if symbolic_blocked {
            reasons.push(format!(
                "symbolic/formulaic activity dominates recent learning ({:.0}%)",
                symbolic.recent_symbolic_episode_share * 100.0
            ));
        }
        if !enough_generalization {
            if transfer.evidence_missing {
                reasons.push("verified transfer evidence is still thin".into());
            }
            if grounded.score < 0.55 {
                reasons.push("grounded/non-symbolic learning share is still weak".into());
            }
        }
        if reasons.is_empty() {
            reasons.push("progress is grounded enough to trust".into());
        }

        Ok(TruthGateReport {
            passed,
            status: if passed {
                "trusted".into()
            } else if replay_blocked || symbolic_blocked {
                "blocked".into()
            } else {
                "monitor".into()
            },
            score: round2(score),
            reasons,
            repeated_expression_leak: replay,
            verified_transfer: transfer,
            grounded_learning: grounded,
            symbolic_dominance: symbolic,
        })
    }

    fn repeated_expression_leak(&self, db: &Db) -> Result<RepeatedExpressionLeakReport> {
        let episodes = recent_episode_window(db, 120)?;
        let mut counts: HashMap<String, RepeatedExpressionHotspot> = HashMap::new();

        for episode in episodes {
            let normalized = normalize_expression(&episode.problem);
            if normalized.is_empty() {
                continue;
            }
            let entry = counts
                .entry(normalized)
                .or_insert_with(|| RepeatedExpressionHotspot {
                    expression: episode.problem.clone(),
                    domain: episode.domain.clone(),
                    count: 0,
                    solved: 0,
                    failed: 0,
                    formulaic: is_formulaic_expression(&episode.problem),
                    symbolic_domain: symbolic_bias_domain(&episode.domain),
                });
            entry.count += 1;
            entry.formulaic |= is_formulaic_expression(&episode.problem);
            entry.symbolic_domain |= symbolic_bias_domain(&episode.domain);
            if episode.solved {
                entry.solved += 1;
            } else {
                entry.failed += 1;
            }
        }

        let recent_events = counts.values().map(|row| row.count).sum::<usize>();
        let mut hotspots: Vec<_> = counts.into_values().filter(|row| row.count >= 3).collect();
        hotspots.sort_by(|a, b| {
            b.count
                .cmp(&a.count)
                .then_with(|| a.expression.cmp(&b.expression))
        });

        let duplicate_events = hotspots
            .iter()
            .map(|row| row.count.saturating_sub(1))
            .sum::<usize>();
        let hotspot_count = hotspots.len();
        let formulaic_hotspots = hotspots
            .iter()
            .filter(|row| row.formulaic || row.symbolic_domain)
            .count();
        let max_repeat = hotspots.iter().map(|row| row.count).max().unwrap_or(0);
        let duplicate_ratio = ratio(duplicate_events as f64, recent_events as f64);
        let hotspot_formula_share = ratio(formulaic_hotspots as f64, hotspot_count.max(1) as f64);
        let mut score = (duplicate_ratio * 1.45) + (hotspot_formula_share * 0.35);
        if max_repeat >= 6 {
            score += 0.2;
        }
        if hotspot_count == 0 {
            score = 0.0;
        }
        hotspots.truncate(8);

        Ok(RepeatedExpressionLeakReport {
            recent_events,
            hotspot_count,
            duplicate_events,
            duplicate_ratio: round3(duplicate_ratio),
            formulaic_hotspots,
            max_repeat,
            score: round3(score.clamp(0.0, 1.0)),
            top_hotspots: hotspots,
        })
    }

    fn verified_transfer_quality(&self, db: &Db) -> Result<TransferQualityReport> {
        let transfer = LearningRepo::new(db).transfer_stats()?;
        let runtime_success_rate = ratio(
            transfer.runtime_transfer_successes as f64,
            transfer.runtime_transfer_attempts as f64,
        );
        let verified_success_rate = ratio(
            transfer.verified_transfer_successes as f64,
            transfer.verified_transfer_runs as f64,
        );
        let heldout_pass_rate = ratio(
            transfer.heldout_target_wins as f64,
            transfer.heldout_target_tests as f64,
        );
        let verification_coverage = if transfer.runtime_transfer_attempts > 0 {
            ratio(
                transfer.verified_transfer_runs as f64,
                transfer.runtime_transfer_attempts as f64,
            )
        } else if transfer.verified_transfer_runs > 0 || transfer.heldout_target_tests > 0 {
            1.0
        } else {
            0.0
        };
        let evidence_missing =
            transfer.verified_transfer_runs == 0 && transfer.heldout_target_tests == 0;
        let score = if evidence_missing {
            runtime_success_rate * 0.15
        } else {
            (heldout_pass_rate * 0.55)
                + (verified_success_rate * 0.25)
                + (verification_coverage * 0.20)
        };

        Ok(TransferQualityReport {
            runtime_attempts: transfer.runtime_transfer_attempts,
            runtime_successes: transfer.runtime_transfer_successes,
            runtime_success_rate: round3(runtime_success_rate),
            verified_runs: transfer.verified_transfer_runs,
            verified_successes: transfer.verified_transfer_successes,
            verified_success_rate: round3(verified_success_rate),
            heldout_target_wins: transfer.heldout_target_wins,
            heldout_target_tests: transfer.heldout_target_tests,
            heldout_pass_rate: round3(heldout_pass_rate),
            verification_coverage: round3(verification_coverage),
            evidence_missing,
            score: round3(score.clamp(0.0, 1.0)),
        })
    }

    fn grounded_learning_score(&self, db: &Db) -> Result<GroundedLearningReport> {
        let repo = LearningRepo::new(db);
        let grounded_summary = repo
            .latest_grounded_summary()?
            .or_else(|| repo.grounded_learning_summary().ok().flatten());
        let grounded_success_rate = grounded_summary
            .as_ref()
            .map(|summary| summary.success_rate)
            .unwrap_or(0.0);
        let live_domain_rates = repo.live_domain_rates(64)?;
        let total_queue: i64 = live_domain_rates
            .iter()
            .map(|row| row.pending_tasks + row.running_tasks)
            .sum();
        let non_symbolic_queue: i64 = live_domain_rates
            .iter()
            .filter(|row| !symbolic_bias_domain(&row.domain))
            .map(|row| row.pending_tasks + row.running_tasks)
            .sum();
        let active_non_symbolic_domains = live_domain_rates
            .iter()
            .filter(|row| {
                !symbolic_bias_domain(&row.domain)
                    && (row.total_episodes > 0 || row.pending_tasks > 0 || row.running_tasks > 0)
            })
            .count();
        let active_symbolic_domains = live_domain_rates
            .iter()
            .filter(|row| {
                symbolic_bias_domain(&row.domain)
                    && (row.total_episodes > 0 || row.pending_tasks > 0 || row.running_tasks > 0)
            })
            .count();
        let non_symbolic_queue_share = ratio(non_symbolic_queue as f64, total_queue as f64);
        let score = (grounded_success_rate * 0.60) + (non_symbolic_queue_share * 0.40);

        Ok(GroundedLearningReport {
            grounded_success_rate: round3(grounded_success_rate),
            non_symbolic_queue_share: round3(non_symbolic_queue_share),
            active_non_symbolic_domains,
            active_symbolic_domains,
            score: round3(score.clamp(0.0, 1.0)),
        })
    }

    fn latest_grounded_failure_breakdown(
        &self,
        db: &Db,
    ) -> Result<Option<GroundedFailureBreakdown>> {
        Ok(LearningRepo::new(db)
            .latest_snapshot("grounded_failure_breakdown")?
            .and_then(|snapshot| serde_json::from_value(snapshot.payload).ok()))
    }

    fn developmental_status(&self, db: &Db) -> Result<Value> {
        let repo = LearningRepo::new(db);
        let grounded = repo
            .latest_grounded_summary()?
            .or_else(|| repo.grounded_learning_summary().ok().flatten());
        let transfer = repo.transfer_stats()?;
        let verified_transfer_rate = if transfer.verified_transfer_runs > 0 {
            ratio(
                transfer.verified_transfer_successes as f64,
                transfer.verified_transfer_runs as f64,
            )
        } else {
            ratio(
                transfer.heldout_target_wins as f64,
                transfer.heldout_target_tests as f64,
            )
        };
        let mut developmental = DevelopmentalCurriculum::load(db)?;
        developmental.refresh_progress_signals(
            grounded
                .as_ref()
                .map(|summary| summary.success_rate)
                .unwrap_or(0.0),
            verified_transfer_rate,
        );
        let mut status = developmental.status_json();
        if let Some(obj) = status.as_object_mut() {
            obj.insert(
                "integration_state".into(),
                json!({
                    "orchestrator_connected": true,
                    "goal_setter_connected": false,
                    "global_workspace_connected": false,
                    "progression_basis": [
                        "global_solve_rate",
                        "grounded_success_rate",
                        "verified_transfer_rate",
                        "mastered_domains"
                    ],
                }),
            );
        }
        Ok(status)
    }

    fn symbolic_dominance_score(
        &self,
        db: &Db,
        replay: &RepeatedExpressionLeakReport,
    ) -> Result<SymbolicDominanceReport> {
        let episodes = recent_episode_window(db, 120)?;
        let recent_symbolic_events = episodes
            .iter()
            .filter(|episode| {
                symbolic_bias_domain(&episode.domain) || is_formulaic_expression(&episode.problem)
            })
            .count();
        let recent_symbolic_episode_share =
            ratio(recent_symbolic_events as f64, episodes.len() as f64);
        let repeated_symbolic_hotspots = replay
            .top_hotspots
            .iter()
            .filter(|row| row.formulaic || row.symbolic_domain)
            .count();
        let formulaic_hotspot_share = ratio(
            replay.formulaic_hotspots as f64,
            replay.hotspot_count.max(1) as f64,
        );
        let score = (recent_symbolic_episode_share * 0.7) + (formulaic_hotspot_share * 0.3);

        Ok(SymbolicDominanceReport {
            recent_symbolic_episode_share: round3(recent_symbolic_episode_share),
            formulaic_hotspot_share: round3(formulaic_hotspot_share),
            repeated_symbolic_hotspots,
            score: round3(score.clamp(0.0, 1.0)),
        })
    }

    pub fn dashboard_payload(&self, db: &Db) -> Result<Value> {
        let status = self.status(db)?;
        let live = self.learning_live(db)?;
        let audit = self.learning_audit(db)?;
        let repo = LearningRepo::new(db);
        let concept_repo = ConceptFormationRepo::new(db);
        let world_repo = WorldModelRepo::new(db);
        let latest_snapshot = repo.latest_snapshot("runtime")?;
        let latest_sleep_snapshot = repo.latest_snapshot("sleep_cycle")?;
        let latest_wiki_snapshot = repo.latest_snapshot("wiki_consolidation")?;
        let recent_runtime_snapshots = repo.recent_snapshots("runtime", 12)?;
        let recent_sleep_snapshots = repo.recent_snapshots("sleep_cycle", 12)?;
        let overnight_delta = latest_snapshot
            .as_ref()
            .map(|snap| {
                snap.payload
                    .get("overnight_delta")
                    .cloned()
                    .unwrap_or(Value::Null)
            })
            .unwrap_or(Value::Null);
        let self_model = self.cached_self_model.as_ref().cloned().unwrap_or_default();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            db,
            &self_model,
            &self.last_wm_delta,
        )?;
        let curriculum = self.curriculum_broker.plan_cycle(
            db,
            &self.acquisition_planner,
            &self.meta_engine,
            &self_model,
            &policy,
            &self.last_wm_delta,
            &self.config.autonomy,
            8,
        )?;
        let intelligence = self.runtime_intelligence(db, &curriculum)?;
        let brain = latest_snapshot
            .as_ref()
            .map(|snapshot| snapshot.payload.clone())
            .unwrap_or(serde_json::to_value(self.brain_snapshot(db, None)?)?);
        let world_report = world_repo.report()?;
        let concept_counts_by_domain = concept_repo.concept_counts_by_domain(8)?;
        let top_concepts = concept_repo.top_concepts(12)?;
        let concept_scores = concept_repo.concept_scores(24)?;
        let concept_lifecycle = concept_repo.lifecycle_summary()?;
        let merge_suggestions = concept_repo.merge_suggestions(48)?;
        let split_suggestions = concept_repo.split_suggestions(48)?;
        let encyclopedia_fact_count = world_repo.fact_count_by_domain("encyclopedia")?;
        let source_task_counts = repo.source_task_counts(16)?;
        let latest_revision_snapshot = repo.latest_snapshot("world_model_revision")?;
        let recent_revision_snapshots = repo.recent_snapshots("world_model_revision", 12)?;
        let latest_hypothesis_snapshot = repo.latest_snapshot("hypothesis_generation")?;
        let latest_hypothesis_feedback = repo.latest_snapshot("hypothesis_feedback")?;
        Ok(json!({
            "runtime": status,
            "brain": brain,
            "learning_live": live,
            "learning_audit": audit,
            "source_reuse": audit.get("source_reuse").cloned().unwrap_or(Value::Array(vec![])),
            "transfer_suites": audit.get("transfer_suites").cloned().unwrap_or(Value::Array(vec![])),
            "transform_rescue": audit.get("transform_rescue").cloned().unwrap_or(Value::Array(vec![])),
            "acquisition_plan": audit.get("acquisition_plan").cloned().unwrap_or(Value::Array(vec![])),
            "curriculum": curriculum,
            "intelligence": intelligence,
            "task_queue": audit.get("task_queue").cloned().unwrap_or(Value::Null),
            "overnight_delta": overnight_delta,
            "concepts": {
                "total_count": concept_repo.concept_count()?,
                "by_domain": concept_counts_by_domain,
                "top_concepts": top_concepts,
                "scores": concept_scores,
                "lifecycle": concept_lifecycle,
                "merge_suggestions": merge_suggestions,
                "split_suggestions": split_suggestions,
            },
            "world": {
                "report": world_report,
                "encyclopedia_fact_count": encyclopedia_fact_count,
                "latest_wiki_consolidation": latest_wiki_snapshot,
                "latest_revision": latest_revision_snapshot,
                "recent_revisions": recent_revision_snapshots,
                "latest_hypotheses": latest_hypothesis_snapshot,
                "latest_hypothesis_feedback": latest_hypothesis_feedback,
            },
            "consolidation": {
                "latest_sleep_cycle": latest_sleep_snapshot,
                "latest_wiki_cycle": latest_wiki_snapshot,
            },
            "history": {
                "runtime_snapshots": recent_runtime_snapshots,
                "sleep_cycles": recent_sleep_snapshots,
            },
            "queues": {
                "by_source": source_task_counts,
            },
        }))
    }

    pub fn learn_cycle(&mut self, db: &Db, items: &[SolveItem]) -> Result<LearnCycleReport> {
        self.run_learn_cycle(db, items)
    }

    pub fn truth_gate(&self, db: &Db) -> Result<RuntimeTruthSnapshot> {
        let repo = LearningRepo::new(db);
        let transfer = repo.transfer_stats()?;
        let grounded = repo.latest_grounded_summary()?;
        let retention = repo.latest_retention_summary()?;
        let task_queue = repo.task_queue_summary()?;
        let source_reuse = repo.source_reuse_rows()?;
        let rescue = repo.rescue_rows()?;
        let transfer_suites = repo.transfer_suite_rows()?;
        let live_domain_rates = repo
            .live_domain_rates(32)?
            .into_iter()
            .map(|row| (row.domain, row.solve_rate))
            .collect::<HashMap<_, _>>();
        let acquisition_plan = self.acquisition_plan_rows(db)?;
        let developmental = self.developmental_status(db)?;
        let self_model = self.cached_self_model.as_ref().cloned().unwrap_or_default();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            db,
            &self_model,
            &self.last_wm_delta,
        )?;
        let curriculum = self.curriculum_broker.plan_cycle(
            db,
            &self.acquisition_planner,
            &self.meta_engine,
            &self_model,
            &policy,
            &self.last_wm_delta,
            &self.config.autonomy,
            8,
        )?;
        let latest_snapshot = repo.latest_snapshot("runtime")?;
        let grounded_failure_breakdown = self.latest_grounded_failure_breakdown(db)?;
        let status = self.status(db)?;
        let truth_gate_report = self.learning_truth_gate(db)?;
        let truth_gate_passed = truth_gate_report.passed;
        Ok(RuntimeTruthSnapshot {
            generated_at: Utc::now(),
            status,
            transfer,
            grounded,
            retention,
            task_queue,
            source_reuse,
            rescue,
            transfer_suites,
            acquisition_plan,
            curriculum,
            developmental,
            live_domain_rates,
            latest_snapshot,
            grounded_failure_breakdown,
            truth_gate_report,
            truth_gate_passed,
        })
    }

    pub fn brain_snapshot(
        &self,
        db: &Db,
        last_cycle: Option<LearnCycleReport>,
    ) -> Result<BrainSnapshot> {
        let truth = self.truth_gate(db)?;
        let memory_systems = self.memory_systems_snapshot(db)?;
        let overnight_delta = json!({
            "transfer_delta": truth.transfer.runtime_transfer_successes,
            "rescue_delta": truth.rescue.iter().map(|row| row.rescues).sum::<i64>(),
            "reuse_delta": truth.source_reuse.iter().map(|row| row.reused_in_solving).sum::<i64>(),
        });
        Ok(BrainSnapshot {
            generated_at: Utc::now(),
            runtime: truth.status.clone(),
            truth,
            memory_systems,
            homeostasis: self.homeostasis.to_state(),
            dopamine: self.dopamine.to_state(),
            predictive: self.predictive_snapshot(),
            overnight_delta,
            last_cycle,
        })
    }

    fn refresh_self_model_cache(&mut self, db: &Db, now: chrono::DateTime<Utc>) -> Result<()> {
        let mut meta_planner = crate::meta::MetaPlanner::new();
        meta_planner.load_from_db(db)?;
        let new_snapshot = SelfModelEngine::build_snapshot(db, &meta_planner)?;
        SelfModelEngine::save(db, &new_snapshot)?;
        self.cached_self_model = Some(new_snapshot);
        self.last_self_model_at = Some(now);
        Ok(())
    }

    pub fn sleep_cycle(&mut self, db: &Db) -> Result<()> {
        let consolidation = Consolidator.run(db)?;
        let mut semantic_index = EmbeddingsIndex::load(db)?;
        let semantic_docs = semantic_index.rebuild_from_memory(db, 5_000)?;
        semantic_index.save(db)?;
        let latent_memory = LatentMemory::rebuild_from_memory(db, 512)?;
        LearningRepo::new(db)
            .save_snapshot("latent_memory", &serde_json::to_value(&latent_memory)?)?;
        self.homeostasis.on_sleep_cycle();
        self.homeostasis.persist(db)?;
        self.dopamine.persist(db)?;
        LearningRepo::new(db).save_snapshot(
            "sleep_cycle",
            &json!({
                "consolidation": consolidation,
                "semantic_memory": {
                    "rebuilt_docs": semantic_docs,
                    "stats": semantic_index.stats(),
                },
                "latent_memory": {
                    "prototype_count": latent_memory.prototypes.len(),
                    "domain_count": latent_memory.domain_count(),
                }
            }),
        )?;
        Ok(())
    }

    pub fn run_cycle(&mut self, db: &Db, batch_size: usize) -> Result<BrainSnapshot> {
        let now = Utc::now();
        self.last_wm_delta = sare_ingest::WorldModelDelta::default();
        let elapsed_secs = self
            .last_cycle_at
            .map(|ts| (now - ts).num_milliseconds() as f64 / 1000.0)
            .unwrap_or(1.0)
            .max(1.0);
        self.last_cycle_at = Some(now);

        // Phase 1: Refresh self-model cache from DB if interval elapsed OR not yet loaded.
        let self_model_stale = self
            .last_self_model_at
            .map(|ts| {
                (now - ts).num_seconds()
                    > self.config.autonomy.self_model_update_interval_secs as i64
            })
            .unwrap_or(true);
        if self_model_stale || self.cached_self_model.is_none() {
            self.cached_self_model = SelfModelEngine::load_latest(db)?;
        }

        if let Ok(rates) = LearningRepo::new(db).live_domain_rates(64) {
            let rate_map: HashMap<String, f64> = rates
                .iter()
                .map(|row| (row.domain.clone(), row.solve_rate))
                .collect();
            self.goal_setter.generate_from_domain_rates(&rate_map);
            self.goal_setter.update_progress(&rate_map);
            let _ = self.goal_setter.save(db);
        }

        self.homeostasis.tick(elapsed_secs);
        self.dopamine.tick();
        let modulation = self.homeostasis.search_modulation();
        let dopamine_delta = self.dopamine.modulate_beam_width(1);
        let effective_batch =
            (batch_size as i32 + modulation.beam_delta + dopamine_delta).max(1) as usize;

        // Phase 2: Autonomous Ingestion BEFORE execution to inform curriculum.
        let corpus_results = self.corpus_manager.tick_background(db)?;
        if !corpus_results.is_empty() {
            self.corpus_manager.persist_progress(db, &corpus_results)?;
            // Aggregate deltas for the broker
            for res in &corpus_results {
                self.last_wm_delta.facts_added += res.world_model_delta as usize;
                // In Phase 2, we should ideally merge full WorldModelDelta structs.
                self.last_wm_delta.surprise_score =
                    self.last_wm_delta.surprise_score.max(res.surprise_score);
            }
        }

        // Phase 2: Autonomous Task Generation based on latest delta + self-model.
        let default_sm = SelfModelSnapshot::default();
        let self_model = self.cached_self_model.as_ref().unwrap_or(&default_sm);
        let promoted_keys = self.reflection_engine.promoted_transform_order(db);
        if let Err(err) = self.task_generator.tick_generation(
            db,
            self_model,
            &self.last_wm_delta,
            &promoted_keys,
            self.config.autonomy.generalization_spawn_per_promotion,
            self.config.autonomy.uncertainty_spawn_per_surprise,
        ) {
            tracing::warn!(error = %err, "autonomous task generation failed");
        }

        let report = self.run_task_queue_cycle_internal(db, effective_batch, true, true)?;
        let grounded_failure_breakdown = grounded_failure_breakdown(&report);
        let solve_rate = report.stats.solved as f64 / report.stats.attempted.max(1) as f64;
        let synthesis_sources = bounded_synthesis_sources(db, &report).unwrap_or_default();
        if !synthesis_sources.is_empty() {
            if let Ok(llm) = crate::llm_bridge::LlmClient::from_config_file() {
                let _ = TransformSynthesizer.run_synthesis_cycle(db, &llm, &synthesis_sources);
            }
        }
        let _ = TransformSynthesizer.evaluate_pending_specs(db);
        let _ = TransformSynthesizer.promote_validated_specs(db);
        for item in &report.per_item {
            let prediction_error = if item.solved { 0.0 } else { 1.0 };
            let _ = self
                .affective
                .compute(&item.expression, &item.domain, prediction_error);
            self.affective
                .register_solve(&item.expression, prediction_error);
        }
        let _ = self.affective.save(db);
        let rpe = (solve_rate - 0.5) * 2.0;
        self.dopamine.phasic_signal(rpe);
        self.homeostasis
            .on_batch_completed(report.stats.solved, report.stats.attempted);
        if report.stats.rescue_successes > 0 {
            self.homeostasis.on_rule_discovered();
        }
        if solve_rate > 0.8 {
            self.homeostasis.on_domain_mastered();
        }

        // Phase 1: Rebuild and persist durable self-model if interval elapsed.
        let force_self_model_refresh = grounded_failure_breakdown.should_refresh_self_model()
            || last_wm_delta_has_structural_revision(&self.last_wm_delta);
        if self_model_stale || force_self_model_refresh {
            if let Err(err) = self.refresh_self_model_cache(db, now) {
                tracing::warn!(error = %err, "failed to refresh self-model snapshot");
            }
        }

        let mut domain_counts = HashMap::<String, usize>::new();
        for item in &report.per_item {
            *domain_counts.entry(item.domain.clone()).or_default() += 1;
        }
        let top_domain = domain_counts
            .into_iter()
            .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            .map(|(domain, _)| domain);
        if let Some(domain) = top_domain.as_deref() {
            let avg_surprise = self.solve_loop.predictive_engine.get_avg_surprise(domain);
            self.maybe_bootstrap_sparse_beliefs(db, domain, avg_surprise)?;
            if let Ok(delta) = sare_ingest::revision_from_surprise(
                db,
                domain,
                avg_surprise,
                self.config.autonomy.surprise_threshold,
            ) {
                let revision_delta = delta.clone();
                merge_world_model_delta(&mut self.last_wm_delta, delta);
                LearningRepo::new(db).save_snapshot(
                    "world_model_revision",
                    &json!({
                        "domain": domain,
                        "surprise_score": avg_surprise,
                        "delta": revision_delta,
                        "revision_summary": {
                            "beliefs_strengthened": revision_delta.beliefs_strengthened.len(),
                            "beliefs_weakened": revision_delta.beliefs_weakened.len(),
                            "contradictions_found": revision_delta.contradictions_found.len(),
                            "new_causal_links": revision_delta.new_causal_links.len(),
                            "facts_added": revision_delta.facts_added,
                            "domains_affected": revision_delta.domains_affected,
                        },
                    }),
                )?;
            }
            if avg_surprise > 2.0 {
                self.homeostasis.on_surprise_high(avg_surprise);
                // Fire world-hypothesis LLM call if surprise is high and cooldown ok.
                if let Ok(llm) = crate::llm_bridge::LlmClient::from_config_file() {
                    let _ = self.world_simulator.hypothesis_if_surprised(
                        db,
                        &llm,
                        domain,
                        avg_surprise,
                    );
                }
            }
        }

        // Promote transforms from verified episodes after each cycle.
        let _ = self.reflection_engine.extract_and_promote(db);

        self.sleep_cycle(db)?;
        self.maybe_write_snapshot(db, Some(&report))?;
        let truth_gate = self.learning_truth_gate(db)?;
        self.upsert_status(
            db,
            "running",
            true,
            json!({
                "phase": "idle",
                "cycle_batch_size": effective_batch,
                "solve_rate": solve_rate,
                "dopamine_rpe": rpe,
                "corpus_slices": corpus_results.len(),
                "truth_gate_passed": truth_gate.passed,
                "truth_gate_score": truth_gate.score,
                "truth_gate_status": truth_gate.status,
                "grounded_failure_breakdown": grounded_failure_breakdown,
            }),
        )?;
        self.brain_snapshot(db, Some(report))
    }

    pub fn run_daemon_cycle(
        &mut self,
        db: &Db,
        batch_size: usize,
        cycle_index: u64,
    ) -> Result<DaemonCycleSummary> {
        self.upsert_status(db, "running", true, json!({"phase": "daemon_queue"}))?;
        let now = Utc::now();
        let elapsed_secs = self
            .last_cycle_at
            .map(|ts| (now - ts).num_milliseconds().max(0) as f64 / 1_000.0)
            .unwrap_or(1.0);
        self.last_cycle_at = Some(now);
        let self_model_stale = self
            .last_self_model_at
            .map(|ts| {
                (now - ts).num_seconds()
                    > self.config.autonomy.self_model_update_interval_secs as i64
            })
            .unwrap_or(true);
        if self_model_stale || self.cached_self_model.is_none() {
            self.cached_self_model = SelfModelEngine::load_latest(db)?;
        }

        self.homeostasis.tick(elapsed_secs);
        self.dopamine.tick();
        let modulation = self.homeostasis.search_modulation();
        let dopamine_delta = self.dopamine.modulate_beam_width(1);
        let effective_batch =
            (batch_size as i32 + modulation.beam_delta + dopamine_delta).max(1) as usize;

        let mut corpus_slices = 0usize;
        if cycle_index % 3 == 0 {
            let corpus_results = self.corpus_manager.tick_background(db)?;
            corpus_slices = corpus_results.len();
            if !corpus_results.is_empty() {
                self.corpus_manager.persist_progress(db, &corpus_results)?;
                for res in &corpus_results {
                    self.last_wm_delta.facts_added += res.world_model_delta as usize;
                    self.last_wm_delta.surprise_score =
                        self.last_wm_delta.surprise_score.max(res.surprise_score);
                }
            }
        }

        if cycle_index % 2 == 0 {
            let default_sm = SelfModelSnapshot::default();
            let self_model = self.cached_self_model.as_ref().unwrap_or(&default_sm);
            let promoted_keys = self.reflection_engine.promoted_transform_order(db);
            if let Err(err) = self.task_generator.tick_generation(
                db,
                self_model,
                &self.last_wm_delta,
                &promoted_keys,
                self.config.autonomy.generalization_spawn_per_promotion,
                self.config.autonomy.uncertainty_spawn_per_surprise,
            ) {
                tracing::warn!(error = %err, "autonomous task generation failed");
            }
        }

        let report =
            self.run_task_queue_cycle_internal(db, effective_batch, false, cycle_index % 3 == 0)?;
        let grounded_failure_breakdown = grounded_failure_breakdown(&report);
        let solve_rate = report.stats.solved as f64 / report.stats.attempted.max(1) as f64;
        let rpe = (solve_rate - 0.5) * 2.0;
        self.dopamine.phasic_signal(rpe);
        self.homeostasis
            .on_batch_completed(report.stats.solved, report.stats.attempted);
        if report.stats.rescue_successes > 0 {
            self.homeostasis.on_rule_discovered();
        }
        if solve_rate > 0.8 {
            self.homeostasis.on_domain_mastered();
        }

        let force_self_model_refresh = grounded_failure_breakdown.should_refresh_self_model()
            || last_wm_delta_has_structural_revision(&self.last_wm_delta);
        if (self_model_stale && cycle_index % 6 == 0) || force_self_model_refresh {
            if let Err(err) = self.refresh_self_model_cache(db, now) {
                tracing::warn!(error = %err, "failed to refresh self-model snapshot");
            }
        }

        if cycle_index % 4 == 0 {
            let mut domain_counts = HashMap::<String, usize>::new();
            for item in &report.per_item {
                *domain_counts.entry(item.domain.clone()).or_default() += 1;
            }
            if let Some((domain, _)) = domain_counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)))
            {
                let avg_surprise = self.solve_loop.predictive_engine.get_avg_surprise(&domain);
                self.maybe_bootstrap_sparse_beliefs(db, &domain, avg_surprise)?;
                if let Ok(delta) = sare_ingest::revision_from_surprise(
                    db,
                    &domain,
                    avg_surprise,
                    self.config.autonomy.surprise_threshold,
                ) {
                    let revision_delta = delta.clone();
                    merge_world_model_delta(&mut self.last_wm_delta, delta);
                    LearningRepo::new(db).save_snapshot(
                        "world_model_revision",
                        &json!({
                            "domain": domain,
                            "surprise_score": avg_surprise,
                            "delta": revision_delta,
                            "revision_summary": {
                                "beliefs_strengthened": revision_delta.beliefs_strengthened.len(),
                                "beliefs_weakened": revision_delta.beliefs_weakened.len(),
                                "contradictions_found": revision_delta.contradictions_found.len(),
                                "new_causal_links": revision_delta.new_causal_links.len(),
                                "facts_added": revision_delta.facts_added,
                                "domains_affected": revision_delta.domains_affected,
                            },
                        }),
                    )?;
                }
            }
        }

        if cycle_index % 12 == 0 {
            let _ = self.reflection_engine.extract_and_promote(db);
            self.sleep_cycle(db)?;
        }

        self.maybe_write_snapshot(db, Some(&report))?;
        let truth_gate = self.learning_truth_gate(db)?;
        let truth_gate_passed = truth_gate.passed;
        self.upsert_status(
            db,
            "running",
            true,
            json!({
                "phase": "idle",
                "cycle_batch_size": effective_batch,
                "solve_rate": solve_rate,
                "dopamine_rpe": rpe,
                "corpus_slices": corpus_slices,
                "fast_path": true,
                "truth_gate_passed": truth_gate_passed,
                "truth_gate_score": truth_gate.score,
                "truth_gate_status": truth_gate.status,
                "grounded_failure_breakdown": grounded_failure_breakdown,
            }),
        )?;
        Ok(DaemonCycleSummary {
            report,
            cycle_batch_size: effective_batch,
            corpus_slices,
            solve_rate,
            truth_gate_passed,
        })
    }

    fn persist_learning_state(&mut self, db: &Db, report: &LearnCycleReport) -> Result<()> {
        let repo = LearningRepo::new(db);
        let concept_repo = ConceptFormationRepo::new(db);
        let weak_domains = [
            "mathematics",
            "physics",
            "chemistry",
            "technology",
            "word_problems",
        ];
        let mut runtime_transfer_attempts = 0i64;
        let mut runtime_transfer_successes = 0i64;
        let mut verified_transfer_runs = 0i64;
        let mut verified_transfer_successes = 0i64;
        for item in &report.per_item {
            if item.solved {
                if let Some(artifact_key) = &item.artifact_key {
                    repo.record_artifact_reuse(
                        artifact_key,
                        true,
                        if item.heldout { 1 } else { 0 },
                        if item.heldout { 1 } else { 0 },
                        item.initial_energy
                            .zip(item.final_energy)
                            .map(|(a, b)| (a - b).max(0.0))
                            .unwrap_or(0.0),
                    )?;
                }
            }
            if let Some(source) = &item.rescue_source {
                repo.record_rescue(&item.domain, source, item.solved)?;
            } else if weak_domains.contains(&item.domain.as_str()) && !item.solved {
                repo.record_rescue(&item.domain, "no_rescue", false)?;
            }
            if let Some((concept_domain, concept_name, cross_context)) = concept_key_from_item(item)
            {
                concept_repo.record_generalization_outcome(
                    &concept_domain,
                    &concept_name,
                    item.solved,
                    cross_context,
                )?;
            }
            let effective_transfer = item
                .transfer_outcome
                .clone()
                .or_else(|| synthetic_transfer_outcome(item));
            if let Some(outcome) = &effective_transfer {
                let verified = item.heldout && item.solved;
                runtime_transfer_attempts += 1;
                if item.solved {
                    runtime_transfer_successes += 1;
                }
                if item.heldout {
                    verified_transfer_runs += 1;
                    if item.solved {
                        verified_transfer_successes += 1;
                    }
                }
                repo.upsert_transfer_event(&TransferEvent {
                    source_domain: outcome
                        .get("source_domain")
                        .and_then(Value::as_str)
                        .unwrap_or("general")
                        .to_string(),
                    target_domain: outcome
                        .get("target_domain")
                        .and_then(Value::as_str)
                        .unwrap_or("general")
                        .to_string(),
                    source_role: self.config.role.as_str().to_string(),
                    proposed_transform: outcome
                        .get("proposed_transform")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    status: if verified {
                        "verified".to_string()
                    } else {
                        outcome
                            .get("status")
                            .and_then(Value::as_str)
                            .unwrap_or("linked")
                            .to_string()
                    },
                    verified,
                    evaluation_type: if item.heldout {
                        "heldout".to_string()
                    } else {
                        outcome
                            .get("evaluation_type")
                            .and_then(Value::as_str)
                            .unwrap_or("runtime")
                            .to_string()
                    },
                    heldout_target_wins: if verified { 1 } else { 0 },
                    heldout_target_tests: if item.heldout { 1 } else { 0 },
                    delta: item
                        .initial_energy
                        .zip(item.final_energy)
                        .map(|(a, b)| a - b),
                    verified_at: if verified { Some(Utc::now()) } else { None },
                    solve_uuid: item.episode_uuid.clone(),
                    metadata: json!({
                        "algorithm_used": item.algorithm_used,
                        "suite_name": item.suite_name,
                        "source_kind": item.source_kind,
                        "solved": item.solved,
                        "heldout": item.heldout,
                    }),
                })?;
            }
        }

        repo.set_transfer_stats(&TransferStats {
            runtime_transfer_attempts,
            runtime_transfer_successes,
            verified_transfer_runs,
            verified_transfer_successes,
            heldout_target_wins: verified_transfer_successes,
            heldout_target_tests: verified_transfer_runs,
        })?;

        let grounded_summary = repo
            .grounded_learning_summary()?
            .unwrap_or(GroundedSummary {
                tasks: report.stats.attempted as i64,
                successes: report.stats.solved as i64,
                success_rate: if report.stats.attempted > 0 {
                    report.stats.solved as f64 / report.stats.attempted as f64
                } else {
                    0.0
                },
                payload: json!({"source": "solve_loop"}),
            });
        repo.save_grounded_summary(&grounded_summary)?;
        let retention_summary = repo
            .retention_review_summary()?
            .unwrap_or(RetentionSummary {
                due_items: report.stats.attempted as i64,
                retained_items: report.stats.solved as i64,
                retention_rate: if report.stats.attempted > 0 {
                    report.stats.solved as f64 / report.stats.attempted as f64
                } else {
                    0.0
                },
                payload: json!({"source": "solve_loop"}),
            });
        repo.save_retention_summary(&retention_summary)?;
        Ok(())
    }

    fn plan_weak_domain_artifacts(&self, db: &Db, items: &[SolveItem]) -> Result<()> {
        let repo = LearningRepo::new(db);
        let mut weak_domains: Vec<String> = items
            .iter()
            .filter_map(|item| item.domain.clone())
            .filter(|d| {
                matches!(
                    d.as_str(),
                    "mathematics" | "physics" | "chemistry" | "technology" | "word_problems"
                )
            })
            .collect();
        if weak_domains.is_empty() {
            weak_domains = self
                .acquisition_planner
                .weak_domain_defaults()
                .into_iter()
                .map(|row| row.domain)
                .collect();
            weak_domains.sort();
            weak_domains.dedup();
        }
        for suggestion in self
            .acquisition_planner
            .suggestions_for_domains(weak_domains.iter().map(String::as_str))
        {
            let pending_in_domain = repo.pending_tasks_by_domain(&suggestion.domain, 48)?.len();
            let same_source_pending = repo
                .pending_tasks_by_source(&suggestion.source_kind, 96)?
                .into_iter()
                .filter(|task| task.domain == suggestion.domain)
                .count();
            if pending_in_domain >= 18 || same_source_pending >= 8 {
                continue;
            }
            repo.upsert_artifact(&self.acquisition_planner.as_artifact(&suggestion))?;
            for task in self
                .acquisition_planner
                .heldout_tasks_for_suggestion_with_repo(&repo, &suggestion)?
            {
                repo.upsert_learning_task(&task)?;
            }
        }
        if repo.pending_tasks_by_source("transfer_suite", 24)?.len() < 6 {
            for task in self.acquisition_planner.transfer_suite_tasks() {
                repo.upsert_learning_task(&task)?;
            }
        }
        Ok(())
    }

    fn acquisition_plan_rows(&self, db: &Db) -> Result<Vec<AcquisitionSuggestion>> {
        let repo = LearningRepo::new(db);
        let reuse_rows = repo.source_reuse_rows()?;
        let mut source_reuse = std::collections::HashMap::new();
        for row in reuse_rows {
            source_reuse.insert(
                row.source_kind,
                (
                    row.artifacts,
                    row.reused_in_solving,
                    row.heldout_target_wins,
                    row.heldout_target_tests,
                ),
            );
        }
        let mut planned: Vec<AcquisitionSuggestion> = self
            .acquisition_planner
            .weak_domain_defaults()
            .into_iter()
            .map(|mut row| {
                let verified_in_domain = repo
                    .verified_artifacts_for_domain(&row.domain)
                    .map(|items| {
                        items
                            .iter()
                            .filter(|item| item.source_kind == row.source_kind)
                            .count() as i64
                    })
                    .unwrap_or(0);
                let (artifacts, reused, wins, tests) = source_reuse
                    .get(&row.source_kind)
                    .copied()
                    .unwrap_or((0, 0, 0, 0));
                let zero_reuse_penalty = if artifacts >= 2 && reused == 0 {
                    0.5
                } else {
                    0.0
                };
                let verification_penalty = if verified_in_domain > 0 { 0.35 } else { 0.0 };
                let verified_gain = if tests > 0 {
                    wins as f64 / tests as f64
                } else {
                    0.0
                };
                row.priority_boost = (row.priority_boost + verified_gain + reused as f64 * 0.05)
                    - zero_reuse_penalty
                    - verification_penalty;
                row
            })
            .collect();
        planned.sort_by(|a, b| {
            b.priority_boost
                .partial_cmp(&a.priority_boost)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.domain.cmp(&b.domain))
                .then_with(|| a.source_kind.cmp(&b.source_kind))
        });
        Ok(planned)
    }

    fn recommended_acquisition(&self, db: &Db) -> Result<Value> {
        Ok(serde_json::to_value(self.acquisition_plan_rows(db)?)?)
    }

    fn maybe_seed_maintenance_tasks(
        &self,
        db: &Db,
        breakdown: Option<&GroundedFailureBreakdown>,
    ) -> Result<()> {
        let repo = LearningRepo::new(db);
        let source_counts = repo.source_task_counts(32)?;
        let retention_pending = pending_count(&source_counts, "retention_review");
        let grounded_pending = pending_count(&source_counts, "grounded_review");
        let uncertainty_pending = pending_count(&source_counts, "uncertainty_reduction")
            + pending_count(&source_counts, "contradiction_probe");
        let exploratory_pending: i64 = source_counts
            .iter()
            .filter(|row| {
                matches!(
                    row.source_kind.as_str(),
                    "concept_generalization"
                        | "uncertainty_reduction"
                        | "contradiction_probe"
                        | "transfer_probe"
                )
            })
            .map(|row| row.pending)
            .sum();
        let breakdown = breakdown
            .cloned()
            .or_else(|| self.latest_grounded_failure_breakdown(db).ok().flatten())
            .unwrap_or_default();

        let retention_cap = 96i64.max(exploratory_pending / 2);
        if retention_pending < retention_cap {
            self.seed_retention_tasks(db, (retention_cap - retention_pending).min(12))?;
        }

        let grounded_cap =
            (72i64.max(exploratory_pending / 3) + breakdown.grounded_pressure_bonus()).min(168);
        if grounded_pending < grounded_cap {
            self.seed_grounded_tasks(db, (grounded_cap - grounded_pending).min(12))?;
        }

        let uncertainty_cap =
            (48i64.max(exploratory_pending / 4) + breakdown.uncertainty_pressure_bonus()).min(120);
        if uncertainty_pending < uncertainty_cap {
            self.seed_uncertainty_tasks(db, (uncertainty_cap - uncertainty_pending).min(12))?;
        }

        Ok(())
    }

    fn seed_retention_tasks(&self, db: &Db, limit: i64) -> Result<()> {
        if limit <= 0 {
            return Ok(());
        }
        let episodes = EpisodesRepo::new(db).recent_successes(limit)?;
        let repo = LearningRepo::new(db);
        for episode in episodes.into_iter().filter(|ep| {
            matches!(
                ep.domain.as_str(),
                "mathematics" | "physics" | "chemistry" | "technology" | "word_problems"
            ) && !skip_thin_symbolic_seed(&ep.domain, &ep.problem)
        }) {
            let task = self
                .acquisition_planner
                .retention_task_for_episode(&episode);
            repo.upsert_learning_task(&task)?;
        }
        Ok(())
    }

    fn seed_grounded_tasks(&self, db: &Db, per_domain_limit: i64) -> Result<()> {
        if per_domain_limit <= 0 {
            return Ok(());
        }
        let repo = LearningRepo::new(db);
        let episodes_repo = EpisodesRepo::new(db);
        for domain in [
            "mathematics",
            "physics",
            "chemistry",
            "technology",
            "word_problems",
        ] {
            for episode in episodes_repo
                .recent_failures(domain, per_domain_limit)?
                .into_iter()
                .filter(|ep| !skip_thin_symbolic_seed(&ep.domain, &ep.problem))
            {
                let task = self.acquisition_planner.grounded_task_for_episode(&episode);
                repo.upsert_learning_task(&task)?;
            }
        }
        Ok(())
    }

    fn seed_uncertainty_tasks(&self, db: &Db, per_domain_limit: i64) -> Result<()> {
        if per_domain_limit <= 0 {
            return Ok(());
        }
        let repo = LearningRepo::new(db);
        let episodes_repo = EpisodesRepo::new(db);
        for domain in [
            "mathematics",
            "physics",
            "chemistry",
            "technology",
            "word_problems",
        ] {
            for episode in episodes_repo
                .recent_failures(domain, per_domain_limit)?
                .into_iter()
                .filter(|ep| !skip_thin_symbolic_seed(&ep.domain, &ep.problem))
            {
                let grounded_task = self.acquisition_planner.grounded_task_for_episode(&episode);
                let expression_key = stable_learning_expression_key(
                    &grounded_task.domain,
                    &grounded_task.expression,
                );
                let task = sare_memory::LearningTask {
                    task_key: format!(
                        "uncertainty::{}::{:016x}",
                        grounded_task.domain, expression_key
                    ),
                    domain: grounded_task.domain.clone(),
                    expression: grounded_task.expression.clone(),
                    source_kind: "uncertainty_reduction".into(),
                    artifact_key: grounded_task.artifact_key.clone(),
                    suite_name: format!("uncertainty::{}", grounded_task.domain),
                    priority: grounded_task.priority + 0.15,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "origin": "grounded_failure_breakdown",
                        "episode_uuid": episode.uuid.to_string(),
                        "generator_kind": "grounded_failure_repair",
                    }),
                };
                repo.upsert_learning_task(&task)?;
            }
        }
        Ok(())
    }

    fn purge_stale_pending_tasks(&self, db: &Db) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let pending = repo.pending_learning_tasks(4096)?;
        let stale_keys: Vec<String> = pending
            .into_iter()
            .filter(|task| {
                stale_thin_symbolic_task(task)
                    || repo.pending_task_replay_cooldown_hit(task).unwrap_or(false)
            })
            .map(|task| task.task_key)
            .collect();
        if stale_keys.is_empty() {
            return Ok(0);
        }
        repo.mark_learning_tasks_obsolete(
            &stale_keys,
            &json!({
                "reason": "stale_or_recent_replay_cleanup",
                "source": "orchestrator",
            }),
        )?;
        Ok(stale_keys.len())
    }

    fn maybe_write_snapshot(
        &mut self,
        db: &Db,
        last_cycle: Option<&LearnCycleReport>,
    ) -> Result<()> {
        let now = Utc::now();
        let should_write = self
            .last_snapshot_at
            .map(|ts| now - ts >= Duration::seconds(self.config.snapshot_interval_seconds))
            .unwrap_or(true);
        if should_write {
            let payload = self.snapshot_payload(db, last_cycle)?;
            let repo = LearningRepo::new(db);
            repo.save_snapshot("runtime", &payload)?;

            let live = self.learning_live(db)?;
            repo.save_snapshot("learning_live", &live)?;

            let audit = self.learning_audit(db)?;
            repo.save_snapshot("learning_audit", &audit)?;
            if let Some(intelligence) = audit.get("intelligence") {
                repo.save_snapshot("runtime_intelligence", intelligence)?;
                if let Some(working_memory) = intelligence.get("working_memory") {
                    repo.save_snapshot("working_memory", working_memory)?;
                }
            }
            if let Ok((model, report)) = crate::working_attention::train_working_attention_model(
                db,
                &crate::working_attention::WorkingAttentionTrainerConfig::default(),
            ) {
                model.save(db)?;
                repo.save_snapshot("working_attention_training", &serde_json::to_value(report)?)?;
            }
            self.last_snapshot_at = Some(now);
        }
        Ok(())
    }

    fn snapshot_payload(&self, db: &Db, last_cycle: Option<&LearnCycleReport>) -> Result<Value> {
        let snapshot = self.brain_snapshot(db, last_cycle.cloned())?;
        Ok(serde_json::to_value(snapshot)?)
    }

    fn memory_systems_snapshot(&self, db: &Db) -> Result<Value> {
        let episodic = EpisodesRepo::new(db).count()?;
        let procedural = ConceptFormationRepo::new(db).concept_count()?;
        let world_repo = WorldModelRepo::new(db);
        let semantic = world_repo.fact_count_by_domain("encyclopedia")?
            + world_repo.fact_count_by_domain("knowledge")?;
        let working = LearningRepo::new(db).task_queue_summary()?.pending;
        let semantic_index = EmbeddingsIndex::load(db)?;
        Ok(json!({
            "episodic": episodic,
            "procedural": procedural,
            "semantic": semantic,
            "working": working,
            "semantic_index": semantic_index.stats(),
        }))
    }

    fn ensure_seed_learning_state(&self, db: &Db) -> Result<()> {
        let repo = LearningRepo::new(db);
        repo.set_transfer_stats(&repo.transfer_stats().unwrap_or_default())?;
        self.seed_hard_problems(db)?;
        Ok(())
    }

    /// Inject genuinely hard multi-step problems as learning tasks on boot.
    /// These are the equivalent of Python's `data/hard_problems.json`.
    fn seed_hard_problems(&self, db: &Db) -> Result<()> {
        let repo = LearningRepo::new(db);
        let queue_mix = repo.source_task_counts(32)?;
        let has_pending_hard_problems = queue_mix
            .iter()
            .find(|row| row.source_kind == "hard_problem")
            .map(|row| row.pending > 0)
            .unwrap_or(false);
        if has_pending_hard_problems {
            return Ok(());
        }
        let enough_non_symbolic_frontier = queue_mix
            .iter()
            .filter(|row| {
                !matches!(
                    row.source_kind.as_str(),
                    "retention_review" | "file_learning" | "hard_problem"
                )
            })
            .map(|row| row.pending)
            .sum::<i64>()
            >= 12;

        let hard_problems: &[(&str, &str)] = &[
            // Code / technology / grounded reasoning first.
            ("code", "rewrite a buggy helper so it preserves invariants after refactor"),
            ("technology", "cache miss then recompute then store result"),
            (
                "knowledge",
                "photosynthesis uses light energy to build sugars",
            ),
            (
                "word_problems",
                "A technician measures output over three equal time windows and must predict the fourth",
            ),
            // Physics — multi-factor
            ("physics", "predict how acceleration changes when force doubles and mass stays fixed"),
            ("physics", "explain why kinetic energy changes faster than velocity"),
            ("physics", "compare work done across different distances under the same force"),
            // Chemistry
            (
                "chemistry",
                "explain how pressure, volume, temperature, and moles constrain an ideal gas state",
            ),
            (
                "chemistry",
                "reason about when Gibbs free energy predicts a spontaneous reaction",
            ),
        ];
        for (domain, expr) in hard_problems {
            let task_key = format!("hard::{}::{}", domain, expr);
            let task = sare_memory::LearningTask {
                task_key: task_key.clone(),
                domain: domain.to_string(),
                expression: expr.to_string(),
                source_kind: "hard_problem".into(),
                artifact_key: format!("hard::{domain}"),
                suite_name: format!("hard_suite_{domain}"),
                priority: if enough_non_symbolic_frontier {
                    1.9
                } else {
                    1.7
                },
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: serde_json::json!({"source": "hard_problems"}),
            };
            // Insert only if not already present.
            let _ = repo.upsert_learning_task(&task);
        }
        Ok(())
    }

    fn maybe_bootstrap_sparse_beliefs(
        &self,
        db: &Db,
        domain: &str,
        avg_surprise: f64,
    ) -> Result<()> {
        if avg_surprise < self.config.autonomy.surprise_threshold * 0.5 {
            return Ok(());
        }
        let world_repo = WorldModelRepo::new(db);
        if world_repo.beliefs_by_domain(domain)?.len() >= 2 {
            return Ok(());
        }
        let seeded_from_facts = world_repo.seed_beliefs_from_facts(domain, 1)?;
        let seeded_from_causal = world_repo.seed_beliefs_from_causal_links(domain, 1)?;
        if seeded_from_facts > 0 || seeded_from_causal > 0 {
            LearningRepo::new(db).save_snapshot(
                "world_model_belief_seed",
                &json!({
                    "domain": domain,
                    "seeded_from_facts": seeded_from_facts,
                    "seeded_from_causal_links": seeded_from_causal,
                    "avg_surprise": avg_surprise,
                }),
            )?;
        }
        Ok(())
    }

    fn upsert_status(
        &self,
        db: &Db,
        status: &str,
        healthy: bool,
        payload: Value,
    ) -> Result<RuntimeStatus> {
        let repo = LearningRepo::new(db);
        let updated_at = Utc::now();
        let heartbeat = RuntimeHeartbeat {
            role: self.config.role.clone(),
            pid: self.config.pid,
            code_version: self.config.code_version.clone(),
            status: status.to_string(),
            healthy,
            updated_at,
            payload,
        };
        repo.upsert_heartbeat(&heartbeat)?;
        Ok(RuntimeStatus {
            role: heartbeat.role,
            healthy: heartbeat.healthy,
            updated_at: heartbeat.updated_at,
            pid: heartbeat.pid,
            code_version: heartbeat.code_version,
            status: heartbeat.status,
            payload: heartbeat.payload,
        })
    }

    fn runtime_intelligence(&self, db: &Db, curriculum: &CurriculumPlan) -> Result<Value> {
        let repo = LearningRepo::new(db);
        let focus_domain = curriculum
            .focus_domains
            .first()
            .cloned()
            .unwrap_or_else(|| "general".to_string());
        let focus_expression = curriculum.tasks.first().map(|t| t.task.expression.as_str());
        let cognition: CognitionContext =
            self.cognition_engine
                .build_context(db, &focus_domain, focus_expression)?;
        let working_memory =
            WorkingMemoryEngine.build_snapshot(db, &focus_domain, focus_expression, 12)?;
        let reflection = self.reflection_engine.macro_suggestions(db, 5)?;
        let weaknesses = self.meta_engine.weakness_report(db, 5)?;
        let proposals = self.agent_society.propose(&curriculum.focus_domains);
        let consensus: SocialConsensus = self.social_coordinator.consensus(&proposals);
        let latest_hypotheses = repo.latest_snapshot("hypothesis_generation")?;
        let latest_hypothesis_feedback = repo.latest_snapshot("hypothesis_feedback")?;
        let working_attention_model = repo.latest_snapshot("working_attention_model")?;
        let working_attention_training = repo.latest_snapshot("working_attention_training")?;
        let world = self.world_simulator.summary(
            &focus_domain,
            curriculum
                .tasks
                .first()
                .map(|t| t.task.expression.as_str())
                .unwrap_or("x + 0"),
        );
        Ok(json!({
            "cognition": cognition,
            "semantic_memory": {
                "matches": cognition.semantic_matches,
                "match_count": cognition.semantic_matches.len(),
                "cross_representation_match_count": cognition.semantic_cross_representation_matches,
                "stats": EmbeddingsIndex::load(db)
                    .map(|idx| idx.stats())
                    .unwrap_or_else(|_| json!({})),
            },
            "latent_memory": LearningRepo::new(db)
                .latest_snapshot("latent_memory")?
                .map(|snapshot| snapshot.payload)
                .unwrap_or_else(|| json!({})),
            "working_memory": working_memory,
            "working_attention_model": working_attention_model
                .map(|snapshot| snapshot.payload)
                .unwrap_or_else(|| json!({})),
            "working_attention_training": working_attention_training
                .map(|snapshot| snapshot.payload)
                .unwrap_or_else(|| json!({})),
            "reflection": reflection,
            "metacognition": weaknesses,
            "agents": proposals,
            "social": consensus,
            "world": world,
            "hypotheses": latest_hypotheses,
            "hypothesis_feedback": latest_hypothesis_feedback,
        }))
    }

    fn predictive_snapshot(&self) -> PredictiveSnapshot {
        let mut averages = HashMap::new();
        for (domain, surprises) in &self.solve_loop.predictive_engine.domain_surprise {
            if surprises.is_empty() {
                continue;
            }
            let sum: f64 = surprises.iter().sum();
            averages.insert(domain.clone(), sum / surprises.len() as f64);
        }
        let mut sorted: Vec<_> = averages
            .iter()
            .map(|(domain, avg)| (domain.clone(), *avg))
            .collect();
        sorted.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        let (top_domain, top_domain_surprise) = sorted
            .first()
            .cloned()
            .map(|(domain, avg)| (Some(domain), avg))
            .unwrap_or((None, 0.0));
        PredictiveSnapshot {
            total_predictions: self.solve_loop.predictive_engine.total_predictions,
            correct_predictions: self.solve_loop.predictive_engine.correct_predictions,
            average_surprise_by_domain: averages,
            top_domain,
            top_domain_surprise,
        }
    }
}

fn task_to_solve_item(task: sare_memory::LearningTask) -> SolveItem {
    let domain = task.domain.clone();
    let expression = normalize_task_expression(&domain, &task.expression);
    SolveItem::new(expression)
        .with_domain(task.domain)
        .with_source_kind(task.source_kind)
        .with_artifact_key(task.artifact_key)
        .heldout(task.heldout)
        .with_suite_name(task.suite_name)
        .with_task_context(task.last_result)
}

fn merge_task_result_metadata(existing: &Value, item: &crate::solver::LearnItemReport) -> Value {
    let mut merged = existing.as_object().cloned().unwrap_or_default();
    merged.insert("solved".into(), json!(item.solved));
    merged.insert("algorithm_used".into(), json!(item.algorithm_used));
    merged.insert("transfer_outcome".into(), json!(item.transfer_outcome));
    merged.insert("rescue_source".into(), json!(item.rescue_source));
    merged.insert("domain".into(), json!(item.domain));
    merged.insert("expression".into(), json!(item.expression));
    Value::Object(merged)
}

fn concept_key_from_item(item: &crate::solver::LearnItemReport) -> Option<(String, String, bool)> {
    let artifact_key = item.artifact_key.as_deref()?;
    if item.source_kind.as_deref() == Some("concept_generalization") {
        let parts: Vec<_> = artifact_key.split("::").collect();
        if parts.len() >= 3 && parts[0] == "promotion" {
            return Some((parts[1].to_string(), parts[2].to_string(), false));
        }
    }
    if item.source_kind.as_deref() == Some("transfer_probe") {
        let parts: Vec<_> = artifact_key.split("::").collect();
        if parts.len() >= 4 && parts[0] == "transfer" {
            return Some((parts[1].to_string(), parts[3].to_string(), true));
        }
    }
    None
}

fn synthetic_transfer_outcome(item: &crate::solver::LearnItemReport) -> Option<Value> {
    if item.source_kind.as_deref() != Some("transfer_probe") {
        return None;
    }
    let (source_domain, target_domain, proposed_transform) = parse_transfer_report_context(item)?;
    Some(json!({
        "source_domain": source_domain,
        "target_domain": target_domain,
        "status": "linked",
        "proposed_transform": proposed_transform,
        "verified": false,
        "evaluation_type": "heldout",
    }))
}

fn parse_transfer_report_context(
    item: &crate::solver::LearnItemReport,
) -> Option<(String, String, String)> {
    if let Some(artifact_key) = item.artifact_key.as_deref() {
        let parts: Vec<_> = artifact_key.split("::").collect();
        match parts.as_slice() {
            ["transfer", source_domain, target_domain, proposed_transform] => {
                return Some((
                    (*source_domain).to_string(),
                    (*target_domain).to_string(),
                    (*proposed_transform).to_string(),
                ));
            }
            ["cross_repr", source_domain, target_domain, proposed_transform] => {
                return Some((
                    (*source_domain).to_string(),
                    (*target_domain).to_string(),
                    (*proposed_transform).to_string(),
                ));
            }
            ["hypothesis_followup", source_domain, target_domain] => {
                return Some((
                    (*source_domain).to_string(),
                    (*target_domain).to_string(),
                    "hypothesis_followup".to_string(),
                ));
            }
            ["distribution_shift", source_domain, _] => {
                return Some((
                    (*source_domain).to_string(),
                    item.domain.clone(),
                    "semantic_grounding".to_string(),
                ));
            }
            _ => {}
        }
    }
    if let Some(suite_name) = item.suite_name.as_deref() {
        for prefix in [
            "semantic_transfer::",
            "semantic_memory_transfer::",
            "latent_memory_transfer::",
            "transfer::",
            "cross_repr::",
            "hypothesis_followup::",
        ] {
            if let Some(rest) = suite_name.strip_prefix(prefix) {
                if let Some((source_domain, target_domain)) = rest.split_once("->") {
                    return Some((
                        source_domain.to_string(),
                        target_domain.to_string(),
                        "semantic_grounding".to_string(),
                    ));
                }
            }
        }
        for prefix in ["distribution_shift::", "cross_representation_followup::"] {
            if let Some(source_domain) = suite_name.strip_prefix(prefix) {
                return Some((
                    source_domain.to_string(),
                    item.domain.clone(),
                    "semantic_grounding".to_string(),
                ));
            }
        }
    }
    None
}

fn apply_hypothesis_feedback(
    db: &Db,
    domain: &str,
    metadata: &Value,
    solved: bool,
) -> Result<Option<Value>> {
    let generator_kind = metadata.get("generator_kind").and_then(Value::as_str);
    if generator_kind != Some("hypothesis_probe") {
        return Ok(None);
    }

    let probe_kind = metadata
        .get("probe_kind")
        .and_then(Value::as_str)
        .unwrap_or("unknown");
    let focus_key = metadata
        .get("source_belief")
        .and_then(Value::as_str)
        .unwrap_or("");
    let counterpart = metadata
        .get("source_belief_right")
        .or_else(|| metadata.get("source_effect"))
        .and_then(Value::as_str);

    let event = match probe_kind {
        "belief_stress_test" if !focus_key.is_empty() => {
            let world_repo = sare_memory::WorldModelRepo::new(db);
            let update = if solved {
                sare_ingest::confirm_belief(db, domain, focus_key, 0.8)?
            } else {
                sare_ingest::contradict_belief(db, domain, focus_key, "hypothesis_probe")?
            };
            let merged = if solved {
                world_repo.merge_compatible_beliefs(domain)?
            } else {
                0
            };
            let split_marked = if !solved {
                world_repo.mark_belief_split_candidate(
                    domain,
                    focus_key,
                    "active_hypothesis_failure",
                )?
            } else {
                false
            };
            json!({
                "domain": domain,
                "probe_kind": probe_kind,
                "focus_key": focus_key,
                "solved": solved,
                "old_confidence": update.old_confidence,
                "new_confidence": update.new_confidence,
                "direction": format!("{:?}", update.direction),
                "belief_merges": merged,
                "split_candidate_marked": split_marked,
            })
        }
        "causal_mechanism_test" if !focus_key.is_empty() => {
            let effect = counterpart.unwrap_or("effect");
            let repo = sare_memory::WorldModelRepo::new(db);
            let rationale = metadata
                .get("rationale")
                .and_then(Value::as_str)
                .unwrap_or("");
            let explanation_backed =
                rationale.starts_with("retest blocked explanation") || effect.contains(' ');
            let existing = repo
                .causal_links_for_domain(domain)?
                .into_iter()
                .find(|link| link.cause == focus_key && link.effect == effect);
            let (old_confidence, evidence_count, mechanism) = existing
                .map(|link| (link.confidence, link.evidence_count, link.mechanism))
                .unwrap_or((
                    0.5,
                    0,
                    if explanation_backed {
                        "candidate_explanation".to_string()
                    } else {
                        "hypothesis_probe".to_string()
                    },
                ));
            let new_confidence = if solved {
                (old_confidence + 0.08).min(1.0)
            } else {
                (old_confidence - 0.08).max(0.0)
            };
            let updated_mechanism = if explanation_backed {
                if solved {
                    format!("verified_explanation::{effect}")
                } else {
                    format!("contradicted_explanation::{effect}")
                }
            } else {
                mechanism
            };
            repo.upsert_causal(&sare_memory::CausalLink {
                domain: domain.to_string(),
                cause: focus_key.to_string(),
                effect: effect.to_string(),
                mechanism: updated_mechanism.clone(),
                confidence: new_confidence,
                evidence_count: evidence_count + 1,
                last_observed: Some(Utc::now()),
            })?;
            json!({
                "domain": domain,
                "probe_kind": probe_kind,
                "focus_key": focus_key,
                "counterpart": effect,
                "solved": solved,
                "old_confidence": old_confidence,
                "new_confidence": new_confidence,
                "mechanism": updated_mechanism,
                "explanation_backed": explanation_backed,
            })
        }
        "contradiction_resolution" if !focus_key.is_empty() => {
            let world_repo = sare_memory::WorldModelRepo::new(db);
            if solved {
                let left =
                    sare_ingest::contradict_belief(db, domain, focus_key, "contradiction_probe")?;
                let right = if let Some(other) = counterpart {
                    Some(sare_ingest::contradict_belief(
                        db,
                        domain,
                        other,
                        "contradiction_probe",
                    )?)
                } else {
                    None
                };
                let left_split_marked = world_repo.mark_belief_split_candidate(
                    domain,
                    focus_key,
                    "active_contradiction_resolution",
                )?;
                let right_split_marked = if let Some(other) = counterpart {
                    world_repo.mark_belief_split_candidate(
                        domain,
                        other,
                        "active_contradiction_resolution",
                    )?
                } else {
                    false
                };
                json!({
                    "domain": domain,
                    "probe_kind": probe_kind,
                    "focus_key": focus_key,
                    "counterpart": counterpart,
                    "solved": solved,
                    "left_new_confidence": left.new_confidence,
                    "right_new_confidence": right.as_ref().map(|v| v.new_confidence),
                    "left_split_marked": left_split_marked,
                    "right_split_marked": right_split_marked,
                })
            } else {
                let merged = world_repo.merge_compatible_beliefs(domain)?;
                json!({
                    "domain": domain,
                    "probe_kind": probe_kind,
                    "focus_key": focus_key,
                    "counterpart": counterpart,
                    "solved": solved,
                    "belief_merges": merged,
                    "note": "failed contradiction resolution triggered compatibility merge pass",
                })
            }
        }
        _ => return Ok(None),
    };

    Ok(Some(event))
}

fn merge_world_model_delta(
    current: &mut sare_ingest::WorldModelDelta,
    next: sare_ingest::WorldModelDelta,
) {
    current.surprise_score = current.surprise_score.max(next.surprise_score);
    current.facts_added += next.facts_added;
    current
        .beliefs_strengthened
        .extend(next.beliefs_strengthened);
    current.beliefs_weakened.extend(next.beliefs_weakened);
    current
        .contradictions_found
        .extend(next.contradictions_found);
    current.new_causal_links.extend(next.new_causal_links);
    current.domains_affected.extend(next.domains_affected);
    current.domains_affected.sort();
    current.domains_affected.dedup();
}

fn grounded_failure_breakdown(report: &LearnCycleReport) -> GroundedFailureBreakdown {
    let mut breakdown = GroundedFailureBreakdown::default();
    for item in &report.per_item {
        if !is_grounded_report_item(item) {
            continue;
        }
        breakdown.attempted_grounded += 1;
        if item.solved {
            breakdown.solved_grounded += 1;
        }
        match item.grounded_failure_kind.as_deref() {
            Some("semantically_empty") => breakdown.semantically_empty += 1,
            Some("no_evidence") => breakdown.no_evidence += 1,
            Some("no_candidate") => breakdown.no_candidate += 1,
            Some("verifier_mismatch") => breakdown.verifier_mismatch += 1,
            Some("route_rejected") => breakdown.route_rejected += 1,
            _ => {}
        }
        breakdown.verified_candidates += item.grounded_verified_candidates.unwrap_or(0);
        breakdown.composed_candidates += item.grounded_composed_candidates.unwrap_or(0);
    }
    breakdown
}

fn is_grounded_report_item(item: &crate::solver::LearnItemReport) -> bool {
    item.algorithm_used == "semantic_grounding"
        || item.algorithm_used == "semantic_router_reject"
        || item.grounded_failure_kind.is_some()
        || matches!(
            item.source_kind.as_deref(),
            Some("grounded_review" | "uncertainty_reduction" | "contradiction_probe")
        )
}

fn last_wm_delta_has_structural_revision(delta: &sare_ingest::WorldModelDelta) -> bool {
    !delta.contradictions_found.is_empty()
        || !delta.beliefs_weakened.is_empty()
        || !delta.new_causal_links.is_empty()
}

fn stable_learning_expression_key(domain: &str, expression: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    domain.hash(&mut hasher);
    expression.trim().hash(&mut hasher);
    hasher.finish()
}

fn pending_count(rows: &[SourceTaskCount], source_kind: &str) -> i64 {
    rows.iter()
        .find(|row| row.source_kind == source_kind)
        .map(|row| row.pending)
        .unwrap_or(0)
}

fn reset_tasks_to_pending(
    repo: &LearningRepo<'_>,
    tasks: &[sare_memory::LearningTask],
) -> Result<()> {
    for task in tasks {
        repo.set_learning_task_status(&task.task_key, "pending")?;
    }
    Ok(())
}

fn normalize_task_expression(domain: &str, expression: &str) -> String {
    if domain != "logic" {
        return expression.trim().to_string();
    }
    expression
        .replace('(', " ( ")
        .replace(')', " ) ")
        .split_whitespace()
        .map(|token| match token {
            "AND" => "and".to_string(),
            "OR" => "or".to_string(),
            "NOT" => "not".to_string(),
            "TRUE" => "true".to_string(),
            "FALSE" => "false".to_string(),
            other if other.chars().all(|c| c.is_ascii_uppercase()) => other.to_ascii_lowercase(),
            other => other.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
        .replace("( ", "(")
        .replace(" )", ")")
}

fn recent_episode_window(db: &Db, limit: usize) -> Result<Vec<sare_memory::Episode>> {
    let repo = EpisodesRepo::new(db);
    let mut episodes = repo.recent_successes(limit as i64)?;
    episodes.extend(repo.all_recent_failures(limit as i64)?);
    episodes.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| a.problem.cmp(&b.problem))
    });
    episodes.truncate(limit);
    Ok(episodes)
}

fn bounded_synthesis_sources(
    db: &Db,
    report: &LearnCycleReport,
) -> Result<Vec<crate::synthesizer::SynthesisSource>> {
    use crate::synthesizer::{SynthesisSource, SynthesisSourceKind, TransformSynthesizer};

    let mut by_key: HashMap<(String, SynthesisSourceKind), Vec<String>> = HashMap::new();
    for item in &report.per_item {
        let Some(kind) = item.grounded_failure_kind.as_deref() else {
            continue;
        };
        let source_kind = match kind {
            "no_candidate" => Some(SynthesisSourceKind::GroundedNoCandidate),
            "verifier_mismatch" => Some(SynthesisSourceKind::GroundedVerifierMismatch),
            _ => None,
        };
        let Some(source_kind) = source_kind else {
            continue;
        };
        by_key
            .entry((item.domain.clone(), source_kind))
            .or_default()
            .push(item.expression.clone());
    }

    for source in TransformSynthesizer.aged_frontier_sources(db, 12)? {
        by_key
            .entry((source.domain.clone(), source.source_kind.clone()))
            .or_default()
            .extend(source.expressions);
    }

    let mut out: Vec<SynthesisSource> = by_key
        .into_iter()
        .map(|((domain, source_kind), expressions)| SynthesisSource {
            domain,
            expressions: dedupe_synthesis_expressions(expressions),
            source_kind,
        })
        .filter(|source| !source.expressions.is_empty())
        .collect();
    out.sort_by(|a, b| {
        b.expressions
            .len()
            .cmp(&a.expressions.len())
            .then_with(|| a.domain.cmp(&b.domain))
    });
    Ok(out)
}

fn dedupe_synthesis_expressions(expressions: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for expression in expressions {
        let key = normalize_expression(&expression);
        if seen.insert(key) {
            out.push(expression);
        }
    }
    out
}

fn normalize_expression(expression: &str) -> String {
    expression
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_ascii_lowercase()
}

fn is_formulaic_expression(expression: &str) -> bool {
    let compact = expression.trim();
    if compact.is_empty() || compact.len() > 64 {
        return false;
    }
    let has_operator = compact.contains('=')
        || compact.contains('+')
        || compact.contains('-')
        || compact.contains('*')
        || compact.contains('/')
        || compact.contains('^');
    if !has_operator {
        return false;
    }
    let alpha_tokens = compact
        .split_whitespace()
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()))
        .count();
    let long_word_tokens = compact
        .split_whitespace()
        .filter(|token| token.chars().all(|ch| ch.is_ascii_alphabetic()) && token.len() > 3)
        .count();
    let punctuation_ratio = compact
        .chars()
        .filter(|ch| !ch.is_ascii_alphanumeric() && !ch.is_ascii_whitespace())
        .count() as f64
        / compact.len() as f64;
    punctuation_ratio >= 0.08 && alpha_tokens <= 6 && long_word_tokens <= 2
}

fn meaningful_non_symbolic_formula(expression: &str) -> bool {
    let lower = expression.to_ascii_lowercase();
    if [
        "pressure",
        "volume",
        "temperature",
        "enthalpy",
        "energy",
        "velocity",
        "force",
        "mass",
        "rate",
        "concentration",
        "diffusion",
        "reaction",
        "cache",
        "queue",
        "latency",
        "throughput",
        "replica",
        "retry",
        "pv",
        "nrt",
        "delta_h",
        "delta_g",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return true;
    }
    let alpha_tokens = expression
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()) && token.len() > 1)
        .count();
    alpha_tokens >= 2
}

fn skip_thin_symbolic_seed(domain: &str, expression: &str) -> bool {
    !symbolic_bias_domain(domain)
        && is_formulaic_expression(expression)
        && !meaningful_non_symbolic_formula(expression)
}

fn stale_thin_symbolic_task(task: &sare_memory::LearningTask) -> bool {
    if stale_open_ended_grounded_task(task) {
        return true;
    }
    if !matches!(
        task.source_kind.as_str(),
        "grounded_review"
            | "retention_review"
            | "transfer_probe"
            | "uncertainty_reduction"
            | "concept_generalization"
    ) {
        return false;
    }
    if skip_thin_symbolic_seed(&task.domain, &task.expression) {
        return true;
    }
    semantically_thin_pending_probe(&task.domain, &task.expression)
}

fn stale_open_ended_grounded_task(task: &sare_memory::LearningTask) -> bool {
    matches!(
        task.source_kind.as_str(),
        "grounded_review" | "transfer_probe" | "uncertainty_reduction"
    ) && !answerable_grounded_prompt(&task.expression)
        && looks_open_ended_grounded_prompt(&task.expression)
}

fn answerable_grounded_prompt(expression: &str) -> bool {
    let lower = expression.trim().to_ascii_lowercase();
    lower.starts_with("grounded relation check:")
        || lower.starts_with("grounded causal check:")
        || lower.starts_with("grounded procedure check:")
        || lower.starts_with("grounded concrete-case check:")
}

fn looks_open_ended_grounded_prompt(expression: &str) -> bool {
    let lower = expression.trim().to_ascii_lowercase();
    [
        "explain ",
        "describe ",
        "compare ",
        "apply this ",
        "give a real-world case ",
        "find grounded evidence ",
        "identify a concrete ",
        "what causes or explains ",
        "restate this idea in different words:",
        "describe the procedure or steps ",
        "explain in words what relationship ",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle))
}

fn semantically_thin_pending_probe(domain: &str, expression: &str) -> bool {
    let lower = expression.to_ascii_lowercase();
    let prompt_like = [
        "explain in words what relationship ",
        "give a real-world case where ",
        "apply this ",
        "identify the implementation pattern for ",
        "write the core relationship symbolically for: ",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle) || lower.contains(needle));
    if !prompt_like {
        return false;
    }
    let focus = pending_probe_focus(expression);
    skip_thin_symbolic_seed(domain, focus)
        || (symbolic_bias_domain(domain) && is_formulaic_expression(focus))
}

fn pending_probe_focus(expression: &str) -> &str {
    let trimmed = expression.trim();
    if let Some((_, rhs)) = trimmed.rsplit_once(':') {
        return rhs.trim();
    }
    let lower = trimmed.to_ascii_lowercase();
    for prefix in [
        "give a real-world case where ",
        "explain in words what relationship ",
        "apply this ",
        "identify the implementation pattern for this ",
        "write the core relationship symbolically for: ",
    ] {
        if let Some(rest) = lower.strip_prefix(prefix) {
            let offset = trimmed.len().saturating_sub(rest.len());
            let tail = trimmed.get(offset..).unwrap_or(trimmed).trim();
            if prefix.starts_with("give a real-world case where ") {
                if let Some(core) = tail.strip_suffix(" matters") {
                    return core.trim();
                }
            }
            if prefix.starts_with("explain in words what relationship ") {
                if let Some(core) = tail.strip_suffix(" expresses") {
                    return core.trim();
                }
            }
            if prefix.starts_with("apply this ") {
                if let Some((_, rhs)) = tail.rsplit_once(':') {
                    return rhs.trim();
                }
            }
            return tail;
        }
    }
    trimmed
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn ratio(num: f64, denom: f64) -> f64 {
    if denom <= 0.0 {
        0.0
    } else {
        num / denom
    }
}

fn round2(value: f64) -> f64 {
    (value * 100.0).round() / 100.0
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_ingest::WorldModelDelta;
    use sare_memory::{
        Db, Episode, EpisodesRepo, GroundedSummary, LearningRepo, TransferStats, WorldModelRepo,
    };

    #[test]
    fn learn_cycle_seeds_weak_domain_artifacts_and_snapshots() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            pid: Some(1),
            code_version: "test".into(),
            snapshot_interval_seconds: 0,
            autonomy: AutonomyConfig::default(),
        });
        orch.boot(&db).unwrap();
        let report = orch
            .run_learn_cycle(&db, &[SolveItem::new("2 + 2").with_domain("mathematics")])
            .unwrap();
        assert_eq!(report.stats.attempted, 1);
        let repo = LearningRepo::new(&db);
        let artifacts = repo.verified_artifacts_for_domain("mathematics").unwrap();
        assert!(!artifacts.is_empty());
        assert!(repo.latest_snapshot("runtime").unwrap().is_some());
        assert!(!repo.pending_learning_tasks(20).unwrap().is_empty());
    }

    #[test]
    fn dashboard_payload_includes_acquisition_plan() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();
        let payload = orch.dashboard_payload(&db).unwrap();
        assert!(payload.get("acquisition_plan").is_some());
        assert!(payload.get("concepts").is_some());
        assert!(payload.get("consolidation").is_some());
        assert!(payload.get("history").is_some());
    }

    #[test]
    fn task_queue_cycle_marks_tasks_done() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();
        let report = orch.run_task_queue_cycle(&db, 2).unwrap();
        assert!(report.stats.attempted > 0);
        let queue = LearningRepo::new(&db).task_queue_summary().unwrap();
        assert!(queue.done > 0 || queue.pending > 0);
    }

    #[test]
    fn information_value_prefers_world_model_repair_over_symbolic_replay() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        let world_repo = WorldModelRepo::new(&db);
        world_repo
            .upsert_belief(&sare_memory::Belief {
                domain: "biology".into(),
                subject: "cell_membrane".into(),
                predicate: "controls".into(),
                value: "diffusion".into(),
                key: "cell_membrane_controls_diffusion".into(),
                confidence: 0.42,
                evidence_for: 1,
                evidence_against: 1,
                strength: "seeded_from_fact".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();

        let policy = crate::learning_policy::LearningDirector::compute_policy(
            &db,
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
        )
        .unwrap();

        let repair = sare_memory::LearningTask {
            task_key: "repair".into(),
            domain: "biology".into(),
            expression: "Explain why cell membranes control diffusion".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "repair".into(),
            suite_name: "test".into(),
            priority: 1.4,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({
                "generator_kind": "world_model_repair",
            }),
        };
        let replay = sare_memory::LearningTask {
            task_key: "replay".into(),
            domain: "mathematics".into(),
            expression: "2 + 3".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "replay".into(),
            suite_name: "test".into(),
            priority: 1.6,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({
                "generator_kind": "concept_generalization",
            }),
        };

        let repair_score = orch
            .compute_information_value(&db, &repair, &policy)
            .unwrap();
        let replay_score = orch
            .compute_information_value(&db, &replay, &policy)
            .unwrap();
        assert!(repair_score > replay_score);
    }

    #[test]
    fn learn_cycle_seeds_retention_tasks_from_recent_successes() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();
        orch.run_learn_cycle(&db, &[SolveItem::new("2 + 2").with_domain("mathematics")])
            .unwrap();
        let pending = LearningRepo::new(&db).pending_learning_tasks(100).unwrap();
        assert!(pending
            .iter()
            .any(|task| task.source_kind == "retention_review"));
    }

    #[test]
    fn maintenance_seeding_respects_existing_backlog() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();
        let repo = LearningRepo::new(&db);

        for idx in 0..120 {
            repo.upsert_learning_task(&sare_memory::LearningTask {
                task_key: format!("retention::{idx}"),
                domain: "mathematics".into(),
                expression: format!("2 + {idx}"),
                source_kind: "retention_review".into(),
                artifact_key: format!("retention-artifact::{idx}"),
                suite_name: "test".into(),
                priority: 1.0,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        orch.maybe_seed_maintenance_tasks(&db, None).unwrap();
        let pending_after = repo
            .pending_tasks_by_source("retention_review", 200)
            .unwrap();
        assert_eq!(pending_after.len(), 120);
    }

    #[test]
    fn grounded_failure_breakdown_counts_semantic_failure_modes() {
        let report = LearnCycleReport {
            stats: crate::solver::LearnCycleStats::default(),
            started_at: Utc::now().to_rfc3339(),
            finished_at: Utc::now().to_rfc3339(),
            per_item: vec![
                crate::solver::LearnItemReport {
                    expression: "grounded causal check: rust ownership".into(),
                    domain: "technology".into(),
                    algorithm_used: "semantic_grounding".into(),
                    source_kind: Some("grounded_review".into()),
                    artifact_key: None,
                    heldout: true,
                    suite_name: None,
                    solved: false,
                    steps: 0,
                    expansions: 0,
                    initial_energy: None,
                    final_energy: None,
                    elapsed_seconds: 0.0,
                    predicted_transform: None,
                    predicted_delta: None,
                    surprise: None,
                    avg_surprise: None,
                    transfer_outcome: None,
                    rescue_source: None,
                    error: None,
                    grounded_failure_kind: Some("no_candidate".into()),
                    grounded_candidate_count: Some(2),
                    grounded_verified_candidates: Some(0),
                    grounded_composed_candidates: Some(1),
                    episode_uuid: None,
                },
                crate::solver::LearnItemReport {
                    expression: "grounded procedure check: borrow checker".into(),
                    domain: "technology".into(),
                    algorithm_used: "semantic_grounding".into(),
                    source_kind: Some("uncertainty_reduction".into()),
                    artifact_key: None,
                    heldout: true,
                    suite_name: None,
                    solved: true,
                    steps: 1,
                    expansions: 0,
                    initial_energy: None,
                    final_energy: None,
                    elapsed_seconds: 0.0,
                    predicted_transform: None,
                    predicted_delta: None,
                    surprise: None,
                    avg_surprise: None,
                    transfer_outcome: None,
                    rescue_source: None,
                    error: None,
                    grounded_failure_kind: None,
                    grounded_candidate_count: Some(3),
                    grounded_verified_candidates: Some(2),
                    grounded_composed_candidates: Some(1),
                    episode_uuid: None,
                },
                crate::solver::LearnItemReport {
                    expression: "not (a or b)".into(),
                    domain: "logic".into(),
                    algorithm_used: "beam_search".into(),
                    source_kind: Some("failure_replay".into()),
                    artifact_key: None,
                    heldout: false,
                    suite_name: None,
                    solved: false,
                    steps: 0,
                    expansions: 0,
                    initial_energy: None,
                    final_energy: None,
                    elapsed_seconds: 0.0,
                    predicted_transform: None,
                    predicted_delta: None,
                    surprise: None,
                    avg_surprise: None,
                    transfer_outcome: None,
                    rescue_source: None,
                    error: None,
                    grounded_failure_kind: None,
                    grounded_candidate_count: None,
                    grounded_verified_candidates: None,
                    grounded_composed_candidates: None,
                    episode_uuid: None,
                },
            ],
        };

        let breakdown = grounded_failure_breakdown(&report);
        assert_eq!(breakdown.attempted_grounded, 2);
        assert_eq!(breakdown.solved_grounded, 1);
        assert_eq!(breakdown.no_candidate, 1);
        assert_eq!(breakdown.verified_candidates, 2);
        assert_eq!(breakdown.composed_candidates, 2);
    }

    #[test]
    fn uncertainty_seeding_uses_recent_failures_for_grounded_repair() {
        use sare_memory::{Episode, EpisodesRepo};

        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        EpisodesRepo::new(&db)
            .insert(&Episode::new(
                "technology",
                "Explain how ownership prevents aliasing bugs",
                false,
            ))
            .unwrap();

        let breakdown = GroundedFailureBreakdown {
            attempted_grounded: 6,
            solved_grounded: 0,
            no_candidate: 2,
            verifier_mismatch: 2,
            route_rejected: 1,
            ..GroundedFailureBreakdown::default()
        };
        assert!(breakdown.uncertainty_pressure_bonus() > 0);
        orch.seed_uncertainty_tasks(&db, 4).unwrap();

        let repo = LearningRepo::new(&db);
        assert!(!repo
            .pending_tasks_by_source("uncertainty_reduction", 32)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn bounded_synthesis_sources_only_use_grounded_failures_and_aged_frontier() {
        let db = Db::open_in_memory().unwrap();
        let now = Utc::now();
        LearningRepo::new(&db)
            .upsert_frontier_task(&sare_memory::FrontierTask {
                task_key: "frontier::aged".into(),
                domain: "technology".into(),
                expression: "aged frontier retry".into(),
                source_kind: "hard_problem".into(),
                artifact_key: None,
                difficulty: 0.6,
                fail_count: 3,
                last_fail_at: now - chrono::Duration::minutes(90),
                next_retry_at: now - chrono::Duration::minutes(1),
                scaffold_level: 1,
                metadata: Value::Null,
            })
            .unwrap();

        let report = LearnCycleReport {
            stats: crate::solver::LearnCycleStats::default(),
            started_at: Utc::now().to_rfc3339(),
            finished_at: Utc::now().to_rfc3339(),
            per_item: vec![
                crate::solver::LearnItemReport {
                    expression: "grounded relation check: cache invalidation".into(),
                    domain: "technology".into(),
                    algorithm_used: "semantic_grounding".into(),
                    source_kind: Some("grounded_review".into()),
                    artifact_key: None,
                    heldout: true,
                    suite_name: None,
                    solved: false,
                    steps: 0,
                    expansions: 0,
                    initial_energy: None,
                    final_energy: None,
                    elapsed_seconds: 0.0,
                    predicted_transform: None,
                    predicted_delta: None,
                    surprise: None,
                    avg_surprise: None,
                    transfer_outcome: None,
                    rescue_source: None,
                    error: None,
                    grounded_failure_kind: Some("no_candidate".into()),
                    grounded_candidate_count: Some(0),
                    grounded_verified_candidates: Some(0),
                    grounded_composed_candidates: Some(0),
                    episode_uuid: None,
                },
                crate::solver::LearnItemReport {
                    expression: "repeated generic failure".into(),
                    domain: "logic".into(),
                    algorithm_used: "beam_search".into(),
                    source_kind: Some("failure_replay".into()),
                    artifact_key: None,
                    heldout: false,
                    suite_name: None,
                    solved: false,
                    steps: 0,
                    expansions: 0,
                    initial_energy: None,
                    final_energy: None,
                    elapsed_seconds: 0.0,
                    predicted_transform: None,
                    predicted_delta: None,
                    surprise: None,
                    avg_surprise: None,
                    transfer_outcome: None,
                    rescue_source: None,
                    error: None,
                    grounded_failure_kind: None,
                    grounded_candidate_count: None,
                    grounded_verified_candidates: None,
                    grounded_composed_candidates: None,
                    episode_uuid: None,
                },
            ],
        };

        let sources = bounded_synthesis_sources(&db, &report).unwrap();
        assert_eq!(sources.len(), 2);
        assert!(sources.iter().any(|source| {
            source.domain == "technology"
                && source.source_kind
                    == crate::synthesizer::SynthesisSourceKind::GroundedNoCandidate
                && source
                    .expressions
                    .contains(&"grounded relation check: cache invalidation".to_string())
        }));
        assert!(sources.iter().any(|source| {
            source.domain == "technology"
                && source.source_kind == crate::synthesizer::SynthesisSourceKind::AgedFrontier
                && source
                    .expressions
                    .contains(&"aged frontier retry".to_string())
        }));
    }

    #[test]
    fn task_queue_cycle_seeds_grounded_review_tasks_from_failures() {
        use sare_memory::{Episode, EpisodesRepo};
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        // Pre-insert a genuine failure episode for physics.
        // We do not rely on the solver failing because simple expressions
        // (even free-variable ones like "x + y") are marked solved by beam search.
        let ep = Episode::new("physics", "unsolvable_integral_xyz", false);
        EpisodesRepo::new(&db).insert(&ep).unwrap();

        // A learn-cycle triggers seed_grounded_tasks which reads recent_failures.
        orch.run_learn_cycle(&db, &[SolveItem::new("2 + 2").with_domain("mathematics")])
            .unwrap();

        let pending = LearningRepo::new(&db).pending_learning_tasks(200).unwrap();
        assert!(
            pending
                .iter()
                .any(|task| task.source_kind == "grounded_review"),
            "expected a grounded_review task; got: {:?}",
            pending
                .iter()
                .map(|t| t.source_kind.as_str())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn purge_stale_pending_tasks_marks_thin_symbolic_non_symbolic_queue_items_obsolete() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        repo.upsert_learning_task(&sare_memory::LearningTask {
            task_key: "stale::technology".into(),
            domain: "technology".into(),
            expression: "Give a real-world case where x * 1100 matters".into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "stale::technology".into(),
            suite_name: "distribution_shift::technology".into(),
            priority: 3.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&sare_memory::LearningTask {
            task_key: "keep::chemistry".into(),
            domain: "chemistry".into(),
            expression: "PV = nRT".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "keep::chemistry".into(),
            suite_name: "grounded::chemistry".into(),
            priority: 2.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let purged = orch.purge_stale_pending_tasks(&db).unwrap();
        assert_eq!(purged, 1);
        assert_eq!(
            repo.learning_task("stale::technology")
                .unwrap()
                .unwrap()
                .status,
            "obsolete"
        );
        assert_eq!(
            repo.learning_task("keep::chemistry")
                .unwrap()
                .unwrap()
                .status,
            "pending"
        );
    }

    #[test]
    fn purge_stale_pending_tasks_marks_symbolic_prompt_wrappers_obsolete() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        repo.upsert_learning_task(&sare_memory::LearningTask {
            task_key: "stale::logic::wrapper".into(),
            domain: "logic".into(),
            expression: "Explain in words what relationship not (a and false) expresses".into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "stale::logic::wrapper".into(),
            suite_name: "distribution_shift::logic".into(),
            priority: 3.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let purged = orch.purge_stale_pending_tasks(&db).unwrap();
        assert_eq!(purged, 1);
        assert_eq!(
            repo.learning_task("stale::logic::wrapper")
                .unwrap()
                .unwrap()
                .status,
            "obsolete"
        );
    }

    #[test]
    fn purge_stale_pending_tasks_marks_recent_exact_replay_hotspots_obsolete() {
        use sare_memory::{Episode, EpisodesRepo};

        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        repo.upsert_learning_task(&sare_memory::LearningTask {
            task_key: "replay::logic".into(),
            domain: "logic".into(),
            expression: "not (a and false)".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "artifact::replay::logic".into(),
            suite_name: "logic::cooldown".into(),
            priority: 2.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let episodes = EpisodesRepo::new(&db);
        for _ in 0..3 {
            episodes
                .insert(&Episode::new("logic", "not (a and false)", true))
                .unwrap();
        }

        let purged = orch.purge_stale_pending_tasks(&db).unwrap();
        assert_eq!(purged, 1);
        let replay = repo.learning_task("replay::logic").unwrap().unwrap();
        assert_eq!(replay.status, "obsolete");
        assert_eq!(
            replay.last_result.get("reason").and_then(Value::as_str),
            Some("stale_or_recent_replay_cleanup")
        );
    }

    #[test]
    fn explanation_backed_causal_probe_rewrites_mechanism() {
        let db = Db::open_in_memory().unwrap();
        let event = apply_hypothesis_feedback(
            &db,
            "technology",
            &json!({
                "generator_kind": "hypothesis_probe",
                "probe_kind": "causal_mechanism_test",
                "source_belief": "ownership",
                "source_effect": "values can be copied freely",
                "rationale": "retest blocked explanation 'ownership because values can be copied freely'",
            }),
            true,
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            event.get("explanation_backed").and_then(Value::as_bool),
            Some(true)
        );
        let links = WorldModelRepo::new(&db)
            .causal_links_for_domain("technology")
            .unwrap();
        assert!(links.iter().any(|link| {
            link.cause == "ownership"
                && link.effect == "values can be copied freely"
                && link.mechanism.starts_with("verified_explanation::")
        }));
    }

    #[test]
    fn failed_belief_stress_marks_split_candidate_immediately() {
        let db = Db::open_in_memory().unwrap();
        WorldModelRepo::new(&db)
            .upsert_belief(&sare_memory::Belief {
                domain: "chemistry".into(),
                subject: "salt".into(),
                predicate: "is".into(),
                value: "always soluble".into(),
                key: "salt_soluble".into(),
                confidence: 0.42,
                evidence_for: 1,
                evidence_against: 0,
                strength: "seeded_from_fact".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();

        let event = apply_hypothesis_feedback(
            &db,
            "chemistry",
            &json!({
                "generator_kind": "hypothesis_probe",
                "probe_kind": "belief_stress_test",
                "source_belief": "salt_soluble",
            }),
            false,
        )
        .unwrap()
        .unwrap();

        assert_eq!(
            event.get("split_candidate_marked").and_then(Value::as_bool),
            Some(true)
        );
        let beliefs = WorldModelRepo::new(&db)
            .beliefs_by_domain("chemistry")
            .unwrap();
        assert!(beliefs.iter().any(|belief| {
            belief.key == "salt_soluble"
                && belief
                    .strength
                    .starts_with("split_candidate:active_hypothesis_failure")
        }));
    }

    #[test]
    fn failed_contradiction_resolution_runs_merge_pass() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&sare_memory::Belief {
            domain: "physics".into(),
            subject: "force".into(),
            predicate: "causes".into(),
            value: "motion".into(),
            key: "force_motion_a".into(),
            confidence: 0.51,
            evidence_for: 2,
            evidence_against: 0,
            strength: "seeded_from_fact".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_belief(&sare_memory::Belief {
            domain: "physics".into(),
            subject: "force".into(),
            predicate: "causes".into(),
            value: "motion".into(),
            key: "force_motion_b".into(),
            confidence: 0.55,
            evidence_for: 1,
            evidence_against: 0,
            strength: "seeded_from_fact".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();

        let event = apply_hypothesis_feedback(
            &db,
            "physics",
            &json!({
                "generator_kind": "hypothesis_probe",
                "probe_kind": "contradiction_resolution",
                "source_belief": "force_motion_a",
                "source_belief_right": "force_motion_b",
            }),
            false,
        )
        .unwrap()
        .unwrap();

        assert_eq!(event.get("belief_merges").and_then(Value::as_u64), Some(1));
        assert_eq!(repo.beliefs_by_domain("physics").unwrap().len(), 1);
    }

    #[test]
    fn task_to_solve_item_normalizes_python_style_logic() {
        let item = task_to_solve_item(sare_memory::LearningTask {
            task_key: "logic".into(),
            domain: "logic".into(),
            expression: "A OR (NOT A)".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "logic::artifact".into(),
            suite_name: "python_bootstrap".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        });
        assert_eq!(item.expression, "a or (not a)");
    }

    #[test]
    fn truth_gate_flags_duplicate_formula_replay() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        for _ in 0..8 {
            EpisodesRepo::new(&db)
                .insert(&Episode::new("mathematics", "PV = nRT", true))
                .unwrap();
        }

        let truth_gate = orch.learning_truth_gate(&db).unwrap();
        assert!(!truth_gate.passed);
        assert!(truth_gate.repeated_expression_leak.hotspot_count >= 1);
        assert!(truth_gate.symbolic_dominance.score >= 0.6);
        assert!(truth_gate
            .reasons
            .iter()
            .any(|reason| reason.contains("repeat leakage")));
    }

    #[test]
    fn truth_gate_passes_with_grounded_progress_and_verified_transfer() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();
        let repo = LearningRepo::new(&db);
        repo.set_transfer_stats(&TransferStats {
            runtime_transfer_attempts: 10,
            runtime_transfer_successes: 6,
            verified_transfer_runs: 5,
            verified_transfer_successes: 4,
            heldout_target_wins: 4,
            heldout_target_tests: 5,
        })
        .unwrap();
        repo.save_grounded_summary(&GroundedSummary {
            tasks: 12,
            successes: 9,
            success_rate: 0.75,
            payload: json!({"source": "test"}),
        })
        .unwrap();

        for (domain, problem) in [
            ("technology", "ownership prevents mutable aliasing"),
            ("knowledge", "photosynthesis stores light energy"),
            ("chemistry", "reaction rate increases with temperature"),
            ("code", "borrow checker rejects aliasing"),
        ] {
            EpisodesRepo::new(&db)
                .insert(&Episode::new(domain, problem, true))
                .unwrap();
        }

        let truth_gate = orch.learning_truth_gate(&db).unwrap();
        assert!(truth_gate.passed);
        assert!(truth_gate.verified_transfer.score >= 0.35);
        assert!(truth_gate.grounded_learning.score >= 0.55);
    }

    #[test]
    fn learning_live_exposes_truth_gate() {
        let db = Db::open_in_memory().unwrap();
        let mut orch = Orchestrator::new(OrchestratorConfig {
            role: RuntimeRole::Daemon,
            ..OrchestratorConfig::default()
        });
        orch.boot(&db).unwrap();

        let live = orch.learning_live(&db).unwrap();
        assert!(live.get("truth_gate").is_some());
        assert!(live.get("grounded_failure_breakdown").is_some());
        assert!(live.get("developmental_curriculum").is_some());
    }
}
