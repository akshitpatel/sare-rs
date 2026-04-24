//! Boot → solve → persist loop. First real replacement for the core
//! `brain.py::run_batch()` / `learn_daemon.py` hot path.
//!
//! Responsibilities:
//! - open the DB (callers pass an opened `Db`)
//! - for each problem: parse → strategy selection → search → record one `episodes` row and
//!   one `solves` row
//! - bump `runtime_state` so the API's `/api/health` reflects live activity
//! - return a typed [`LearnCycleReport`] so callers (daemon, CLI) can log
//!   and make decisions
//!
//! Still not fully ported: curriculum scheduling, homeostasis gating, rule
//! promotion, and real acquisition. This file now carries the first parity
//! slice for algorithm selection, transfer linkage, and rescue attribution.

use anyhow::Result;
use chrono::Utc;
use sare_core::energy::EnergyEvaluator;
use sare_core::{
    default_registry, parse, AttentionScorer, BeamSearch, MctsSearch, SearchConfig, SearchSummary,
    TransformRegistry,
};
use sare_memory::{CausalLink, Db, Episode, EpisodesRepo, Fact, LearningRepo, WorldModelRepo};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::hash_map::DefaultHasher;
use std::collections::{BTreeSet, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use std::time::Instant;

use crate::text_hygiene::compact_causal_summary;

use crate::algorithm_selector::{AlgorithmSelector, SelectorConfig, Strategy};
use crate::embeddings::EmbeddingsIndex;
use crate::event_bus::{events, publish};
use crate::generalization::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, GeneralizationEngine,
    PredictionLedgerEntry, ProposedAbstraction,
};
use crate::latent_memory::LatentMemory;
use crate::predictive_engine::PredictiveEngine;
use crate::reflection::ReflectionEngine;
use crate::working_attention::{WorkingAttentionModel, WorkingMemoryAttentionScorer};
use crate::working_memory::WorkingMemoryEngine;

pub struct SolveLoop {
    pub config: SearchConfig,
    pub evaluator: EnergyEvaluator,
    pub registry: TransformRegistry,
    pub selector: AlgorithmSelector,
    pub predictive_engine: PredictiveEngine,
    /// Loaded once per `run_batch` from the `value_heads` table. When
    /// present, every BeamSearch / MctsSearch call routes through
    /// `search_with_attention` so the head can bias ranking.
    pub attention: Option<Arc<dyn AttentionScorer>>,
    pub working_attention_model: Option<WorkingAttentionModel>,
    pub workspace_focus: Option<crate::orchestrator::WorkspaceFocus>,
}

impl Default for SolveLoop {
    fn default() -> Self {
        Self {
            config: SearchConfig::default(),
            evaluator: EnergyEvaluator::default(),
            registry: default_registry(),
            selector: AlgorithmSelector::new(SelectorConfig::default()),
            predictive_engine: PredictiveEngine::new(),
            attention: None,
            working_attention_model: None,
            workspace_focus: None,
        }
    }
}

/// One problem in a batch.
#[derive(Debug, Clone)]
pub struct SolveItem {
    pub expression: String,
    pub domain: Option<String>,
    pub source_kind: Option<String>,
    pub artifact_key: Option<String>,
    pub heldout: bool,
    pub suite_name: Option<String>,
    pub task_context: Option<Value>,
}

impl SolveItem {
    pub fn new(expression: impl Into<String>) -> Self {
        Self {
            expression: expression.into(),
            domain: None,
            source_kind: None,
            artifact_key: None,
            heldout: false,
            suite_name: None,
            task_context: None,
        }
    }
    pub fn with_domain(mut self, domain: impl Into<String>) -> Self {
        self.domain = Some(domain.into());
        self
    }
    pub fn with_source_kind(mut self, source_kind: impl Into<String>) -> Self {
        self.source_kind = Some(source_kind.into());
        self
    }
    pub fn with_artifact_key(mut self, artifact_key: impl Into<String>) -> Self {
        self.artifact_key = Some(artifact_key.into());
        self
    }
    pub fn heldout(mut self, heldout: bool) -> Self {
        self.heldout = heldout;
        self
    }
    pub fn with_suite_name(mut self, suite_name: impl Into<String>) -> Self {
        self.suite_name = Some(suite_name.into());
        self
    }
    pub fn with_task_context(mut self, task_context: Value) -> Self {
        self.task_context = Some(task_context);
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TransferContext {
    source_domain: String,
    target_domain: String,
    proposed_transform: String,
    source_representation: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LearnCycleStats {
    pub attempted: usize,
    pub solved: usize,
    pub failed: usize,
    pub parse_errors: usize,
    pub total_expansions: usize,
    pub total_elapsed_seconds: f64,
    pub transfer_linked_solves: usize,
    pub rescue_successes: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnCycleReport {
    pub stats: LearnCycleStats,
    pub per_item: Vec<LearnItemReport>,
    pub started_at: String,
    pub finished_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnItemReport {
    pub expression: String,
    pub domain: String,
    pub algorithm_used: String,
    pub source_kind: Option<String>,
    pub artifact_key: Option<String>,
    pub heldout: bool,
    pub suite_name: Option<String>,
    pub solved: bool,
    pub steps: usize,
    pub expansions: usize,
    pub initial_energy: Option<f64>,
    pub final_energy: Option<f64>,
    pub elapsed_seconds: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_transform: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted_delta: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub surprise: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub avg_surprise: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prediction_ledger_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub abstraction_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer_opportunity_id: Option<String>,
    pub transfer_outcome: Option<serde_json::Value>,
    pub rescue_source: Option<String>,
    pub error: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_failure_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_candidate_count: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_verified_candidates: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_composed_candidates: Option<usize>,
    pub episode_uuid: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroundedPromptIntent {
    Relation,
    Generic,
    Causal,
    Procedural,
    ConcreteCase,
}

#[derive(Debug, Clone, Default)]
struct GroundedEvidence {
    query_terms: usize,
    fact_matches: usize,
    strong_fact_matches: usize,
    inferred_fact_matches: usize,
    strong_inferred_fact_matches: usize,
    causal_fact_matches: usize,
    causal_link_matches: usize,
    procedural_fact_matches: usize,
    latent_keyword_overlap: usize,
    latent_procedural_matches: usize,
    semantic_text_matches: usize,
    semantic_causal_matches: usize,
    semantic_procedural_matches: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroundedAnswerKind {
    Relation,
    Causal,
    Procedural,
    ConcreteCase,
}

#[derive(Debug, Clone)]
struct GroundedAnswer {
    text: String,
    kind: GroundedAnswerKind,
    source: String,
    coverage: usize,
    evidence_terms: Vec<String>,
    evidence_score: f64,
    support_count: usize,
    composed: bool,
    structural_causal: bool,
    structural_procedural: bool,
    procedural_step_count: usize,
    verified: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GroundedFailureKind {
    SemanticallyEmpty,
    NoEvidence,
    NoCandidate,
    VerifierMismatch,
    RouteRejected,
}

#[derive(Debug, Clone)]
struct PredictionLedgerSeed {
    id: String,
    domain: String,
    source_kind: String,
    expression: String,
    predicted_transform: Option<String>,
    predicted_mechanism: Option<String>,
    expected_evidence: Vec<String>,
    abstraction_id: Option<String>,
    transfer_opportunity_id: Option<String>,
}

#[derive(Debug, Clone, Default)]
struct GroundedAnswerSelection {
    best: Option<GroundedAnswer>,
    candidate_count: usize,
    verified_count: usize,
    composed_candidates: usize,
}

impl SolveLoop {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run one learn cycle over `items`. Each solved problem becomes a
    /// persisted `episodes` row. Parse errors are captured per-item and
    /// counted, not fatal.
    pub fn run_batch(&mut self, db: &Db, items: &[SolveItem]) -> Result<LearnCycleReport> {
        let started_at = Utc::now();

        // Rebuild the registry from scratch each call so:
        //   1. learned/promoted state never compounds across calls,
        //   2. newly-promoted induced rules become visible immediately,
        //   3. demotions actually take effect on the next batch.
        self.registry = sare_core::default_registry();
        if let Err(e) = crate::learned_registry::extend_with_learned(&mut self.registry, db) {
            tracing::warn!("could not load learned transforms: {e}");
        }

        // Phase 2a: refresh the value-head attention scorer. Loaded once
        // per batch so a freshly-trained head takes effect immediately
        // on the next call without restarting the daemon.
        match crate::value_head::LinearValueHead::from_db(db) {
            Ok(Some(head)) => {
                self.attention = Some(Arc::new(head));
            }
            Ok(None) => {
                self.attention = None;
            }
            Err(e) => {
                tracing::warn!("could not load value head: {e}");
                self.attention = None;
            }
        }
        self.working_attention_model = WorkingAttentionModel::load(db).unwrap_or(None);
        self.workspace_focus = LearningRepo::new(db)
            .latest_snapshot("workspace_focus")
            .ok()
            .flatten()
            .and_then(|record| serde_json::from_value(record.payload).ok());

        // Apply learned promotion order so high-support transforms are tried
        // first by BeamSearch — mirrors Python's `_promoted_rule_names` logic.
        let promoted = ReflectionEngine.promoted_transform_order(db);
        if !promoted.is_empty() {
            self.registry.reorder_by_ids(&promoted);
        }
        let mut stats = LearnCycleStats::default();
        let mut per_item = Vec::with_capacity(items.len());

        for item in items {
            stats.attempted += 1;
            let domain = item
                .domain
                .clone()
                .unwrap_or_else(|| infer_domain(&item.expression));
            let (linked_abstraction_id, linked_transfer_opportunity_id) =
                linked_generalization_ids(item);

            if should_route_to_grounded_solver(item, &domain) {
                let routed = self.run_grounded_item(db, item, &domain)?;
                if routed.solved {
                    stats.solved += 1;
                } else {
                    stats.failed += 1;
                }
                if routed.transfer_outcome.is_some() {
                    stats.transfer_linked_solves += 1;
                }
                stats.total_expansions += routed.expansions;
                stats.total_elapsed_seconds += routed.elapsed_seconds;
                per_item.push(routed);
                continue;
            }

            let graph = match parse(&item.expression) {
                Ok(g) => g,
                Err(e) => {
                    stats.parse_errors += 1;
                    let prediction_seed = prediction_seed(
                        &domain,
                        item,
                        Some("parse_error".into()),
                        None,
                        linked_abstraction_id.clone(),
                        linked_transfer_opportunity_id.clone(),
                        vec!["parseable_expression".into()],
                    );
                    let _ = record_prediction_start(db, &prediction_seed);
                    let _ = record_prediction_finish(
                        db,
                        &prediction_seed,
                        false,
                        Some(format!("parse error: {e}")),
                        Some("parse_error".into()),
                        Some("parse_failure".into()),
                        vec!["parse_error".into()],
                        1.0,
                    );
                    per_item.push(LearnItemReport {
                        expression: item.expression.clone(),
                        domain: domain.clone(),
                        algorithm_used: "parse_error".into(),
                        source_kind: item.source_kind.clone(),
                        artifact_key: item.artifact_key.clone(),
                        heldout: item.heldout,
                        suite_name: item.suite_name.clone(),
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
                        prediction_ledger_id: Some(prediction_seed.id),
                        abstraction_id: linked_abstraction_id.clone(),
                        transfer_opportunity_id: linked_transfer_opportunity_id.clone(),
                        transfer_outcome: None,
                        rescue_source: None,
                        error: Some(format!("parse error: {e}")),
                        grounded_failure_kind: None,
                        grounded_candidate_count: None,
                        grounded_verified_candidates: None,
                        grounded_composed_candidates: None,
                        episode_uuid: None,
                    });
                    continue;
                }
            };

            let initial = self.evaluator.compute(&graph);
            let strategy =
                self.selector
                    .select(db, &domain, strategy_options_for_domain(&domain))?;
            let working_memory =
                WorkingMemoryEngine.build_snapshot(db, &domain, Some(&item.expression), 10)?;
            let attention_features = WorkingMemoryAttentionScorer::feature_summary(
                &working_memory,
                Some(&item.expression),
                &graph,
            );
            let scorer = self.attention_for_item(&working_memory, &item.expression);
            let scorer_ref = scorer.as_deref();
            let prediction_seed = prediction_seed(
                &domain,
                item,
                Some(strategy.as_str().to_string()),
                Some("symbolic_search".into()),
                linked_abstraction_id.clone(),
                linked_transfer_opportunity_id.clone(),
                symbolic_expected_evidence(item, &domain),
            );
            let _ = record_prediction_start(db, &prediction_seed);
            let (algorithm_used, mut summary) = self.run_strategy(&graph, strategy, scorer_ref);
            let mut rescue_source = None;
            if !summary.solved {
                if strategy != Strategy::Beam {
                    let rescue = BeamSearch.search_with_attention(
                        &graph,
                        &self.evaluator,
                        &self.registry,
                        &self.config,
                        scorer_ref,
                    );
                    if rescue.solved {
                        rescue_source = Some("beam_fallback".to_string());
                        summary = rescue;
                        stats.rescue_successes += 1;
                    }
                } else {
                    let mut greedy_cfg = self.config.clone();
                    greedy_cfg.beam_width = 1;
                    let rescue = BeamSearch.search_with_attention(
                        &graph,
                        &self.evaluator,
                        &self.registry,
                        &greedy_cfg,
                        scorer_ref,
                    );
                    if rescue.solved {
                        rescue_source = Some("greedy_retry".to_string());
                        summary = rescue;
                        stats.rescue_successes += 1;
                    }
                }
            }

            if summary.solved {
                stats.solved += 1;
            } else {
                stats.failed += 1;
            }
            self.selector
                .record_outcome(db, &domain, strategy, summary.solved)?;
            stats.total_expansions += summary.expansions;
            stats.total_elapsed_seconds += summary.elapsed_seconds;

            let transfer_outcome = derive_transfer_outcome(item, &domain, &summary);
            if transfer_outcome.is_some() {
                stats.transfer_linked_solves += 1;
            }

            let predicted_transform = strategy.as_str().to_string();
            let actual_transform = summary
                .transforms_applied
                .last()
                .cloned()
                .unwrap_or_else(|| algorithm_used.to_string());
            let predicted_delta =
                predicted_delta_for_strategy(strategy, initial.total(), summary.solved);
            let actual_delta = (initial.total() - summary.final_energy.total()).max(0.0);
            let (avg_surprise, surprise_high) = self.predictive_engine.observe_and_maybe_alert(
                &predicted_transform,
                &actual_transform,
                actual_delta,
                predicted_delta,
                &domain,
            );
            publish(
                "solve_complete",
                events::solve_complete(
                    &domain,
                    summary.solved,
                    actual_delta,
                    summary.transforms_applied.clone(),
                ),
            );
            if surprise_high {
                tracing::debug!(
                    domain = %domain,
                    avg_surprise,
                    "predictive engine observed high surprise"
                );
            }
            let _ = record_prediction_finish(
                db,
                &prediction_seed,
                summary.solved,
                Some(format!("{:?}", summary.final_graph)),
                Some(actual_transform.clone()),
                rescue_source
                    .clone()
                    .or_else(|| Some(algorithm_used.to_string())),
                symbolic_observed_evidence(&summary, rescue_source.as_deref()),
                (actual_delta - predicted_delta).abs(),
            );

            // Persist the episode.
            let mut ep = Episode::new(&domain, &item.expression, summary.solved);
            ep.steps = summary.steps as u32;
            ep.final_energy = Some(summary.final_energy.total());
            ep.transforms = summary.transforms_applied.clone();
            ep.metadata = json!({
                "initial_energy": initial.total(),
                "compute_time_seconds": summary.elapsed_seconds,
                "energy_trajectory": summary.energy_trajectory,
                "algorithm_used": algorithm_used,
                "source_kind": item.source_kind,
                "artifact_key": item.artifact_key,
                "suite_name": item.suite_name,
                "heldout": item.heldout,
                "transfer_outcome": transfer_outcome,
                "prediction_ledger_id": prediction_seed.id.clone(),
                "abstraction_id": linked_abstraction_id.clone(),
                "transfer_opportunity_id": linked_transfer_opportunity_id.clone(),
                "rescue_source": rescue_source,
                "working_attention": attention_features,
                "working_memory_summary": {
                    "active_beliefs": working_memory.active_beliefs,
                    "active_hypotheses": working_memory.active_hypotheses,
                    "active_contradictions": working_memory.active_contradictions,
                    "active_causal_links": working_memory.active_causal_links,
                    "total_salience": working_memory.total_salience,
                },
                "via": "SolveLoop::run_batch",
            });
            let repo = EpisodesRepo::new(db);
            let episode_uuid = match repo.insert(&ep) {
                Ok(_) => Some(ep.uuid.to_string()),
                Err(e) => {
                    tracing::warn!(error = %e, "episode persist failed");
                    None
                }
            };

            // Observe solve outcome in the world model (CASCADE §1.1).
            if summary.solved {
                let delta_energy = initial.total() - summary.final_energy.total();
                if let Some(transform) = summary.transforms_applied.last() {
                    let surprise = (actual_delta - predicted_delta).abs();
                    let _ = crate::world::WorldSimulator.observe_solve(
                        db,
                        &domain,
                        transform,
                        delta_energy,
                        surprise,
                    );
                }

                // Record transforms for analogy-transfer analysis (CASCADE Phase 2).
                // Load → observe → persist in a single scope so we don't keep the
                // engine in memory across items (stateless-per-item pattern).
                if let Ok(mut analogy) = crate::analogy::AnalogyEngine::load_or_default(db) {
                    analogy.observe(&domain, &summary.transforms_applied, true);
                    let _ = analogy.persist(db);
                }
            }

            per_item.push(LearnItemReport {
                expression: item.expression.clone(),
                domain,
                algorithm_used: algorithm_used.to_string(),
                source_kind: item.source_kind.clone(),
                artifact_key: item.artifact_key.clone(),
                heldout: item.heldout,
                suite_name: item.suite_name.clone(),
                solved: summary.solved,
                steps: summary.steps,
                expansions: summary.expansions,
                initial_energy: Some(initial.total()),
                final_energy: Some(summary.final_energy.total()),
                elapsed_seconds: summary.elapsed_seconds,
                predicted_transform: Some(predicted_transform),
                predicted_delta: Some(predicted_delta),
                surprise: Some((actual_delta - predicted_delta).abs()),
                avg_surprise: Some(avg_surprise),
                prediction_ledger_id: Some(prediction_seed.id),
                abstraction_id: linked_abstraction_id,
                transfer_opportunity_id: linked_transfer_opportunity_id,
                transfer_outcome,
                rescue_source,
                error: None,
                grounded_failure_kind: None,
                grounded_candidate_count: None,
                grounded_verified_candidates: None,
                grounded_composed_candidates: None,
                episode_uuid,
            });
        }

        let finished_at = Utc::now();
        touch_runtime_state(db, &stats)?;

        Ok(LearnCycleReport {
            stats,
            per_item,
            started_at: started_at.to_rfc3339(),
            finished_at: finished_at.to_rfc3339(),
        })
    }

    fn run_grounded_item(
        &mut self,
        db: &Db,
        item: &SolveItem,
        domain: &str,
    ) -> Result<LearnItemReport> {
        self.run_grounded_item_inner(db, item, domain, true)
    }

    pub(crate) fn run_grounded_eval_case(
        &mut self,
        db: &Db,
        item: &SolveItem,
    ) -> Result<LearnItemReport> {
        let domain = item
            .domain
            .clone()
            .unwrap_or_else(|| infer_domain(&item.expression));
        self.run_grounded_item_inner(db, item, &domain, false)
    }

    fn run_grounded_item_inner(
        &mut self,
        db: &Db,
        item: &SolveItem,
        domain: &str,
        persist_episode: bool,
    ) -> Result<LearnItemReport> {
        let started = Instant::now();
        let (linked_abstraction_id, linked_transfer_opportunity_id) =
            linked_generalization_ids(item);
        let source_kind = item.source_kind.as_deref().unwrap_or("");
        let query = item.expression.trim();
        let query_family = representation_family_for_expression(query);
        let semantically_empty = semantically_empty_grounded_probe(query, domain);
        let prompt_intent = grounded_prompt_intent(query);
        let prediction_seed = prediction_seed(
            domain,
            item,
            Some("semantic_grounding".into()),
            Some(query_family.to_string()),
            linked_abstraction_id.clone(),
            linked_transfer_opportunity_id.clone(),
            grounded_expected_evidence(prompt_intent, query_family),
        );
        let _ = record_prediction_start(db, &prediction_seed);

        let mut semantic_hits = Vec::new();
        let mut latent_hits = Vec::new();
        let mut facts = Vec::new();
        let mut causal_links = Vec::new();
        let mut inferred_facts = Vec::new();
        if !semantically_empty {
            let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
            let retrieval_query = format!("{domain} {query}");
            semantic_hits = embeddings.query_hybrid(&retrieval_query, domain, 6, true);
            let mut latent_memory = LatentMemory::load(db).unwrap_or_default();
            if latent_memory.prototypes.is_empty() {
                latent_memory = LatentMemory::rebuild_from_memory(db, 2_000).unwrap_or_default();
                let _ = LearningRepo::new(db)
                    .save_snapshot("latent_memory", &serde_json::to_value(&latent_memory)?);
            }
            latent_hits = latent_memory.query(domain, &retrieval_query, 4);
            let world = WorldModelRepo::new(db);
            facts = world.facts_by_domain(domain)?;
            causal_links = world.causal_links_for_domain(domain)?;
            inferred_facts =
                crate::fact_inference::FactInference::infer_for_grounding(db, domain, query, 8)?
                    .facts;
        }

        let top_score = semantic_hits.first().map(|hit| hit.score).unwrap_or(0.0);
        let same_domain_hits = semantic_hits
            .iter()
            .filter(|hit| hit.domain == domain && hit.score >= 0.22)
            .count();
        let grounded_hits = semantic_hits
            .iter()
            .filter(|hit| {
                hit.score >= 0.20
                    && matches!(
                        hit.representation_family.as_str(),
                        "grounded" | "textual" | "causal" | "procedural"
                    )
            })
            .count();
        let cross_representation_hits = semantic_hits
            .iter()
            .filter(|hit| hit.domain != domain || hit.representation_family != query_family)
            .count();
        let latent_support = latent_hits
            .iter()
            .filter(|proto| proto.domain == domain || proto.transfer_value >= 0.18)
            .count();
        let evidence = grounded_evidence(
            query,
            &facts,
            &inferred_facts,
            &causal_links,
            &latent_hits,
            &semantic_hits,
        );
        let grounded_answer_selection = if semantically_empty {
            GroundedAnswerSelection::default()
        } else {
            extract_grounded_answer(
                query,
                domain,
                prompt_intent,
                &facts,
                &inferred_facts,
                &causal_links,
                &latent_hits,
                &semantic_hits,
            )
        };
        let grounded_answer = grounded_answer_selection.best.clone();
        let route_confident = if semantically_empty {
            false
        } else {
            grounded_route_confident(
                source_kind,
                prompt_intent,
                top_score,
                same_domain_hits,
                grounded_hits,
                cross_representation_hits,
                latent_support,
                facts.len() + inferred_facts.len(),
                &evidence,
            )
        };
        let solved = if semantically_empty {
            false
        } else {
            grounded_answer
                .as_ref()
                .map(|answer| answer.verified && (route_confident || answer.evidence_score >= 2.1))
                .unwrap_or(false)
        };
        let grounded_failure_kind = if solved {
            None
        } else if semantically_empty {
            Some(GroundedFailureKind::SemanticallyEmpty)
        } else if semantic_hits.is_empty()
            && latent_hits.is_empty()
            && facts.is_empty()
            && inferred_facts.is_empty()
            && causal_links.is_empty()
        {
            Some(GroundedFailureKind::NoEvidence)
        } else if grounded_answer_selection.candidate_count == 0 {
            Some(GroundedFailureKind::NoCandidate)
        } else if grounded_answer_selection.verified_count == 0 {
            Some(GroundedFailureKind::VerifierMismatch)
        } else if !route_confident {
            Some(GroundedFailureKind::RouteRejected)
        } else {
            None
        };
        let algorithm_used = if semantically_empty {
            "semantic_router_reject"
        } else {
            "semantic_grounding"
        };
        let error = match grounded_failure_kind {
            Some(GroundedFailureKind::SemanticallyEmpty) => {
                Some("semantic probe too thin to ground honestly".to_string())
            }
            Some(GroundedFailureKind::NoEvidence) => {
                Some("insufficient grounded semantic evidence".to_string())
            }
            Some(GroundedFailureKind::NoCandidate) => {
                Some("grounded evidence did not produce an answer candidate".to_string())
            }
            Some(GroundedFailureKind::VerifierMismatch) => {
                Some("grounded answer candidate failed intent verification".to_string())
            }
            Some(GroundedFailureKind::RouteRejected) => {
                Some("grounded answer candidate passed verification but route confidence stayed below threshold".to_string())
            }
            None => None,
        };
        let initial_energy = 1.0;
        let final_energy = if solved { 0.45 } else { 1.0 };
        let transfer_outcome = if solved {
            grounded_transfer_outcome(item, domain, query_family, top_score)
        } else {
            None
        };
        let grounded_answer_payload = grounded_answer.as_ref().map(grounded_answer_payload_value);
        let semantic_matches_payload = semantic_hits
            .iter()
            .take(4)
            .map(semantic_match_payload_value)
            .collect::<Vec<_>>();
        let inference_traces_payload = inferred_facts
            .iter()
            .take(4)
            .map(|fact| {
                json!({
                    "subject": fact.subject,
                    "predicate": fact.predicate,
                    "value": fact.value,
                    "confidence": fact.confidence,
                    "rule": fact.trace.rule,
                    "premises": fact.trace.premises,
                })
            })
            .collect::<Vec<_>>();
        let latent_matches_payload = latent_hits
            .iter()
            .take(3)
            .map(latent_match_payload_value)
            .collect::<Vec<_>>();
        let semantic_to_answer_conversion =
            semantic_to_answer_conversion(grounded_answer.as_ref(), &semantic_hits);
        let mut abstraction_candidate_ids = Vec::new();
        if solved {
            let generalization = GeneralizationEngine::new(db);
            for proposed in grounded_abstraction_candidates(
                item,
                domain,
                prompt_intent,
                grounded_answer.as_ref(),
            ) {
                let record = generalization.upsert_candidate(&proposed)?;
                abstraction_candidate_ids.push(record.id);
            }
            for proposed in crate::fact_inference::FactInference::abstraction_candidates(
                domain,
                &inferred_facts,
            ) {
                let record = generalization.upsert_candidate(&proposed)?;
                abstraction_candidate_ids.push(record.id);
            }
            abstraction_candidate_ids.sort();
            abstraction_candidate_ids.dedup();
        }
        let actual_abstraction_id = linked_abstraction_id
            .clone()
            .or_else(|| abstraction_candidate_ids.first().cloned());

        let mut semantic_support = serde_json::Map::new();
        semantic_support.insert("query_family".into(), json!(query_family));
        semantic_support.insert(
            "prompt_intent".into(),
            json!(grounded_prompt_intent_label(prompt_intent)),
        );
        semantic_support.insert("semantically_empty".into(), json!(semantically_empty));
        semantic_support.insert("top_score".into(), json!(top_score));
        semantic_support.insert("same_domain_hits".into(), json!(same_domain_hits));
        semantic_support.insert("grounded_hits".into(), json!(grounded_hits));
        semantic_support.insert(
            "cross_representation_hits".into(),
            json!(cross_representation_hits),
        );
        semantic_support.insert("latent_support".into(), json!(latent_support));
        semantic_support.insert("fact_count".into(), json!(facts.len()));
        semantic_support.insert("inferred_fact_count".into(), json!(inferred_facts.len()));
        semantic_support.insert(
            "inference_trace_count".into(),
            json!(inferred_facts
                .iter()
                .filter(|fact| !fact.trace.premises.is_empty())
                .count()),
        );
        semantic_support.insert("causal_link_count".into(), json!(causal_links.len()));
        semantic_support.insert("query_terms".into(), json!(evidence.query_terms));
        semantic_support.insert("fact_matches".into(), json!(evidence.fact_matches));
        semantic_support.insert(
            "strong_fact_matches".into(),
            json!(evidence.strong_fact_matches),
        );
        semantic_support.insert(
            "inferred_fact_matches".into(),
            json!(evidence.inferred_fact_matches),
        );
        semantic_support.insert(
            "strong_inferred_fact_matches".into(),
            json!(evidence.strong_inferred_fact_matches),
        );
        semantic_support.insert(
            "causal_fact_matches".into(),
            json!(evidence.causal_fact_matches),
        );
        semantic_support.insert(
            "causal_link_matches".into(),
            json!(evidence.causal_link_matches),
        );
        semantic_support.insert(
            "procedural_fact_matches".into(),
            json!(evidence.procedural_fact_matches),
        );
        semantic_support.insert(
            "latent_keyword_overlap".into(),
            json!(evidence.latent_keyword_overlap),
        );
        semantic_support.insert(
            "latent_procedural_matches".into(),
            json!(evidence.latent_procedural_matches),
        );
        semantic_support.insert(
            "semantic_text_matches".into(),
            json!(evidence.semantic_text_matches),
        );
        semantic_support.insert(
            "semantic_causal_matches".into(),
            json!(evidence.semantic_causal_matches),
        );
        semantic_support.insert(
            "semantic_procedural_matches".into(),
            json!(evidence.semantic_procedural_matches),
        );
        semantic_support.insert(
            "semantic_to_answer_conversion".into(),
            json!(semantic_to_answer_conversion),
        );
        semantic_support.insert(
            "abstraction_candidates".into(),
            json!(abstraction_candidate_ids.clone()),
        );
        semantic_support.insert("route_confident".into(), json!(route_confident));
        semantic_support.insert(
            "grounded_failure_kind".into(),
            json!(grounded_failure_kind.map(grounded_failure_kind_label)),
        );
        semantic_support.insert(
            "grounded_candidate_count".into(),
            json!(grounded_answer_selection.candidate_count),
        );
        semantic_support.insert(
            "grounded_verified_candidates".into(),
            json!(grounded_answer_selection.verified_count),
        );
        semantic_support.insert(
            "grounded_composed_candidates".into(),
            json!(grounded_answer_selection.composed_candidates),
        );
        semantic_support.insert("grounded_answer".into(), json!(grounded_answer_payload));
        semantic_support.insert("semantic_matches".into(), json!(semantic_matches_payload));
        semantic_support.insert("inference_traces".into(), json!(inference_traces_payload));
        semantic_support.insert("latent_matches".into(), json!(latent_matches_payload));
        let observed_evidence = grounded_observed_evidence(
            grounded_answer.as_ref(),
            grounded_failure_kind,
            &abstraction_candidate_ids,
            &inferred_facts,
        );
        let _ = record_prediction_finish(
            db,
            &prediction_seed,
            solved,
            grounded_answer.as_ref().map(|answer| answer.text.clone()),
            Some(algorithm_used.to_string()),
            grounded_answer
                .as_ref()
                .map(|answer| answer.source.clone())
                .or_else(|| {
                    grounded_failure_kind
                        .map(grounded_failure_kind_label)
                        .map(str::to_string)
                }),
            observed_evidence,
            semantic_support
                .get("semantic_to_answer_conversion")
                .and_then(Value::as_f64)
                .map(|conversion| (1.0 - conversion).max(0.0))
                .unwrap_or_else(|| if solved { 0.1 } else { 1.0 }),
        );

        let episode_uuid = if persist_episode {
            let mut ep = Episode::new(domain.to_string(), item.expression.clone(), solved);
            ep.steps = usize::from(solved) as u32;
            ep.final_energy = Some(final_energy);
            ep.transforms = if solved {
                vec!["semantic_grounding".into()]
            } else {
                Vec::new()
            };
            ep.metadata = json!({
                "initial_energy": initial_energy,
                "compute_time_seconds": started.elapsed().as_secs_f64(),
                "algorithm_used": algorithm_used,
                "source_kind": item.source_kind,
                "artifact_key": item.artifact_key,
                "suite_name": item.suite_name,
                "heldout": item.heldout,
                "transfer_outcome": transfer_outcome,
                "prediction_ledger_id": prediction_seed.id.clone(),
                "abstraction_id": actual_abstraction_id.clone(),
                "transfer_opportunity_id": linked_transfer_opportunity_id.clone(),
                "abstraction_candidates": abstraction_candidate_ids.clone(),
                "semantic_route": true,
                "semantic_support": semantic_support,
                "via": "SolveLoop::run_grounded_item",
            });
            match EpisodesRepo::new(db).insert(&ep) {
                Ok(_) => Some(ep.uuid.to_string()),
                Err(e) => {
                    tracing::warn!(error = %e, "grounded episode persist failed");
                    None
                }
            }
        } else {
            None
        };

        Ok(LearnItemReport {
            expression: item.expression.clone(),
            domain: domain.to_string(),
            algorithm_used: algorithm_used.into(),
            source_kind: item.source_kind.clone(),
            artifact_key: item.artifact_key.clone(),
            heldout: item.heldout,
            suite_name: item.suite_name.clone(),
            solved,
            steps: usize::from(solved),
            expansions: 0,
            initial_energy: Some(initial_energy),
            final_energy: Some(final_energy),
            elapsed_seconds: started.elapsed().as_secs_f64(),
            predicted_transform: Some("semantic_grounding".into()),
            predicted_delta: Some(if solved { 0.55 } else { 0.0 }),
            surprise: None,
            avg_surprise: None,
            prediction_ledger_id: Some(prediction_seed.id),
            abstraction_id: actual_abstraction_id,
            transfer_opportunity_id: linked_transfer_opportunity_id,
            transfer_outcome,
            rescue_source: None,
            error,
            grounded_failure_kind: grounded_failure_kind
                .map(|kind| grounded_failure_kind_label(kind).to_string()),
            grounded_candidate_count: Some(grounded_answer_selection.candidate_count),
            grounded_verified_candidates: Some(grounded_answer_selection.verified_count),
            grounded_composed_candidates: Some(grounded_answer_selection.composed_candidates),
            episode_uuid,
        })
    }
}

impl SolveLoop {
    fn attention_for_item(
        &self,
        working_memory: &crate::working_memory::WorkingMemorySnapshot,
        expression: &str,
    ) -> Option<Arc<dyn AttentionScorer>> {
        let base = FocusAttentionScorer::compose(
            self.attention.clone(),
            self.workspace_focus.clone(),
            Some(expression),
        );
        WorkingMemoryAttentionScorer::compose(
            base,
            self.working_attention_model.clone(),
            working_memory.clone(),
            Some(expression),
        )
    }

    fn run_strategy(
        &self,
        graph: &sare_core::Graph,
        strategy: Strategy,
        scorer: Option<&dyn AttentionScorer>,
    ) -> (&'static str, SearchSummary) {
        match strategy {
            Strategy::Greedy => {
                let mut cfg = self.config.clone();
                cfg.beam_width = 1;
                (
                    "greedy",
                    BeamSearch.search_with_attention(
                        graph,
                        &self.evaluator,
                        &self.registry,
                        &cfg,
                        scorer,
                    ),
                )
            }
            Strategy::Mcts => (
                "mcts",
                MctsSearch.search_with_attention(
                    graph,
                    &self.evaluator,
                    &self.registry,
                    &self.config,
                    scorer,
                ),
            ),
            Strategy::RandomRestart | Strategy::Beam => (
                "beam_search",
                BeamSearch.search_with_attention(
                    graph,
                    &self.evaluator,
                    &self.registry,
                    &self.config,
                    scorer,
                ),
            ),
        }
    }
}

#[derive(Clone)]
struct FocusAttentionScorer {
    base: Option<Arc<dyn AttentionScorer>>,
    focus_tokens: HashSet<String>,
}

impl FocusAttentionScorer {
    fn compose(
        base: Option<Arc<dyn AttentionScorer>>,
        focus: Option<crate::orchestrator::WorkspaceFocus>,
        expression: Option<&str>,
    ) -> Option<Arc<dyn AttentionScorer>> {
        let mut focus_tokens = HashSet::new();
        if let Some(focus) = focus {
            if let Some(domain) = focus.domain {
                focus_tokens.extend(fact_text_terms(&domain));
            }
            if let Some(source_kind) = focus.source_kind {
                focus_tokens.extend(fact_text_terms(&source_kind));
            }
            focus_tokens.extend(fact_text_terms(&focus.module));
            focus_tokens.extend(fact_text_terms(&focus.content.to_string()));
        }
        if let Some(expression) = expression {
            focus_tokens.extend(fact_text_terms(expression));
        }
        if base.is_none() && focus_tokens.is_empty() {
            return None;
        }
        Some(Arc::new(Self { base, focus_tokens }))
    }
}

impl AttentionScorer for FocusAttentionScorer {
    fn score(&self, graph: &sare_core::Graph, energy: &sare_core::energy::EnergyScore) -> f64 {
        let base = self
            .base
            .as_deref()
            .map(|scorer| scorer.score(graph, energy))
            .unwrap_or(0.0);
        if self.focus_tokens.is_empty() {
            return base;
        }
        let graph_tokens: HashSet<String> = graph
            .nodes()
            .flat_map(|node| fact_text_terms(&node.label).into_iter())
            .collect();
        let overlap = self
            .focus_tokens
            .iter()
            .filter(|token| graph_tokens.contains(*token))
            .count();
        let bonus = -((overlap as f64) * 0.12).min(0.8);
        base + bonus
    }
}

/// Bump `runtime_state` so `/api/health` + `/api/db/info` reflect the
/// most recent cycle. Namespace-free key-value writes: last write wins.
fn touch_runtime_state(db: &Db, stats: &LearnCycleStats) -> Result<()> {
    let conn = db.conn();
    let payload = serde_json::json!({
        "last_cycle_at": Utc::now().to_rfc3339(),
        "last_cycle_stats": stats,
    })
    .to_string();
    conn.execute(
        "INSERT INTO runtime_state (key, value_json)
         VALUES ('last_cycle', ?1)
         ON CONFLICT (key) DO UPDATE SET
            value_json = excluded.value_json,
            updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        [payload],
    )?;
    Ok(())
}

fn should_route_to_grounded_solver(item: &SolveItem, domain: &str) -> bool {
    let expression = item.expression.trim();
    if expression.is_empty() {
        return false;
    }
    if matches!(domain, "code" | "technology") {
        return true;
    }
    let source_kind = item.source_kind.as_deref().unwrap_or("");
    if matches!(
        source_kind,
        "grounded_review" | "uncertainty_reduction" | "contradiction_probe"
    ) {
        return true;
    }
    if source_kind == "transfer_probe" && looks_natural_language_prompt(expression) {
        return true;
    }
    !symbolic_solver_domain(domain) && looks_natural_language_prompt(expression)
}

fn grounded_route_confident(
    source_kind: &str,
    prompt_intent: GroundedPromptIntent,
    top_score: f64,
    same_domain_hits: usize,
    grounded_hits: usize,
    cross_representation_hits: usize,
    latent_support: usize,
    structured_fact_count: usize,
    evidence: &GroundedEvidence,
) -> bool {
    let local_structured_support = evidence.strong_fact_matches >= 2
        || evidence.strong_inferred_fact_matches >= 1
        || evidence.causal_link_matches >= 1
        || evidence.procedural_fact_matches >= 1
        || evidence.semantic_causal_matches >= 1
        || evidence.semantic_procedural_matches >= 1;
    let lexical_evidence = evidence.strong_fact_matches >= 1
        || evidence.strong_inferred_fact_matches >= 1
        || evidence.fact_matches >= 2
        || evidence.inferred_fact_matches >= 1
        || evidence.semantic_text_matches >= 1
        || evidence.latent_keyword_overlap >= 2
        || (evidence.fact_matches >= 1 && evidence.latent_keyword_overlap >= 1)
        || (evidence.inferred_fact_matches >= 1 && evidence.latent_keyword_overlap >= 1)
        || (evidence.semantic_text_matches >= 1 && evidence.latent_keyword_overlap >= 1);
    let semantic_evidence = evidence.query_terms >= 2
        && (same_domain_hits >= 1 || local_structured_support)
        && lexical_evidence
        && (top_score >= 0.28
            || grounded_hits >= 2
            || latent_support >= 1
            || structured_fact_count >= 3);
    if source_kind == "transfer_probe" {
        return semantic_evidence
            && (cross_representation_hits >= 1 || top_score >= 0.48)
            && (evidence.fact_matches >= 1 || evidence.latent_keyword_overlap >= 1);
    }
    match prompt_intent {
        GroundedPromptIntent::Relation => semantic_evidence,
        GroundedPromptIntent::Generic => semantic_evidence,
        GroundedPromptIntent::Causal => {
            semantic_evidence
                && (evidence.causal_fact_matches >= 1
                    || evidence.causal_link_matches >= 1
                    || evidence.semantic_causal_matches >= 1)
        }
        GroundedPromptIntent::Procedural => {
            semantic_evidence
                && (evidence.procedural_fact_matches >= 1
                    || evidence.latent_procedural_matches >= 1
                    || evidence.semantic_procedural_matches >= 1)
        }
        GroundedPromptIntent::ConcreteCase => {
            semantic_evidence
                && evidence.inferred_fact_matches + evidence.fact_matches >= 1
                && (latent_support >= 1 || cross_representation_hits >= 1)
        }
    }
}

fn grounded_prompt_intent(query: &str) -> GroundedPromptIntent {
    let lower = query.to_ascii_lowercase();
    if lower.starts_with("grounded relation check:") {
        GroundedPromptIntent::Relation
    } else if lower.starts_with("grounded causal check:") {
        GroundedPromptIntent::Causal
    } else if lower.starts_with("grounded procedure check:") {
        GroundedPromptIntent::Procedural
    } else if lower.starts_with("grounded concrete-case check:") {
        GroundedPromptIntent::ConcreteCase
    } else if [
        "first ",
        " then ",
        " next ",
        " finally ",
        "step",
        "procedure",
        "workflow",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        GroundedPromptIntent::Procedural
    } else if [
        "real-world case",
        "concrete case",
        "implementation pattern",
        "apply this",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        GroundedPromptIntent::ConcreteCase
    } else if [
        "because",
        "cause ",
        "causes",
        "leads to",
        "results in",
        "why ",
        "mechanism",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        GroundedPromptIntent::Causal
    } else if [
        "relationship",
        "constrain",
        "compare ",
        "same physical state",
        "equivalent",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        GroundedPromptIntent::Relation
    } else {
        GroundedPromptIntent::Generic
    }
}

fn grounded_prompt_intent_label(intent: GroundedPromptIntent) -> &'static str {
    match intent {
        GroundedPromptIntent::Relation => "relation",
        GroundedPromptIntent::Generic => "generic",
        GroundedPromptIntent::Causal => "causal",
        GroundedPromptIntent::Procedural => "procedural",
        GroundedPromptIntent::ConcreteCase => "concrete_case",
    }
}

fn grounded_answer_kind_label(kind: GroundedAnswerKind) -> &'static str {
    match kind {
        GroundedAnswerKind::Relation => "relation",
        GroundedAnswerKind::Causal => "causal",
        GroundedAnswerKind::Procedural => "procedural",
        GroundedAnswerKind::ConcreteCase => "concrete_case",
    }
}

fn grounded_failure_kind_label(kind: GroundedFailureKind) -> &'static str {
    match kind {
        GroundedFailureKind::SemanticallyEmpty => "semantically_empty",
        GroundedFailureKind::NoEvidence => "no_evidence",
        GroundedFailureKind::NoCandidate => "no_candidate",
        GroundedFailureKind::VerifierMismatch => "verifier_mismatch",
        GroundedFailureKind::RouteRejected => "route_rejected",
    }
}

fn grounded_answer_payload_value(answer: &GroundedAnswer) -> serde_json::Value {
    json!({
        "text": answer.text,
        "kind": grounded_answer_kind_label(answer.kind),
        "source": answer.source,
        "coverage": answer.coverage,
        "evidence_terms": answer.evidence_terms,
        "evidence_score": answer.evidence_score,
        "support_count": answer.support_count,
        "composed": answer.composed,
        "structural_causal": answer.structural_causal,
        "structural_procedural": answer.structural_procedural,
        "procedural_step_count": answer.procedural_step_count,
        "verified": answer.verified,
    })
}

fn grounded_abstraction_candidates(
    item: &SolveItem,
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    answer: Option<&GroundedAnswer>,
) -> Vec<ProposedAbstraction> {
    let Some(answer) = answer else {
        return Vec::new();
    };
    let (kind, representation_family, description) = match answer.kind {
        GroundedAnswerKind::Relation => (
            AbstractionKind::RelationFrame,
            "grounded",
            "verified grounded relation",
        ),
        GroundedAnswerKind::Causal => (
            AbstractionKind::CausalSchema,
            "causal",
            "verified grounded causal schema",
        ),
        GroundedAnswerKind::Procedural => (
            AbstractionKind::ProcedureSchema,
            "procedural",
            "verified grounded procedure schema",
        ),
        GroundedAnswerKind::ConcreteCase => (
            AbstractionKind::ConceptSchema,
            "textual",
            "verified grounded concept schema",
        ),
    };
    let structural_role = match kind {
        AbstractionKind::RelationFrame => "relation",
        AbstractionKind::CausalSchema => "causal",
        AbstractionKind::ProcedureSchema => "procedure",
        AbstractionKind::ConceptSchema => "concept",
        AbstractionKind::RewriteRule => "rewrite_rule",
    };
    let evidence = AbstractionEvidence {
        abstraction_id: String::new(),
        evidence_kind: "grounded_answer".into(),
        domain: domain.to_string(),
        episode_uuid: None,
        task_key: Some(item.expression.clone()),
        artifact_key: item.artifact_key.clone(),
        support_weight: answer.evidence_score,
        metadata: json!({
            "prompt_intent": grounded_prompt_intent_label(prompt_intent),
            "answer": grounded_answer_payload_value(answer),
            "source_kind": item.source_kind.clone(),
            "suite_name": item.suite_name.clone(),
            "heldout": item.heldout,
        }),
    };
    vec![ProposedAbstraction {
        kind,
        origin: AbstractionOrigin::GroundedSolver,
        canonical_form: format!(
            "{}::{}",
            grounded_answer_kind_label(answer.kind),
            answer.text.to_lowercase()
        ),
        description: format!("{description}: {}", item.expression),
        domain: domain.to_string(),
        representation_family: representation_family.into(),
        structural_role: Some(structural_role.to_string()),
        prerequisites: Vec::new(),
        invariants: vec![grounded_prompt_intent_label(prompt_intent).to_string()],
        evidence: vec![evidence],
        payload: json!({
            "query": item.expression.clone(),
            "answer": grounded_answer_payload_value(answer),
            "source_kind": item.source_kind.clone(),
            "suite_name": item.suite_name.clone(),
            "structural_role": structural_role,
        }),
    }]
}

fn semantic_match_payload_value(hit: &crate::embeddings::SemanticMatch) -> serde_json::Value {
    json!({
        "id": hit.id,
        "domain": hit.domain,
        "representation_family": hit.representation_family,
        "snippet": hit.snippet,
        "score": hit.score,
        "transfer_value": hit.transfer_value,
    })
}

fn latent_match_payload_value(proto: &crate::latent_memory::LatentPrototype) -> serde_json::Value {
    json!({
        "domain": proto.domain,
        "representation_family": proto.representation_family,
        "support": proto.support,
        "transfer_value": proto.transfer_value,
        "keywords": proto.keywords,
    })
}

fn grounded_evidence(
    query: &str,
    facts: &[Fact],
    inferred_facts: &[crate::fact_inference::InferredFact],
    causal_links: &[CausalLink],
    latent_hits: &[crate::latent_memory::LatentPrototype],
    semantic_hits: &[crate::embeddings::SemanticMatch],
) -> GroundedEvidence {
    let query_terms = grounded_query_terms(query);
    if query_terms.is_empty() {
        return GroundedEvidence::default();
    }

    let mut evidence = GroundedEvidence {
        query_terms: query_terms.len(),
        ..GroundedEvidence::default()
    };

    for fact in facts {
        let overlap = overlap_count(
            &query_terms,
            &fact_text_terms(&format!(
                "{} {} {}",
                fact.subject, fact.predicate, fact.value
            )),
        );
        if overlap >= 1 {
            evidence.fact_matches += 1;
        }
        if overlap >= 2 {
            evidence.strong_fact_matches += 1;
        }
        if overlap >= 1 && looks_causal_text(&format!("{} {}", fact.predicate, fact.value)) {
            evidence.causal_fact_matches += 1;
        }
        if overlap >= 1 && looks_procedural_text(&format!("{} {}", fact.predicate, fact.value)) {
            evidence.procedural_fact_matches += 1;
        }
    }

    for fact in inferred_facts {
        let overlap = overlap_count(
            &query_terms,
            &fact_text_terms(&inferred_fact_statement(fact)),
        );
        if overlap >= 1 {
            evidence.inferred_fact_matches += 1;
        }
        if overlap >= 2 || fact.confidence >= 0.72 {
            evidence.strong_inferred_fact_matches += 1;
        }
        if overlap >= 1 && looks_causal_text(&format!("{} {}", fact.predicate, fact.value)) {
            evidence.causal_fact_matches += 1;
        }
        if overlap >= 1 && looks_procedural_text(&format!("{} {}", fact.predicate, fact.value)) {
            evidence.procedural_fact_matches += 1;
        }
    }

    for link in causal_links {
        let overlap = overlap_count(
            &query_terms,
            &fact_text_terms(&format!(
                "{} {} {}",
                link.cause, link.effect, link.mechanism
            )),
        );
        if overlap >= 1 {
            evidence.causal_link_matches += 1;
        }
    }

    for proto in latent_hits {
        let overlap = overlap_count(
            &query_terms,
            &proto.keywords.iter().cloned().collect::<BTreeSet<_>>(),
        );
        evidence.latent_keyword_overlap = evidence.latent_keyword_overlap.max(overlap);
        if overlap >= 1 && proto.representation_family == "procedural" {
            evidence.latent_procedural_matches += 1;
        }
    }

    for hit in semantic_hits {
        let terms = fact_text_terms(&hit.snippet);
        let overlap = overlap_count(&query_terms, &terms);
        if overlap >= 1 {
            evidence.semantic_text_matches += 1;
        }
        if overlap >= 1
            && (hit.representation_family == "causal" || looks_causal_text(&hit.snippet))
        {
            evidence.semantic_causal_matches += 1;
        }
        if overlap >= 1
            && (hit.representation_family == "procedural" || looks_procedural_text(&hit.snippet))
        {
            evidence.semantic_procedural_matches += 1;
        }
    }

    evidence
}

fn extract_grounded_answer(
    query: &str,
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    facts: &[Fact],
    inferred_facts: &[crate::fact_inference::InferredFact],
    causal_links: &[CausalLink],
    latent_hits: &[crate::latent_memory::LatentPrototype],
    semantic_hits: &[crate::embeddings::SemanticMatch],
) -> GroundedAnswerSelection {
    let query_terms = grounded_query_terms(query);
    if query_terms.is_empty() {
        return GroundedAnswerSelection::default();
    }

    let mut candidates = Vec::new();
    candidates.extend(extract_answers_from_semantic_hits(
        domain,
        prompt_intent,
        &query_terms,
        semantic_hits,
    ));
    candidates.extend(extract_answers_from_causal_links(
        domain,
        prompt_intent,
        &query_terms,
        causal_links,
    ));
    candidates.extend(extract_answers_from_facts(
        domain,
        prompt_intent,
        &query_terms,
        facts,
    ));
    candidates.extend(extract_answers_from_inferred_facts(
        domain,
        prompt_intent,
        &query_terms,
        inferred_facts,
    ));
    candidates.extend(extract_answers_from_latent_memory(
        domain,
        prompt_intent,
        &query_terms,
        latent_hits,
    ));

    for candidate in &mut candidates {
        candidate.verified = verify_grounded_answer(prompt_intent, &query_terms, candidate);
    }
    let mut composed_candidates = 0usize;
    if !candidates.iter().any(|candidate| candidate.verified) {
        let mut composed =
            compose_grounded_answers(domain, prompt_intent, &query_terms, &candidates);
        for candidate in &mut composed {
            candidate.verified = verify_grounded_answer(prompt_intent, &query_terms, candidate);
        }
        composed_candidates = composed.len();
        candidates.extend(composed);
    }
    let verified_count = candidates
        .iter()
        .filter(|candidate| candidate.verified)
        .count();

    candidates.sort_by(|a, b| {
        b.verified
            .cmp(&a.verified)
            .then_with(|| {
                intent_match_rank(prompt_intent, b.kind)
                    .cmp(&intent_match_rank(prompt_intent, a.kind))
            })
            .then_with(|| b.coverage.cmp(&a.coverage))
            .then_with(|| b.evidence_score.total_cmp(&a.evidence_score))
            .then_with(|| b.support_count.cmp(&a.support_count))
            .then_with(|| a.text.cmp(&b.text))
    });
    let candidate_count = candidates.len();

    GroundedAnswerSelection {
        best: candidates.into_iter().next(),
        candidate_count,
        verified_count,
        composed_candidates,
    }
}

fn extract_answers_from_semantic_hits(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    semantic_hits: &[crate::embeddings::SemanticMatch],
) -> Vec<GroundedAnswer> {
    let mut out = Vec::new();
    for hit in semantic_hits {
        let snippet = hit.snippet.trim();
        if snippet.is_empty() {
            continue;
        }
        let terms = fact_text_terms(snippet);
        let coverage = overlap_count(query_terms, &terms);
        if coverage == 0 {
            continue;
        }
        let kind = grounded_kind_for_text(prompt_intent, &hit.representation_family, snippet);
        let rendered = render_grounded_answer_text(domain, kind, snippet, &terms);
        let evidence_score = coverage as f64
            + hit.score
            + hit.learning_value.min(1.0) * 0.4
            + hit.transfer_value.min(1.0) * 0.35
            + hit.prototype_score.min(1.0) * 0.2;
        out.push(GroundedAnswer {
            text: rendered,
            kind,
            source: format!("semantic::{}", hit.id),
            coverage,
            evidence_terms: overlap_terms(query_terms, &terms),
            evidence_score,
            support_count: 1,
            composed: false,
            structural_causal: kind == GroundedAnswerKind::Causal
                || hit.representation_family == "causal"
                || looks_causal_text(snippet),
            structural_procedural: kind == GroundedAnswerKind::Procedural
                || hit.representation_family == "procedural"
                || looks_procedural_text(snippet),
            procedural_step_count: procedural_step_count(snippet, &terms),
            verified: false,
        });
    }
    out
}

fn extract_answers_from_inferred_facts(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    inferred_facts: &[crate::fact_inference::InferredFact],
) -> Vec<GroundedAnswer> {
    let mut out = Vec::new();
    for fact in inferred_facts {
        let text = inferred_fact_statement(fact);
        let terms = fact_text_terms(&text);
        let coverage = overlap_count(query_terms, &terms);
        if coverage == 0 {
            continue;
        }
        let kind = grounded_kind_for_text(prompt_intent, "grounded", &text);
        let answer_text = render_grounded_answer_text(domain, kind, &text, &terms);
        out.push(GroundedAnswer {
            text: answer_text,
            kind,
            source: format!(
                "inferred::{}::{}::{}",
                fact.subject, fact.predicate, fact.value
            ),
            coverage,
            evidence_terms: overlap_terms(query_terms, &terms),
            evidence_score: coverage as f64
                + fact.confidence.clamp(0.0, 1.0) * 0.9
                + (fact.trace.premises.len().min(3) as f64) * 0.25,
            support_count: fact.trace.premises.len().max(1),
            composed: false,
            structural_causal: looks_causal_text(&text),
            structural_procedural: looks_procedural_text(&text),
            procedural_step_count: procedural_step_count(&text, &terms),
            verified: false,
        });
    }
    out
}

fn compose_grounded_answers(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    candidates: &[GroundedAnswer],
) -> Vec<GroundedAnswer> {
    if candidates.len() < 2 {
        return Vec::new();
    }
    let mut ranked = candidates.to_vec();
    ranked.sort_by(|a, b| {
        intent_match_rank(prompt_intent, b.kind)
            .cmp(&intent_match_rank(prompt_intent, a.kind))
            .then_with(|| b.coverage.cmp(&a.coverage))
            .then_with(|| b.evidence_score.total_cmp(&a.evidence_score))
    });
    let mut out = Vec::new();
    for i in 0..ranked.len().min(3) {
        for j in (i + 1)..ranked.len().min(4) {
            let left = &ranked[i];
            let right = &ranked[j];
            if left.source == right.source {
                continue;
            }
            let text = compose_grounded_answer_text(domain, prompt_intent, left, right);
            let answer_terms = fact_text_terms(&text);
            let evidence_terms = overlap_terms(query_terms, &answer_terms);
            if evidence_terms.is_empty() {
                continue;
            }
            let coverage = overlap_count(query_terms, &answer_terms);
            let kind = composed_kind_for_intent(prompt_intent, left.kind, right.kind);
            out.push(GroundedAnswer {
                text,
                kind,
                source: format!("composed::{}|{}", left.source, right.source),
                coverage,
                evidence_terms,
                evidence_score: left.evidence_score + right.evidence_score + 0.35,
                support_count: left.support_count + right.support_count,
                composed: true,
                structural_causal: left.structural_causal || right.structural_causal,
                structural_procedural: left.structural_procedural || right.structural_procedural,
                procedural_step_count: left.procedural_step_count.max(right.procedural_step_count),
                verified: false,
            });
        }
    }
    out
}

fn extract_answers_from_facts(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    facts: &[Fact],
) -> Vec<GroundedAnswer> {
    let mut out = Vec::new();
    for fact in facts {
        let text = fact_statement(fact);
        let terms = fact_text_terms(&text);
        let coverage = overlap_count(query_terms, &terms);
        if coverage == 0 {
            continue;
        }
        let kind = grounded_kind_for_text(prompt_intent, "grounded", &text);
        let answer_text = render_grounded_answer_text(domain, kind, &text, &terms);
        let evidence_terms = overlap_terms(query_terms, &terms);
        let evidence_score = coverage as f64
            + fact.confidence.clamp(0.0, 1.0) * 0.8
            + (fact.evidence_for.max(0) as f64 / 4.0).min(1.0) * 0.6
            - (fact.evidence_against.max(0) as f64 / 4.0).min(0.5);
        out.push(GroundedAnswer {
            text: answer_text,
            kind,
            source: format!(
                "fact::{}::{}::{}",
                fact.domain, fact.subject, fact.predicate
            ),
            coverage,
            evidence_terms,
            evidence_score,
            support_count: fact.evidence_for.max(1) as usize,
            composed: false,
            structural_causal: looks_causal_text(&text),
            structural_procedural: looks_procedural_text(&text),
            procedural_step_count: procedural_step_count(&text, &terms),
            verified: false,
        });
    }
    out
}

fn extract_answers_from_causal_links(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    causal_links: &[CausalLink],
) -> Vec<GroundedAnswer> {
    let mut out = Vec::new();
    for link in causal_links {
        let text = causal_link_statement(link);
        if text.is_empty() {
            continue;
        }
        let terms = fact_text_terms(&text);
        let coverage = overlap_count(query_terms, &terms);
        if coverage == 0 {
            continue;
        }
        let kind = if prompt_intent == GroundedPromptIntent::ConcreteCase {
            GroundedAnswerKind::ConcreteCase
        } else {
            GroundedAnswerKind::Causal
        };
        let answer_text = match kind {
            GroundedAnswerKind::ConcreteCase => format!("In {domain}, {text}."),
            _ => text,
        };
        let evidence_terms = overlap_terms(query_terms, &terms);
        let evidence_score = coverage as f64
            + link.confidence.clamp(0.0, 1.0) * 0.9
            + (link.evidence_count.max(0) as f64 / 4.0).min(1.0) * 0.8;
        out.push(GroundedAnswer {
            text: answer_text,
            kind,
            source: format!("causal::{}::{}::{}", link.domain, link.cause, link.effect),
            coverage,
            evidence_terms,
            evidence_score,
            support_count: link.evidence_count.max(1) as usize,
            composed: false,
            structural_causal: true,
            structural_procedural: false,
            procedural_step_count: 0,
            verified: false,
        });
    }
    out
}

fn extract_answers_from_latent_memory(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    latent_hits: &[crate::latent_memory::LatentPrototype],
) -> Vec<GroundedAnswer> {
    let mut out = Vec::new();
    for proto in latent_hits {
        let terms: BTreeSet<String> = proto.keywords.iter().cloned().collect();
        let coverage = overlap_count(query_terms, &terms);
        if coverage == 0 {
            continue;
        }
        let joined = proto.keywords.join(" ");
        let kind = grounded_kind_for_text(prompt_intent, &proto.representation_family, &joined);
        let text = render_grounded_answer_text(domain, kind, &joined, &terms);
        let evidence_score = coverage as f64
            + (proto.support.min(12) as f64 / 12.0)
            + proto.learning_value.min(1.0) * 0.6
            + proto.transfer_value.min(1.0) * 0.5;
        out.push(GroundedAnswer {
            text,
            kind,
            source: format!("latent::{}::{}", proto.domain, proto.representation_family),
            coverage,
            evidence_terms: overlap_terms(query_terms, &terms),
            evidence_score,
            support_count: proto.support.max(1),
            composed: false,
            structural_causal: proto.representation_family == "causal"
                || looks_causal_text(&joined),
            structural_procedural: proto.representation_family == "procedural"
                || looks_procedural_text(&joined),
            procedural_step_count: procedural_step_count(&joined, &terms),
            verified: false,
        });
    }
    out
}

fn verify_grounded_answer(
    prompt_intent: GroundedPromptIntent,
    query_terms: &BTreeSet<String>,
    answer: &GroundedAnswer,
) -> bool {
    let answer_terms = fact_text_terms(&answer.text);
    let answer_coverage = overlap_count(query_terms, &answer_terms);
    let strong_support = answer.evidence_score >= 2.2 || answer.support_count >= 2;
    let explicit_overlap = answer.evidence_terms.len();

    match prompt_intent {
        GroundedPromptIntent::Relation => {
            matches!(
                answer.kind,
                GroundedAnswerKind::Relation
                    | GroundedAnswerKind::Causal
                    | GroundedAnswerKind::ConcreteCase
            ) && answer_coverage >= 2
                && explicit_overlap >= 2
                && answer.evidence_score >= 2.0
                && strong_support
        }
        GroundedPromptIntent::Generic => {
            answer_coverage >= 2
                && explicit_overlap >= 1
                && answer.evidence_score >= 2.0
                && strong_support
        }
        GroundedPromptIntent::Causal => {
            matches!(
                answer.kind,
                GroundedAnswerKind::Causal | GroundedAnswerKind::ConcreteCase
            ) && answer_coverage >= 2
                && explicit_overlap >= 2
                && answer.evidence_score >= 2.1
                && strong_support
                && (answer.structural_causal
                    || ["because", "leads to", "causes", "results in"]
                        .iter()
                        .any(|needle| answer.text.to_ascii_lowercase().contains(needle)))
        }
        GroundedPromptIntent::Procedural => {
            answer.kind == GroundedAnswerKind::Procedural
                && answer_coverage >= 1
                && explicit_overlap >= 1
                && answer.evidence_score >= 1.8
                && ((answer.structural_procedural && answer.procedural_step_count >= 2)
                    || answer.text.contains("->")
                    || ["first", "then", "next", "finally"]
                        .iter()
                        .any(|needle| answer.text.to_ascii_lowercase().contains(needle)))
        }
        GroundedPromptIntent::ConcreteCase => {
            answer.kind == GroundedAnswerKind::ConcreteCase
                && answer_coverage >= 1
                && explicit_overlap >= 1
                && answer.evidence_score >= 1.9
                && answer.text.starts_with("In ")
        }
    }
}

fn intent_match_rank(intent: GroundedPromptIntent, kind: GroundedAnswerKind) -> u8 {
    match (intent, kind) {
        (GroundedPromptIntent::Relation, GroundedAnswerKind::Relation) => 4,
        (GroundedPromptIntent::Causal, GroundedAnswerKind::Causal) => 4,
        (GroundedPromptIntent::Procedural, GroundedAnswerKind::Procedural) => 4,
        (GroundedPromptIntent::ConcreteCase, GroundedAnswerKind::ConcreteCase) => 4,
        (GroundedPromptIntent::Generic, GroundedAnswerKind::Relation) => 4,
        (GroundedPromptIntent::Relation, GroundedAnswerKind::ConcreteCase) => 3,
        (GroundedPromptIntent::Relation, GroundedAnswerKind::Causal) => 3,
        (GroundedPromptIntent::Generic, GroundedAnswerKind::Causal) => 3,
        (GroundedPromptIntent::Generic, GroundedAnswerKind::ConcreteCase) => 3,
        (GroundedPromptIntent::Causal, GroundedAnswerKind::ConcreteCase) => 3,
        (GroundedPromptIntent::ConcreteCase, GroundedAnswerKind::Causal) => 3,
        _ => 1,
    }
}

fn fact_statement(fact: &Fact) -> String {
    let value = fact.value.trim();
    if value.is_empty() {
        format!("{} {}", fact.subject.trim(), fact.predicate.trim())
    } else {
        format!(
            "{} {} {}",
            fact.subject.trim(),
            fact.predicate.trim(),
            value
        )
    }
}

fn inferred_fact_statement(fact: &crate::fact_inference::InferredFact) -> String {
    let value = fact.value.trim();
    if value.is_empty() {
        format!("{} {}", fact.subject.trim(), fact.predicate.trim())
    } else {
        format!(
            "{} {} {}",
            fact.subject.trim(),
            fact.predicate.trim(),
            value
        )
    }
}

fn causal_link_statement(link: &CausalLink) -> String {
    let Some((cause, effect, mechanism)) =
        compact_causal_summary(&link.cause, &link.effect, &link.mechanism)
    else {
        return String::new();
    };
    if mechanism.is_empty() {
        format!("{cause} leads to {effect}")
    } else {
        format!("{cause} leads to {effect} because {mechanism}")
    }
}

fn procedural_statement(domain: &str, keywords: &[String]) -> String {
    let steps: Vec<_> = keywords
        .iter()
        .filter(|kw| kw.len() >= 4)
        .take(4)
        .cloned()
        .collect();
    match steps.len() {
        n if n >= 2 => format!("In {domain}, follow {}.", steps.join(" -> ")),
        1 => format!(
            "In {domain}, follow observe -> {} -> verify invariant.",
            steps[0]
        ),
        _ => format!("In {domain}, follow observe -> adjust -> verify invariant."),
    }
}

fn procedural_step_count(text: &str, terms: &BTreeSet<String>) -> usize {
    if text.contains("->") {
        return text
            .split("->")
            .map(|step| step.trim())
            .filter(|step| !step.is_empty())
            .count();
    }
    let lower = text.to_ascii_lowercase();
    let marker_count = ["first", "then", "next", "finally"]
        .iter()
        .filter(|marker| lower.contains(**marker))
        .count();
    if marker_count > 0 {
        return marker_count + 1;
    }
    terms
        .iter()
        .filter(|term| term.len() >= 4)
        .take(4)
        .count()
        .max(1)
}

fn grounded_kind_for_text(
    prompt_intent: GroundedPromptIntent,
    representation_family: &str,
    text: &str,
) -> GroundedAnswerKind {
    if prompt_intent == GroundedPromptIntent::Procedural
        || representation_family == "procedural"
        || looks_procedural_text(text)
    {
        GroundedAnswerKind::Procedural
    } else if prompt_intent == GroundedPromptIntent::ConcreteCase {
        GroundedAnswerKind::ConcreteCase
    } else if prompt_intent == GroundedPromptIntent::Causal
        || representation_family == "causal"
        || looks_causal_text(text)
    {
        GroundedAnswerKind::Causal
    } else {
        GroundedAnswerKind::Relation
    }
}

fn render_grounded_answer_text(
    domain: &str,
    kind: GroundedAnswerKind,
    text: &str,
    terms: &BTreeSet<String>,
) -> String {
    match kind {
        GroundedAnswerKind::Procedural => {
            let keywords = ordered_keywords_from_terms(terms, 4);
            procedural_statement(domain, &keywords)
        }
        GroundedAnswerKind::Causal => causal_text_from_text(domain, text, terms),
        GroundedAnswerKind::ConcreteCase => format!("In {domain}, {}.", ensure_sentence(text)),
        GroundedAnswerKind::Relation => format!("In {domain}, {}.", ensure_sentence(text)),
    }
}

fn compose_grounded_answer_text(
    domain: &str,
    prompt_intent: GroundedPromptIntent,
    left: &GroundedAnswer,
    right: &GroundedAnswer,
) -> String {
    match prompt_intent {
        GroundedPromptIntent::Procedural => {
            let mut terms = fact_text_terms(&left.text);
            terms.extend(fact_text_terms(&right.text));
            let keywords = ordered_keywords_from_terms(&terms, 4);
            procedural_statement(domain, &keywords)
        }
        GroundedPromptIntent::Causal => format!(
            "{} Supporting evidence: {}.",
            ensure_sentence(&left.text),
            ensure_sentence(&right.text)
        ),
        GroundedPromptIntent::ConcreteCase => format!(
            "In {domain}, {} Supporting evidence: {}.",
            ensure_sentence(&left.text),
            ensure_sentence(&right.text)
        ),
        GroundedPromptIntent::Relation | GroundedPromptIntent::Generic => format!(
            "In {domain}, {} Related evidence: {}.",
            ensure_sentence(&left.text),
            ensure_sentence(&right.text)
        ),
    }
}

fn composed_kind_for_intent(
    prompt_intent: GroundedPromptIntent,
    left: GroundedAnswerKind,
    right: GroundedAnswerKind,
) -> GroundedAnswerKind {
    match prompt_intent {
        GroundedPromptIntent::Procedural => GroundedAnswerKind::Procedural,
        GroundedPromptIntent::Causal => GroundedAnswerKind::Causal,
        GroundedPromptIntent::ConcreteCase => GroundedAnswerKind::ConcreteCase,
        GroundedPromptIntent::Relation | GroundedPromptIntent::Generic => {
            if matches!(left, GroundedAnswerKind::Causal)
                || matches!(right, GroundedAnswerKind::Causal)
            {
                GroundedAnswerKind::Causal
            } else if matches!(left, GroundedAnswerKind::ConcreteCase)
                || matches!(right, GroundedAnswerKind::ConcreteCase)
            {
                GroundedAnswerKind::ConcreteCase
            } else {
                GroundedAnswerKind::Relation
            }
        }
    }
}

fn ordered_keywords_from_terms(terms: &BTreeSet<String>, limit: usize) -> Vec<String> {
    terms.iter().take(limit).cloned().collect()
}

fn causal_text_from_text(domain: &str, text: &str, terms: &BTreeSet<String>) -> String {
    let clean = ensure_sentence(text);
    let lower = clean.to_ascii_lowercase();
    if ["because", "leads to", "causes", "results in"]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        return format!("In {domain}, {clean}.");
    }
    let keywords = ordered_keywords_from_terms(terms, 3);
    match keywords.as_slice() {
        [cause, effect, mechanism] => format!(
            "In {domain}, {cause} leads to {effect} because {mechanism} provides the mechanism."
        ),
        [cause, effect] => {
            format!("In {domain}, {cause} leads to {effect} because the evidence links them.")
        }
        [cause] => format!(
            "In {domain}, {cause} leads to a linked effect because the evidence indicates a mechanism."
        ),
        _ => format!(
            "In {domain}, {clean} leads to an observed effect because the retrieved evidence connects the mechanism."
        ),
    }
}

fn semantic_to_answer_conversion(
    answer: Option<&GroundedAnswer>,
    semantic_hits: &[crate::embeddings::SemanticMatch],
) -> f64 {
    if semantic_hits.is_empty() {
        return 0.0;
    }
    let Some(answer) = answer else {
        return 0.0;
    };
    if answer.source.starts_with("semantic::") || answer.source.contains("|semantic::") {
        1.0
    } else if answer.composed {
        0.5
    } else {
        0.0
    }
}

fn ensure_sentence(text: &str) -> String {
    let trimmed = text.trim().trim_end_matches('.');
    trimmed.to_string()
}

fn grounded_query_terms(query: &str) -> BTreeSet<String> {
    const STOPWORDS: &[&str] = &[
        "about",
        "apply",
        "because",
        "case",
        "compare",
        "concrete",
        "core",
        "describe",
        "evidence",
        "explain",
        "expresses",
        "give",
        "identify",
        "implementation",
        "matters",
        "pattern",
        "real",
        "relationship",
        "same",
        "symbolically",
        "this",
        "using",
        "what",
        "where",
        "with",
        "words",
        "world",
    ];

    strip_grounded_prompt_prefix(query)
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 4 && !STOPWORDS.contains(token))
        .map(|token| token.to_string())
        .collect()
}

fn fact_text_terms(text: &str) -> BTreeSet<String> {
    text.to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 4)
        .map(|token| token.to_string())
        .collect()
}

fn overlap_count(left: &BTreeSet<String>, right: &BTreeSet<String>) -> usize {
    left.iter().filter(|token| right.contains(*token)).count()
}

fn overlap_terms(left: &BTreeSet<String>, right: &BTreeSet<String>) -> Vec<String> {
    left.iter()
        .filter(|token| right.contains(*token))
        .cloned()
        .collect()
}

fn strip_grounded_prompt_prefix(query: &str) -> &str {
    let trimmed = query.trim();
    for prefix in [
        "Grounded relation check:",
        "Grounded causal check:",
        "Grounded procedure check:",
        "Grounded concrete-case check:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            return rest.trim();
        }
    }
    trimmed
}

fn looks_causal_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "affect",
        "because",
        "cause",
        "changes",
        "constrain",
        "controls",
        "depends",
        "drives",
        "influences",
        "leads",
        "limits",
        "prevents",
        "produces",
        "results",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn looks_procedural_text(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    [
        "first",
        "next",
        "step",
        "then",
        "finally",
        "procedure",
        "workflow",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn grounded_transfer_outcome(
    item: &SolveItem,
    domain: &str,
    query_family: &str,
    top_score: f64,
) -> Option<serde_json::Value> {
    let context = transfer_context_from_solve_item(item, domain)?;
    Some(json!({
        "source_domain": context.source_domain,
        "target_domain": context.target_domain,
        "status": "linked",
        "proposed_transform": context.proposed_transform,
        "verified": false,
        "evaluation_type": if item.heldout { "heldout" } else { "runtime" },
        "source_representation": context
            .source_representation
            .unwrap_or_else(|| query_family.to_string()),
        "semantic_support_score": top_score,
    }))
}

fn linked_generalization_ids(item: &SolveItem) -> (Option<String>, Option<String>) {
    let metadata = item.task_context.as_ref();
    (
        metadata
            .and_then(|value| value.get("abstraction_id"))
            .and_then(Value::as_str)
            .map(str::to_string),
        metadata
            .and_then(|value| value.get("transfer_opportunity_id"))
            .and_then(Value::as_str)
            .map(str::to_string),
    )
}

fn prediction_seed(
    domain: &str,
    item: &SolveItem,
    predicted_transform: Option<String>,
    predicted_mechanism: Option<String>,
    abstraction_id: Option<String>,
    transfer_opportunity_id: Option<String>,
    expected_evidence: Vec<String>,
) -> PredictionLedgerSeed {
    let mut hasher = DefaultHasher::new();
    domain.hash(&mut hasher);
    item.expression.hash(&mut hasher);
    item.source_kind.hash(&mut hasher);
    let expression_hash = hasher.finish();
    PredictionLedgerSeed {
        id: format!(
            "prediction::{domain}::{:016x}::{}",
            expression_hash,
            Utc::now().timestamp_micros()
        ),
        domain: domain.to_string(),
        source_kind: item.source_kind.clone().unwrap_or_else(|| "unknown".into()),
        expression: item.expression.clone(),
        predicted_transform,
        predicted_mechanism,
        expected_evidence,
        abstraction_id,
        transfer_opportunity_id,
    }
}

fn record_prediction_start(db: &Db, seed: &PredictionLedgerSeed) -> Result<()> {
    GeneralizationEngine::new(db).record_prediction(&PredictionLedgerEntry {
        id: seed.id.clone(),
        domain: seed.domain.clone(),
        source_kind: seed.source_kind.clone(),
        expression: seed.expression.clone(),
        predicted_answer: None,
        predicted_transform: seed.predicted_transform.clone(),
        predicted_mechanism: seed.predicted_mechanism.clone(),
        expected_evidence: seed.expected_evidence.clone(),
        actual_answer: None,
        actual_transform: None,
        actual_mechanism: None,
        observed_evidence: Vec::new(),
        solved: false,
        surprise: 0.0,
        abstraction_id: seed.abstraction_id.clone(),
        transfer_opportunity_id: seed.transfer_opportunity_id.clone(),
        created_at: Utc::now().to_rfc3339(),
    })
}

fn record_prediction_finish(
    db: &Db,
    seed: &PredictionLedgerSeed,
    solved: bool,
    actual_answer: Option<String>,
    actual_transform: Option<String>,
    actual_mechanism: Option<String>,
    observed_evidence: Vec<String>,
    surprise: f64,
) -> Result<()> {
    GeneralizationEngine::new(db).record_prediction(&PredictionLedgerEntry {
        id: seed.id.clone(),
        domain: seed.domain.clone(),
        source_kind: seed.source_kind.clone(),
        expression: seed.expression.clone(),
        predicted_answer: None,
        predicted_transform: seed.predicted_transform.clone(),
        predicted_mechanism: seed.predicted_mechanism.clone(),
        expected_evidence: seed.expected_evidence.clone(),
        actual_answer,
        actual_transform,
        actual_mechanism,
        observed_evidence,
        solved,
        surprise,
        abstraction_id: seed.abstraction_id.clone(),
        transfer_opportunity_id: seed.transfer_opportunity_id.clone(),
        created_at: Utc::now().to_rfc3339(),
    })
}

fn symbolic_expected_evidence(item: &SolveItem, domain: &str) -> Vec<String> {
    let mut evidence = vec![format!("domain:{domain}")];
    if let Some(source_kind) = &item.source_kind {
        evidence.push(format!("source:{source_kind}"));
    }
    if let Some(suite_name) = &item.suite_name {
        evidence.push(format!("suite:{suite_name}"));
    }
    evidence
}

fn symbolic_observed_evidence(summary: &SearchSummary, rescue_source: Option<&str>) -> Vec<String> {
    let mut evidence = summary.transforms_applied.clone();
    if let Some(rescue_source) = rescue_source {
        evidence.push(format!("rescue:{rescue_source}"));
    }
    evidence
}

fn grounded_expected_evidence(
    prompt_intent: GroundedPromptIntent,
    query_family: &str,
) -> Vec<String> {
    vec![
        format!(
            "prompt_intent:{}",
            grounded_prompt_intent_label(prompt_intent)
        ),
        format!("query_family:{query_family}"),
    ]
}

fn grounded_observed_evidence(
    grounded_answer: Option<&GroundedAnswer>,
    failure_kind: Option<GroundedFailureKind>,
    abstraction_candidate_ids: &[String],
    inferred_facts: &[crate::fact_inference::InferredFact],
) -> Vec<String> {
    let mut evidence = grounded_answer
        .map(|answer| answer.evidence_terms.clone())
        .unwrap_or_default();
    if let Some(kind) = failure_kind {
        evidence.push(format!("failure:{}", grounded_failure_kind_label(kind)));
    }
    if !abstraction_candidate_ids.is_empty() {
        evidence.push(format!(
            "abstractions:{}",
            abstraction_candidate_ids.join(",")
        ));
    }
    for fact in inferred_facts.iter().take(2) {
        evidence.push(format!("inference:{}", fact.trace.rule));
    }
    evidence
}

fn infer_domain(expression: &str) -> String {
    let e = expression.trim();
    if e.contains('~')
        || e.contains('¬')
        || e.contains("not ")
        || e.contains(" and ")
        || e.contains(" or ")
    {
        "logic".into()
    } else if e.chars().any(|c| c.is_ascii_alphabetic()) {
        "algebra".into()
    } else {
        "arithmetic".into()
    }
}

fn symbolic_solver_domain(domain: &str) -> bool {
    matches!(
        domain,
        "logic" | "arithmetic" | "algebra" | "mathematics" | "calculus" | "set_theory"
    )
}

fn looks_natural_language_prompt(expression: &str) -> bool {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return false;
    }
    if looks_formulaic_expression(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if [
        "explain ",
        "describe ",
        "compare ",
        "apply ",
        "give ",
        "identify ",
        "what ",
        "why ",
        "how ",
        "when ",
        "using evidence",
        "real-world",
        "concrete ",
        "procedure",
        "steps",
        "restat",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return true;
    }
    let token_count = trimmed.split_whitespace().count();
    let long_word_count = trimmed
        .split_whitespace()
        .filter(|token| token.chars().all(|ch| ch.is_ascii_alphabetic()) && token.len() >= 5)
        .count();
    token_count >= 6 && long_word_count >= 2
}

fn semantically_empty_grounded_probe(expression: &str, domain: &str) -> bool {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let prompt_like = [
        "explain in words what relationship ",
        "give a real-world case where ",
        "apply this ",
        "identify the implementation pattern for ",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle) || lower.contains(needle));
    let focus = grounded_probe_focus(trimmed);
    prompt_like && semantically_thin_symbolic_focus(focus, domain)
}

fn grounded_probe_focus(expression: &str) -> &str {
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

fn semantically_thin_symbolic_focus(expression: &str, domain: &str) -> bool {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return true;
    }
    if symbolic_solver_domain(domain) {
        return true;
    }
    if !looks_formulaic_expression(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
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
        return false;
    }
    let alpha_tokens: Vec<_> = trimmed
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()))
        .collect();
    let meaningful = alpha_tokens.iter().filter(|token| token.len() > 1).count();
    meaningful < 2
}

fn representation_family_for_expression(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if [
        "because",
        "causes",
        "leads to",
        "results in",
        "produces",
        "prevents",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "causal"
    } else if ["first", "then", "next", "finally", "step", "procedure"]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        "procedural"
    } else if looks_formulaic_expression(text) {
        "symbolic"
    } else {
        "textual"
    }
}

fn looks_formulaic_expression(expression: &str) -> bool {
    let compact = expression.trim();
    if compact.is_empty() || compact.len() > 96 {
        return false;
    }
    let has_operator = compact.contains('=')
        || compact.contains('+')
        || compact.contains('-')
        || compact.contains('*')
        || compact.contains('/')
        || compact.contains('^')
        || compact.contains("->");
    let punctuation_ratio = compact
        .chars()
        .filter(|ch| !ch.is_ascii_alphanumeric() && !ch.is_ascii_whitespace())
        .count() as f64
        / compact.len() as f64;
    has_operator && punctuation_ratio >= 0.05
}

fn strategy_options_for_domain(domain: &str) -> &'static [Strategy] {
    match domain {
        "language" | "science" | "planning" => &[Strategy::Greedy, Strategy::Beam],
        "trigonometry" => &[Strategy::Mcts, Strategy::Beam, Strategy::Greedy],
        "arithmetic" | "logic" | "calculus" | "set_theory" => &[Strategy::Beam, Strategy::Greedy],
        _ => &[Strategy::Beam, Strategy::Greedy, Strategy::Mcts],
    }
}

fn derive_transfer_outcome(
    item: &SolveItem,
    domain: &str,
    summary: &SearchSummary,
) -> Option<serde_json::Value> {
    if let Some(context) = transfer_context_from_solve_item(item, domain) {
        let proposed_transform = summary
            .transforms_applied
            .last()
            .cloned()
            .unwrap_or_else(|| context.proposed_transform.clone());
        return Some(json!({
            "source_domain": context.source_domain,
            "target_domain": context.target_domain,
            "status": if summary.solved { "linked" } else { "pending" },
            "proposed_transform": proposed_transform,
            "verified": false,
            "evaluation_type": if item.heldout { "heldout" } else { "runtime" },
            "source_representation": context.source_representation,
        }));
    }
    let target_domain = match domain {
        "mathematics" | "arithmetic" | "algebra" => Some("word_problems"),
        "science" => Some("technology"),
        "logic" => Some("reasoning"),
        _ => None,
    }?;
    if summary.transforms_applied.is_empty() {
        return None;
    }
    Some(json!({
        "source_domain": domain,
        "target_domain": target_domain,
        "status": "linked",
        "proposed_transform": summary.transforms_applied.last().cloned().unwrap_or_default(),
        "verified": false,
        "evaluation_type": "runtime",
    }))
}

fn transfer_context_from_solve_item(
    item: &SolveItem,
    default_target_domain: &str,
) -> Option<TransferContext> {
    if item.source_kind.as_deref() != Some("transfer_probe") {
        return None;
    }
    let metadata = item.task_context.as_ref();
    let fallback = parse_transfer_context_from_parts(
        item.artifact_key.as_deref(),
        item.suite_name.as_deref(),
        default_target_domain,
    );
    let source_domain = metadata
        .and_then(|value| value.get("source_domain"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| fallback.as_ref().map(|ctx| ctx.source_domain.clone()))
        .unwrap_or_else(|| default_target_domain.to_string());
    let target_domain = metadata
        .and_then(|value| value.get("target_domain"))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| fallback.as_ref().map(|ctx| ctx.target_domain.clone()))
        .unwrap_or_else(|| default_target_domain.to_string());
    let proposed_transform = metadata
        .and_then(|value| value.get("mutation_family"))
        .or_else(|| metadata.and_then(|value| value.get("generator_kind")))
        .and_then(Value::as_str)
        .map(str::to_string)
        .or_else(|| fallback.as_ref().map(|ctx| ctx.proposed_transform.clone()))
        .unwrap_or_else(|| "semantic_grounding".to_string());
    let source_representation = metadata
        .and_then(|value| value.get("source_representation"))
        .or_else(|| metadata.and_then(|value| value.get("semantic_representation_family")))
        .or_else(|| metadata.and_then(|value| value.get("target_representation")))
        .and_then(Value::as_str)
        .map(str::to_string);
    Some(TransferContext {
        source_domain,
        target_domain,
        proposed_transform,
        source_representation,
    })
}

fn parse_transfer_context_from_parts(
    artifact_key: Option<&str>,
    suite_name: Option<&str>,
    default_target_domain: &str,
) -> Option<TransferContext> {
    let suite_ctx =
        suite_name.and_then(|suite| parse_transfer_suite_name(suite, default_target_domain));
    let artifact_ctx = artifact_key
        .and_then(|artifact| parse_transfer_artifact_key(artifact, default_target_domain));
    match (suite_ctx, artifact_ctx) {
        (Some(mut suite), Some(artifact)) => {
            if suite.proposed_transform == "semantic_grounding"
                && artifact.proposed_transform != "semantic_grounding"
            {
                suite.proposed_transform = artifact.proposed_transform;
            }
            Some(suite)
        }
        (Some(suite), None) => Some(suite),
        (None, Some(artifact)) => Some(artifact),
        (None, None) => None,
    }
}

fn parse_transfer_suite_name(
    suite_name: &str,
    default_target_domain: &str,
) -> Option<TransferContext> {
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
                return Some(TransferContext {
                    source_domain: source_domain.to_string(),
                    target_domain: target_domain.to_string(),
                    proposed_transform: "semantic_grounding".to_string(),
                    source_representation: None,
                });
            }
        }
    }
    for prefix in ["distribution_shift::", "cross_representation_followup::"] {
        if let Some(source_domain) = suite_name.strip_prefix(prefix) {
            return Some(TransferContext {
                source_domain: source_domain.to_string(),
                target_domain: default_target_domain.to_string(),
                proposed_transform: "semantic_grounding".to_string(),
                source_representation: None,
            });
        }
    }
    None
}

fn parse_transfer_artifact_key(
    artifact_key: &str,
    default_target_domain: &str,
) -> Option<TransferContext> {
    let parts: Vec<_> = artifact_key.split("::").collect();
    match parts.as_slice() {
        ["transfer", source_domain, target_domain, proposed_transform] => Some(TransferContext {
            source_domain: (*source_domain).to_string(),
            target_domain: (*target_domain).to_string(),
            proposed_transform: (*proposed_transform).to_string(),
            source_representation: None,
        }),
        ["cross_repr", source_domain, target_domain, proposed_transform] => Some(TransferContext {
            source_domain: (*source_domain).to_string(),
            target_domain: (*target_domain).to_string(),
            proposed_transform: (*proposed_transform).to_string(),
            source_representation: Some("cross_representation".to_string()),
        }),
        ["hypothesis_followup", source_domain, target_domain] => Some(TransferContext {
            source_domain: (*source_domain).to_string(),
            target_domain: (*target_domain).to_string(),
            proposed_transform: "hypothesis_followup".to_string(),
            source_representation: None,
        }),
        ["distribution_shift", source_domain, _] => Some(TransferContext {
            source_domain: (*source_domain).to_string(),
            target_domain: default_target_domain.to_string(),
            proposed_transform: "semantic_grounding".to_string(),
            source_representation: None,
        }),
        ["cross_followup", _target_domain, _] => Some(TransferContext {
            source_domain: default_target_domain.to_string(),
            target_domain: default_target_domain.to_string(),
            proposed_transform: "semantic_grounding".to_string(),
            source_representation: Some("cross_representation".to_string()),
        }),
        _ => None,
    }
}

fn predicted_delta_for_strategy(strategy: Strategy, initial_energy: f64, solved: bool) -> f64 {
    let base = match strategy {
        Strategy::Beam => 0.45,
        Strategy::Mcts => 0.55,
        Strategy::Greedy => 0.35,
        Strategy::RandomRestart => 0.40,
    };
    let solved_bonus = if solved { 0.12 } else { -0.08 };
    (initial_energy * (base + solved_bonus)).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::latent_memory::{LatentMemory, LatentPrototype};
    use sare_memory::{
        AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionRepo, AbstractionStatus,
        ArtifactRecord, Fact, LearningRepo, TransferDistance, TransferOpportunity,
    };

    #[test]
    fn run_batch_solves_mix_of_problems_and_persists() {
        let db = Db::open_in_memory().unwrap();
        let mut loop_ = SolveLoop::new();
        let items = vec![
            SolveItem::new("x + 0"),
            SolveItem::new("y * 1"),
            SolveItem::new("not not A"),
            SolveItem::new("unparseable @@@"),
        ];
        let report = loop_.run_batch(&db, &items).unwrap();
        assert_eq!(report.stats.attempted, 4);
        assert_eq!(report.stats.solved, 3);
        assert_eq!(report.stats.parse_errors, 1);
        assert_eq!(report.per_item.len(), 4);

        // Three episodes should have been persisted (not the parse-error one).
        let count = EpisodesRepo::new(&db).count().unwrap();
        assert_eq!(count, 3);

        // runtime_state row must exist.
        let row: String = db
            .conn()
            .query_row(
                "SELECT value_json FROM runtime_state WHERE key='last_cycle'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert!(row.contains("last_cycle_at"));
    }

    #[test]
    fn run_batch_reports_elapsed_time_and_expansions() {
        let db = Db::open_in_memory().unwrap();
        let mut loop_ = SolveLoop::new();
        let report = loop_.run_batch(&db, &[SolveItem::new("x + 0")]).unwrap();
        assert!(report.stats.total_elapsed_seconds >= 0.0);
        assert!(report.stats.total_expansions > 0);
        assert!(report.per_item[0].initial_energy.is_some());
        assert!(report.per_item[0].final_energy.is_some());
    }

    #[test]
    fn domain_inference_defaults() {
        assert_eq!(infer_domain("x + 0"), "algebra");
        assert_eq!(infer_domain("2 + 2"), "arithmetic");
        assert_eq!(infer_domain("~A"), "logic");
    }

    #[test]
    fn transfer_context_prefers_task_metadata_and_falls_back_to_suite_names() {
        let item = SolveItem::new("pressure changes flow")
            .with_domain("technology")
            .with_source_kind("transfer_probe")
            .with_artifact_key("distribution_shift::knowledge::abc")
            .with_suite_name("cross_representation_followup::knowledge")
            .with_task_context(json!({
                "source_domain": "physics",
                "target_domain": "technology",
                "mutation_family": "cross_representation",
                "source_representation": "grounded",
            }));
        let ctx = transfer_context_from_solve_item(&item, "technology").unwrap();
        assert_eq!(ctx.source_domain, "physics");
        assert_eq!(ctx.target_domain, "technology");
        assert_eq!(ctx.proposed_transform, "cross_representation");
        assert_eq!(ctx.source_representation.as_deref(), Some("grounded"));

        let fallback = SolveItem::new("pressure changes flow")
            .with_domain("technology")
            .with_source_kind("transfer_probe")
            .with_artifact_key("transfer::chemistry::technology::latent_memory")
            .with_suite_name("semantic_transfer::chemistry->technology");
        let fallback_ctx = transfer_context_from_solve_item(&fallback, "technology").unwrap();
        assert_eq!(fallback_ctx.source_domain, "chemistry");
        assert_eq!(fallback_ctx.target_domain, "technology");
        assert_eq!(fallback_ctx.proposed_transform, "latent_memory");
    }

    #[test]
    fn solved_transfer_probe_records_prediction_ledger_with_linked_ids() {
        let db = Db::open_in_memory().unwrap();
        AbstractionRepo::new(&db)
            .upsert(&AbstractionRecord {
                id: "abstraction::algebra::identity".into(),
                kind: AbstractionKind::RewriteRule,
                status: AbstractionStatus::EvalVerified,
                origin: AbstractionOrigin::RuleInduction,
                canonical_form: "x + 0 => x".into(),
                description: "identity".into(),
                domain: "algebra".into(),
                source_domains: vec!["algebra".into()],
                representation_family: "symbolic".into(),
                structural_role: Some("identity".into()),
                prerequisites: vec![],
                invariants: vec!["value_preserved".into()],
                support_count: 2,
                eval_pass_rate: 1.0,
                transfer_pass_rate: 0.0,
                retention_pass_rate: 0.0,
                confidence: 0.8,
                novelty: 0.2,
                reuse_count: 0,
                failure_count: 0,
                last_verified_at: Some(Utc::now().to_rfc3339()),
                last_transfer_at: None,
                last_used_at: None,
                payload: json!({"lhs": "x+0", "rhs": "x"}),
            })
            .unwrap();
        AbstractionRepo::new(&db)
            .upsert_transfer(&TransferOpportunity {
                id: "transfer::identity::word_problems".into(),
                abstraction_id: "abstraction::algebra::identity".into(),
                source_domain: "algebra".into(),
                target_domain: "word_problems".into(),
                target_representation_family: "textual".into(),
                mapping: json!({}),
                expected_invariants: vec!["value_preserved".into()],
                distance: TransferDistance::Near,
                confidence: 0.8,
                status: "pending".into(),
                generated_from: "test".into(),
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: None,
            })
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new("(x + 0) + 0")
                    .with_domain("word_problems")
                    .with_source_kind("transfer_probe")
                    .heldout(true)
                    .with_suite_name("abstraction_transfer::algebra::word_problems")
                    .with_artifact_key(
                        "abstraction_transfer::abstraction::algebra::identity::word_problems::near",
                    )
                    .with_task_context(json!({
                        "abstraction_id": "abstraction::algebra::identity",
                        "transfer_opportunity_id": "transfer::identity::word_problems",
                        "source_domain": "algebra",
                        "target_domain": "word_problems",
                        "source_representation": "symbolic",
                        "generator_kind": "abstraction_transfer",
                    }))],
            )
            .unwrap();

        assert!(report.per_item[0].prediction_ledger_id.is_some());
        assert_eq!(
            report.per_item[0].abstraction_id.as_deref(),
            Some("abstraction::algebra::identity")
        );
        let row: (String, String, String, i64) = db
            .conn()
            .query_row(
                "SELECT abstraction_id, transfer_opportunity_id, source_kind, solved
                 FROM prediction_ledger
                 WHERE id = ?1",
                [report.per_item[0].prediction_ledger_id.clone().unwrap()],
                |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?, row.get(3)?)),
            )
            .unwrap();
        assert_eq!(row.0, "abstraction::algebra::identity");
        assert_eq!(row.1, "transfer::identity::word_problems");
        assert_eq!(row.2, "transfer_probe");
        assert_eq!(row.3, 1);
    }

    #[test]
    fn grounded_route_uses_semantic_evidence_instead_of_parse_errors() {
        let mut db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::chemistry::gas_state".into(),
                domain: "chemistry".into(),
                source_kind: "book".into(),
                source_locator: "test://chemistry".into(),
                title: "Gas state constraints".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 2,
                heldout_target_wins: 1,
                heldout_target_tests: 1,
                free_solve_gain: 0.8,
                payload: json!({
                    "expression": "pressure volume temperature amount of gas constrain physical state"
                }),
            })
            .unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[
                Fact::simple("chemistry", "pressure", "affects volume"),
                Fact::simple("chemistry", "temperature", "changes pressure"),
                Fact::simple("chemistry", "gas amount", "affects state"),
            ],
        )
        .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new(
                    "Explain how pressure, volume, temperature, and amount of gas constrain the same physical state",
                )
                .with_domain("chemistry")
                .with_source_kind("grounded_review")
                .with_suite_name("grounded::chemistry")],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
        assert!(report.per_item[0].solved);
    }

    #[test]
    fn grounded_router_rejects_semantically_empty_probe_without_parse_error() {
        let db = Db::open_in_memory().unwrap();
        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[
                    SolveItem::new("Give a real-world case where x * 1083 matters")
                        .with_domain("technology")
                        .with_source_kind("transfer_probe")
                        .with_suite_name("distribution_shift::technology"),
                ],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_router_reject");
        assert!(!report.per_item[0].solved);
        assert!(report.per_item[0]
            .error
            .as_deref()
            .unwrap_or_default()
            .contains("too thin"));
        assert_eq!(EpisodesRepo::new(&db).count().unwrap(), 1);
    }

    #[test]
    fn technology_domain_forces_grounded_router_for_code_like_expression() {
        let db = Db::open_in_memory().unwrap();
        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new("cache[key] = recompute(value)")
                    .with_domain("technology")
                    .with_suite_name("grounded::technology")],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
    }

    #[test]
    fn causal_grounded_queries_require_causal_evidence_not_just_semantic_similarity() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::physics::similarity".into(),
                domain: "physics".into(),
                source_kind: "file_learning".into(),
                source_locator: "memory".into(),
                title: "Physics notes".into(),
                verified: true,
                priority_boost: 0.5,
                reused_in_solving: 2,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.2,
                payload: json!({
                    "text": "pressure volume temperature state variables physical system"
                }),
            })
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new(
                    "Explain how pressure and temperature cause a gas to change state",
                )
                .with_domain("physics")
                .with_source_kind("grounded_review")
                .with_suite_name("grounded::physics")],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
        assert!(!report.per_item[0].solved);
        assert!(report.per_item[0].error.is_some());
        let abstraction_rows: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM abstractions", [], |row| row.get(0))
            .unwrap();
        assert_eq!(abstraction_rows, 0);
    }

    #[test]
    fn grounded_route_accepts_local_world_model_evidence_without_same_domain_semantic_hits() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[
                Fact::simple("technology", "batching", "trades latency for throughput"),
                Fact::simple("technology", "queue depth", "controls worker scaling"),
            ],
        )
        .unwrap();
        WorldModelRepo::new(&db)
            .upsert_causal(&CausalLink {
                domain: "technology".into(),
                cause: "batching enabled".into(),
                effect: "higher throughput".into(),
                mechanism: "amortizes per-request overhead".into(),
                confidence: 0.8,
                evidence_count: 3,
                last_observed: None,
            })
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new(
                    "A request pipeline trades latency for throughput when batching is enabled",
                )
                .with_domain("technology")
                .with_source_kind("grounded_review")
                .with_suite_name("grounded::technology")],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
        assert!(report.per_item[0].solved);
    }

    #[test]
    fn grounded_route_can_solve_from_semantic_hit_snippet_without_world_model_rows() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::physics::semantic_only".into(),
                domain: "physics".into(),
                source_kind: "file_learning".into(),
                source_locator: "memory".into(),
                title: "Heating notes".into(),
                verified: true,
                priority_boost: 0.8,
                reused_in_solving: 2,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.3,
                payload: json!({
                    "text": "heating leads to pressure increase because particle collisions become more frequent"
                }),
            })
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[
                    SolveItem::new("Explain how heating leads to pressure increase")
                        .with_domain("physics")
                        .with_source_kind("grounded_review")
                        .with_suite_name("grounded::physics"),
                ],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
        assert!(report.per_item[0].solved);

        let metadata: String = db
            .conn()
            .query_row(
                "SELECT metadata_json FROM episodes ORDER BY id DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let payload: serde_json::Value = serde_json::from_str(&metadata).unwrap();
        assert_eq!(
            payload
                .get("semantic_support")
                .and_then(|v| v.get("grounded_answer"))
                .and_then(|v| v.get("source"))
                .and_then(serde_json::Value::as_str),
            Some("semantic::artifact::physics::artifact::physics::semantic_only")
        );
    }

    #[test]
    fn grounded_route_persists_verified_answer_metadata() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[Fact::simple("chemistry", "pressure", "affects volume")],
        )
        .unwrap();
        WorldModelRepo::new(&db)
            .upsert_causal(&CausalLink {
                domain: "chemistry".into(),
                cause: "temperature rises".into(),
                effect: "pressure increases".into(),
                mechanism: "particle collisions become more frequent".into(),
                confidence: 0.9,
                evidence_count: 4,
                last_observed: None,
            })
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[
                    SolveItem::new("Explain how temperature rises cause pressure increases")
                        .with_domain("chemistry")
                        .with_source_kind("grounded_review")
                        .with_suite_name("grounded::chemistry"),
                ],
            )
            .unwrap();
        assert!(report.per_item[0].solved);

        let metadata: String = db
            .conn()
            .query_row(
                "SELECT metadata_json FROM episodes ORDER BY id DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let payload: serde_json::Value = serde_json::from_str(&metadata).unwrap();
        assert_eq!(
            payload
                .get("semantic_support")
                .and_then(|v| v.get("grounded_answer"))
                .and_then(|v| v.get("verified"))
                .and_then(serde_json::Value::as_bool),
            Some(true)
        );
        assert!(payload
            .get("semantic_support")
            .and_then(|v| v.get("grounded_answer"))
            .and_then(|v| v.get("text"))
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
            .contains("leads to"));
        assert!(payload
            .get("abstraction_candidates")
            .and_then(serde_json::Value::as_array)
            .map(|items| !items.is_empty())
            .unwrap_or(false));
        let causal_rows: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM abstractions WHERE kind = 'CausalSchema' AND domain = 'chemistry'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(causal_rows, 1);
    }

    #[test]
    fn procedural_grounded_queries_can_succeed_from_latent_memory() {
        let db = Db::open_in_memory().unwrap();
        let latent = LatentMemory {
            prototypes: vec![LatentPrototype {
                domain: "technology".into(),
                domain_family: "technical".into(),
                representation_family: "procedural".into(),
                support: 6,
                keywords: vec![
                    "validate".into(),
                    "rollback".into(),
                    "invariant".into(),
                    "preserves".into(),
                ],
                average_confidence: 0.8,
                learning_value: 0.9,
                transfer_value: 0.4,
            }],
        };
        LearningRepo::new(&db)
            .save_snapshot("latent_memory", &serde_json::to_value(&latent).unwrap())
            .unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[SolveItem::new(
                    "Describe the procedure that preserves an invariant during rollback",
                )
                .with_domain("technology")
                .with_source_kind("grounded_review")
                .with_suite_name("grounded::technology")],
            )
            .unwrap();
        assert_eq!(report.stats.parse_errors, 0);
        assert_eq!(report.per_item[0].algorithm_used, "semantic_grounding");
        assert!(report.per_item[0].solved);
        let procedure_rows: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM abstractions WHERE kind = 'ProcedureSchema' AND domain = 'technology'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(procedure_rows, 1);
    }

    #[test]
    fn grounded_route_can_solve_from_inferred_fact_without_literal_row() {
        let mut db = Db::open_in_memory().unwrap();
        let mut isa = Fact::simple("biology", "whale", "is_a");
        isa.value = "mammal".into();
        let mut breathes = Fact::simple("biology", "mammal", "breathes");
        breathes.value = "air".into();
        WorldModelRepo::upsert_facts(&mut db, &[isa, breathes]).unwrap();

        let mut loop_ = SolveLoop::new();
        let report = loop_
            .run_batch(
                &db,
                &[
                    SolveItem::new("Grounded relation check: whale breathes air")
                        .with_domain("biology")
                        .with_source_kind("grounded_review"),
                ],
            )
            .unwrap();

        assert!(report.per_item[0].solved);
        let metadata: String = db
            .conn()
            .query_row(
                "SELECT metadata_json FROM episodes ORDER BY id DESC LIMIT 1",
                [],
                |row| row.get(0),
            )
            .unwrap();
        let payload: serde_json::Value = serde_json::from_str(&metadata).unwrap();
        assert_eq!(
            payload
                .get("semantic_support")
                .and_then(|v| v.get("inferred_fact_count"))
                .and_then(serde_json::Value::as_u64),
            Some(1)
        );
        let relation_rows: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM abstractions WHERE kind = 'RelationFrame' AND domain = 'biology'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert!(relation_rows >= 1);
    }

    #[test]
    fn causal_verification_accepts_structural_support_without_formatter_token() {
        let query_terms = grounded_query_terms("Grounded causal check: pressure volume");
        let answer = GroundedAnswer {
            text: "In physics, pressure changes volume under compression.".into(),
            kind: GroundedAnswerKind::Causal,
            source: "test".into(),
            coverage: 2,
            evidence_terms: vec!["pressure".into(), "volume".into()],
            evidence_score: 2.6,
            support_count: 2,
            composed: false,
            structural_causal: true,
            structural_procedural: false,
            procedural_step_count: 0,
            verified: false,
        };
        assert!(verify_grounded_answer(
            GroundedPromptIntent::Causal,
            &query_terms,
            &answer
        ));
    }
}
