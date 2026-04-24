//! Held-out evaluation harness — Phase 0.5.
//!
//! Purpose: give us **one number** that reliably moves up when the system
//! actually gets better, so claims like "real learning" or "novel discovery"
//! become falsifiable.
//!
//! Hard rules this harness obeys:
//!   1. Eval problems are NEVER added to the training corpus. The runner
//!      calls `sare_core` directly (parse + search), not `SolveLoop`, so no
//!      `Episode` row is written.
//!   2. The problem set is fixed in code (versioned with the binary). Every
//!      run on every SHA solves the same problems.
//!   3. The bandit / baseline / retry-queue state is untouched by eval.
//!   4. Only one aggregate row per run is written, into `eval_runs`.
//!
//! The harness deliberately includes the `ReflectionEngine` promotion order
//! when present, because that ordering IS something the system has learned
//! and we want to credit it. It does not include any newly induced rules
//! yet — that hook is added in Phase 1.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::time::Instant;

use sare_core::energy::EnergyEvaluator;
use sare_core::induction::InducedTransform;
use sare_core::{default_registry, parse, BeamSearch, SearchConfig, TransformRegistry};
use sare_memory::{
    AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionRepo, AbstractionStatus,
    ArtifactRecord, CausalLink, Db, Fact, LearningRepo, WorldModelRepo,
};

use crate::generalization::{
    GeneralizationEngine, PredictionLedgerEntry, TransferDistance, TransferOpportunity,
};
use crate::reflection::ReflectionEngine;
use crate::solver::{SolveItem, SolveLoop};
use crate::{LatentMemory, LatentPrototype};

/// One held-out problem. Domain is informational only — the search itself
/// doesn't branch on it.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalProblem {
    pub domain: &'static str,
    pub expression: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundedEvalFact {
    pub subject: &'static str,
    pub predicate: &'static str,
    pub value: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundedEvalArtifact {
    pub artifact_key: &'static str,
    pub source_kind: &'static str,
    pub title: &'static str,
    pub text: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundedEvalCausalLink {
    pub cause: &'static str,
    pub effect: &'static str,
    pub mechanism: &'static str,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundedEvalPrototype {
    pub representation_family: &'static str,
    pub keywords: &'static [&'static str],
    pub support: usize,
    pub learning_value: f64,
    pub transfer_value: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct GroundedEvalProblem {
    pub domain: &'static str,
    pub expression: &'static str,
    pub expected_solved: bool,
    pub facts: &'static [GroundedEvalFact],
    pub artifacts: &'static [GroundedEvalArtifact],
    pub causal_links: &'static [GroundedEvalCausalLink],
    pub prototypes: &'static [GroundedEvalPrototype],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundedEvalItem {
    pub domain: String,
    pub expression: String,
    pub solved: bool,
    pub algorithm_used: String,
    pub grounded_failure_kind: Option<String>,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundedEvalReport {
    pub suite: String,
    pub total: usize,
    pub solved: usize,
    pub per_item: Vec<GroundedEvalItem>,
}

pub struct GroundedEvalRunner {
    solve_loop: SolveLoop,
}

#[derive(Debug, Clone)]
pub struct TransferEvalProblem {
    pub abstraction_id: &'static str,
    pub kind: AbstractionKind,
    pub canonical_form: &'static str,
    pub description: &'static str,
    pub source_domain: &'static str,
    pub target_domain: &'static str,
    pub target_representation_family: &'static str,
    pub structural_role: Option<&'static str>,
    pub expression: &'static str,
    pub expected_solved: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferEvalItem {
    pub abstraction_id: String,
    pub transfer_opportunity_id: String,
    pub domain: String,
    pub expression: String,
    pub solved: bool,
    pub algorithm_used: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferEvalReport {
    pub suite: String,
    pub total: usize,
    pub solved: usize,
    pub per_item: Vec<TransferEvalItem>,
}

pub struct TransferEvalRunner {
    solve_loop: SolveLoop,
}

#[derive(Debug, Clone)]
pub struct AbstractionEvalProblem {
    pub abstraction_id: &'static str,
    pub status: AbstractionStatus,
    pub solved_replays: usize,
    pub failed_replays: usize,
    pub expected_status: AbstractionStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbstractionEvalItem {
    pub abstraction_id: String,
    pub status_before: AbstractionStatus,
    pub status_after: AbstractionStatus,
    pub solved_replays: usize,
    pub failed_replays: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AbstractionEvalReport {
    pub suite: String,
    pub total: usize,
    pub solved: usize,
    pub per_item: Vec<AbstractionEvalItem>,
}

pub struct AbstractionEvalRunner;

/// The canonical SARE held-out suite, v1.
///
/// Two-tier design — frozen for the lifetime of `suite_v1`:
///
///   **Base tier (12 problems)**: solvable today by `default_registry()`
///   under default beam settings. They guard against regressions: if the
///   solve count ever drops below 12, something we shipped broke a known
///   capability.
///
///   **Stretch tier (6 problems)**: deliberately *unsolvable* today
///   because they require rules the default registry does not contain
///   (commutativity of `+`/`*`, distributivity, De-Morgan-with-complement
///   folding into `false`). These are the targets for Phase 1 (rule
///   induction) and beyond. Solving them is the load-bearing evidence of
///   "the system actually learned something new it wasn't told."
///
/// Selection rules for both tiers:
///   - Disjoint from `evolver::synthetic_problem` and
///     `trainer::expression_for` so memorisation can't game the metric.
///   - Each problem reduces to a single normal form (constant or single
///     variable / literal) — a clean solved/unsolved signal, no judgement
///     calls.
///   - The whole suite runs in well under a second.
///
/// **Frozen.** If we ever need a different distribution we add `SUITE_V2`,
/// keep this one untouched, and switch the default in the runner.
pub const SUITE_V1: &[EvalProblem] = &[
    // ── BASE tier ────────────────────────────────────────────────────────
    // algebra (variable identities, deeper nesting than trainer)
    EvalProblem {
        domain: "algebra",
        expression: "(x + 0) + 0",
    },
    EvalProblem {
        domain: "algebra",
        expression: "((m * 1) * 1) + 0",
    },
    EvalProblem {
        domain: "algebra",
        expression: "(p - p) + (q * 1)",
    },
    EvalProblem {
        domain: "algebra",
        expression: "(r / r) * 1",
    },
    // arithmetic (constant folding + identities)
    EvalProblem {
        domain: "arithmetic",
        expression: "(2 + 3) + 0",
    },
    EvalProblem {
        domain: "arithmetic",
        expression: "(7 - 7) + (4 * 1)",
    },
    EvalProblem {
        domain: "arithmetic",
        expression: "((6 + 1) * 1) + 0",
    },
    EvalProblem {
        domain: "arithmetic",
        expression: "(8 / 8) * (3 + 0)",
    },
    // logic (double negation, identity laws, complement)
    EvalProblem {
        domain: "logic",
        expression: "not not (P and P)",
    },
    EvalProblem {
        domain: "logic",
        expression: "(Q or Q) and true",
    },
    EvalProblem {
        domain: "logic",
        expression: "not (R and false)",
    },
    EvalProblem {
        domain: "logic",
        expression: "(S or false) and not not S",
    },
    // ── STRETCH tier — must be UNSOLVABLE under default_registry() today.
    //   Each one names a missing rule family in the comment.
    // (commutativity of +) → 0
    EvalProblem {
        domain: "algebra",
        expression: "(x + y) - (y + x)",
    },
    // (De-Morgan-folding + AndComplement) → false
    EvalProblem {
        domain: "logic",
        expression: "(A and B) and ((not A) or (not B))",
    },
    // (De-Morgan-folding + AndComplement) → false
    EvalProblem {
        domain: "logic",
        expression: "(A or B) and ((not A) and (not B))",
    },
    // (distributivity And-over-Or) → false / canonical SOP form
    EvalProblem {
        domain: "logic",
        expression: "((P and Q) or (P and R)) and ((not P) or (Q and R))",
    },
    // (distributivity + complement) → false
    EvalProblem {
        domain: "logic",
        expression: "(P or (Q and R)) and ((not P) or (not Q) or (not R))",
    },
    // (CNF distributivity → tautology / false) → false
    EvalProblem {
        domain: "logic",
        expression: "((A or B) and (A or not B)) and ((not A or B) and (not A or not B))",
    },
];

pub const GROUNDED_SUITE_V1: &[GroundedEvalProblem] = &[
    GroundedEvalProblem {
        domain: "physics",
        expression: "Grounded causal check: heating leads to pressure increase",
        expected_solved: true,
        facts: &[],
        artifacts: &[GroundedEvalArtifact {
            artifact_key: "artifact::grounded_eval::physics::heating",
            source_kind: "grounded_review",
            title: "Heating pressure note",
            text: "heating leads to pressure increase because particle collisions become more frequent",
        }],
        causal_links: &[],
        prototypes: &[],
    },
    GroundedEvalProblem {
        domain: "technology",
        expression: "Grounded procedure check: preserve an invariant during rollback",
        expected_solved: true,
        facts: &[],
        artifacts: &[],
        causal_links: &[],
        prototypes: &[GroundedEvalPrototype {
            representation_family: "procedural",
            keywords: &["observe", "rollback", "validate", "invariant"],
            support: 6,
            learning_value: 0.8,
            transfer_value: 0.3,
        }],
    },
    GroundedEvalProblem {
        domain: "chemistry",
        expression: "Grounded concrete-case check: pressure affects volume in a gas system",
        expected_solved: true,
        facts: &[GroundedEvalFact {
            subject: "pressure",
            predicate: "affects",
            value: "volume",
        }],
        artifacts: &[],
        causal_links: &[GroundedEvalCausalLink {
            cause: "pressure rises",
            effect: "volume decreases",
            mechanism: "compression reduces available space",
        }],
        prototypes: &[],
    },
    GroundedEvalProblem {
        domain: "biology",
        expression: "Grounded relation check: whale breathes air",
        expected_solved: true,
        facts: &[
            GroundedEvalFact {
                subject: "whale",
                predicate: "is_a",
                value: "mammal",
            },
            GroundedEvalFact {
                subject: "mammal",
                predicate: "breathes",
                value: "air",
            },
        ],
        artifacts: &[],
        causal_links: &[],
        prototypes: &[],
    },
];

pub const TRANSFER_SUITE_V1: &[TransferEvalProblem] = &[
    TransferEvalProblem {
        abstraction_id: "abstraction::transfer_eval::identity",
        kind: AbstractionKind::RewriteRule,
        canonical_form: "x + 0 => x",
        description: "identity transfer",
        source_domain: "algebra",
        target_domain: "word_problems",
        target_representation_family: "textual",
        structural_role: Some("identity"),
        expression: "(x + 0) + 0",
        expected_solved: true,
    },
    TransferEvalProblem {
        abstraction_id: "abstraction::transfer_eval::logic",
        kind: AbstractionKind::ConceptSchema,
        canonical_form: "(Q or Q) and true => Q",
        description: "logic simplification transfer",
        source_domain: "logic",
        target_domain: "reasoning",
        target_representation_family: "symbolic",
        structural_role: Some("identity"),
        expression: "(Q or Q) and true",
        expected_solved: true,
    },
];

pub const ABSTRACTION_SUITE_V1: &[AbstractionEvalProblem] = &[
    AbstractionEvalProblem {
        abstraction_id: "abstraction::abstraction_eval::active",
        status: AbstractionStatus::TransferVerified,
        solved_replays: 1,
        failed_replays: 0,
        expected_status: AbstractionStatus::Active,
    },
    AbstractionEvalProblem {
        abstraction_id: "abstraction::abstraction_eval::decay",
        status: AbstractionStatus::Active,
        solved_replays: 0,
        failed_replays: 3,
        expected_status: AbstractionStatus::Decayed,
    },
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalItem {
    pub domain: String,
    pub expression: String,
    pub solved: bool,
    pub parse_error: bool,
    pub steps: usize,
    pub expansions: usize,
    pub elapsed_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalReport {
    pub suite: String,
    pub code_version: String,
    pub git_sha: Option<String>,
    pub total: usize,
    pub solved: usize,
    pub parse_errors: usize,
    /// Mean expansions across SOLVED items only — unsolved items have an
    /// expansion count bounded by the search budget which would dominate
    /// and obscure improvement.
    pub mean_expansions_solved: Option<f64>,
    pub mean_elapsed_seconds_solved: Option<f64>,
    pub per_item: Vec<EvalItem>,
    pub by_domain: Vec<DomainBreakdown>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainBreakdown {
    pub domain: String,
    pub total: usize,
    pub solved: usize,
    pub solve_rate: f64,
}

impl EvalReport {
    pub fn solve_rate(&self) -> f64 {
        if self.total == 0 {
            0.0
        } else {
            self.solved as f64 / self.total as f64
        }
    }
}

pub struct EvalRunner {
    pub config: SearchConfig,
    pub evaluator: EnergyEvaluator,
    pub registry: TransformRegistry,
}

impl Default for EvalRunner {
    fn default() -> Self {
        Self {
            config: SearchConfig::default(),
            evaluator: EnergyEvaluator::default(),
            registry: default_registry(),
        }
    }
}

impl Default for GroundedEvalRunner {
    fn default() -> Self {
        Self {
            solve_loop: SolveLoop::new(),
        }
    }
}

impl Default for TransferEvalRunner {
    fn default() -> Self {
        Self {
            solve_loop: SolveLoop::new(),
        }
    }
}

impl EvalRunner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one extra induced transform on top of the default
    /// registry. The eval runner gives them low priority by default —
    /// they're appended, not prepended — so the baseline behaviour is
    /// preserved unless `db`-based promotion ordering applies.
    pub fn with_extra_induced(mut self, extras: Vec<InducedTransform>) -> Self {
        for t in extras {
            self.registry.register(t);
        }
        self
    }

    /// Run `suite` against the current rule set. Pass `Some(db)` to credit
    /// the system's learned promotion order; pass `None` for a "raw" eval
    /// against the unmodified default registry (useful as a regression
    /// floor).
    pub fn run(&mut self, suite: &[EvalProblem], db: Option<&Db>) -> EvalReport {
        // Apply learned promotion order if the caller wants that to count.
        if let Some(db) = db {
            let promoted = ReflectionEngine.promoted_transform_order(db);
            if !promoted.is_empty() {
                self.registry.reorder_by_ids(&promoted);
            }
        }

        let mut per_item = Vec::with_capacity(suite.len());
        let mut solved = 0usize;
        let mut parse_errors = 0usize;
        let mut sum_expansions_solved = 0.0;
        let mut sum_elapsed_solved = 0.0;
        let mut by_domain_counts: std::collections::BTreeMap<String, (usize, usize)> =
            std::collections::BTreeMap::new();

        for prob in suite {
            let entry = by_domain_counts
                .entry(prob.domain.to_string())
                .or_insert((0, 0));
            entry.0 += 1;

            let start = Instant::now();
            let item = match parse(prob.expression) {
                Err(_) => {
                    parse_errors += 1;
                    EvalItem {
                        domain: prob.domain.to_string(),
                        expression: prob.expression.to_string(),
                        solved: false,
                        parse_error: true,
                        steps: 0,
                        expansions: 0,
                        elapsed_seconds: 0.0,
                    }
                }
                Ok(graph) => {
                    let summary =
                        BeamSearch.search(&graph, &self.evaluator, &self.registry, &self.config);
                    let elapsed = start.elapsed().as_secs_f64();
                    if summary.solved {
                        solved += 1;
                        entry.1 += 1;
                        sum_expansions_solved += summary.expansions as f64;
                        sum_elapsed_solved += elapsed;
                    }
                    EvalItem {
                        domain: prob.domain.to_string(),
                        expression: prob.expression.to_string(),
                        solved: summary.solved,
                        parse_error: false,
                        steps: summary.steps,
                        expansions: summary.expansions,
                        elapsed_seconds: elapsed,
                    }
                }
            };
            per_item.push(item);
        }

        let mean_expansions_solved = if solved == 0 {
            None
        } else {
            Some(sum_expansions_solved / solved as f64)
        };
        let mean_elapsed_seconds_solved = if solved == 0 {
            None
        } else {
            Some(sum_elapsed_solved / solved as f64)
        };

        let by_domain = by_domain_counts
            .into_iter()
            .map(|(domain, (total, solved))| DomainBreakdown {
                domain,
                total,
                solved,
                solve_rate: if total == 0 {
                    0.0
                } else {
                    solved as f64 / total as f64
                },
            })
            .collect();

        EvalReport {
            suite: "suite_v1".to_string(),
            code_version: env!("CARGO_PKG_VERSION").to_string(),
            git_sha: read_git_sha(),
            total: suite.len(),
            solved,
            parse_errors,
            mean_expansions_solved,
            mean_elapsed_seconds_solved,
            per_item,
            by_domain,
        }
    }

    /// Persist the aggregate row into `eval_runs`. Per-item details go into
    /// `payload_json` for offline analysis but are not denormalised into
    /// columns — keeping the table cheap and append-only.
    pub fn persist(&self, db: &Db, report: &EvalReport) -> Result<i64> {
        let payload = serde_json::to_string(report)?;
        let conn = db.conn();
        conn.execute(
            "INSERT INTO eval_runs
                (suite, code_version, git_sha, total, solved, parse_errors,
                 mean_expansions_solved, mean_elapsed_seconds_solved, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            rusqlite::params![
                report.suite,
                report.code_version,
                report.git_sha,
                report.total as i64,
                report.solved as i64,
                report.parse_errors as i64,
                report.mean_expansions_solved,
                report.mean_elapsed_seconds_solved,
                payload,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    /// Convenience: run the canonical suite and persist in one call.
    pub fn run_and_persist(&mut self, db: &Db) -> Result<EvalReport> {
        let report = self.run(SUITE_V1, Some(db));
        self.persist(db, &report)?;
        Ok(report)
    }
}

impl GroundedEvalRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn run(&mut self, suite: &[GroundedEvalProblem]) -> Result<GroundedEvalReport> {
        let mut per_item = Vec::with_capacity(suite.len());
        let mut solved = 0usize;

        for problem in suite {
            let db = Db::open_in_memory()?;
            seed_grounded_eval_problem(&db, problem)?;
            let report = self.solve_loop.run_grounded_eval_case(
                &db,
                &SolveItem::new(problem.expression)
                    .with_domain(problem.domain)
                    .with_source_kind("grounded_review")
                    .heldout(true)
                    .with_suite_name(format!("grounded_eval::{}", problem.domain)),
            )?;
            if report.solved {
                solved += 1;
            }
            per_item.push(GroundedEvalItem {
                domain: report.domain,
                expression: report.expression,
                solved: report.solved,
                algorithm_used: report.algorithm_used,
                grounded_failure_kind: report.grounded_failure_kind,
                elapsed_seconds: report.elapsed_seconds,
            });
        }

        Ok(GroundedEvalReport {
            suite: "grounded_suite_v1".to_string(),
            total: suite.len(),
            solved,
            per_item,
        })
    }
}

impl TransferEvalRunner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn run(&mut self, suite: &[TransferEvalProblem]) -> Result<TransferEvalReport> {
        let mut per_item = Vec::with_capacity(suite.len());
        let mut solved = 0usize;

        for problem in suite {
            let db = Db::open_in_memory()?;
            seed_transfer_eval_problem(&db, problem)?;
            let transfer_opportunity_id = format!("transfer-eval::{}", problem.abstraction_id);
            let report = self.solve_loop.run_batch(
                &db,
                &[SolveItem::new(problem.expression)
                    .with_domain(problem.target_domain)
                    .with_source_kind("transfer_probe")
                    .with_artifact_key(format!(
                        "abstraction_transfer::{}::{}::mid",
                        problem.abstraction_id, problem.target_domain
                    ))
                    .heldout(true)
                    .with_suite_name(format!(
                        "abstraction_transfer::{}::{}",
                        problem.source_domain, problem.target_domain
                    ))
                    .with_task_context(serde_json::json!({
                        "generator_kind": "abstraction_transfer",
                        "mutation_family": "abstraction_transfer",
                        "abstraction_id": problem.abstraction_id,
                        "transfer_opportunity_id": transfer_opportunity_id,
                        "source_domain": problem.source_domain,
                        "target_domain": problem.target_domain,
                        "target_representation_family": problem.target_representation_family,
                        "source_representation": "symbolic",
                    }))],
            )?;
            let item = report
                .per_item
                .into_iter()
                .next()
                .expect("transfer eval item");
            let _ = GeneralizationEngine::new(&db).consume_transfer_result(
                item.abstraction_id.as_deref(),
                item.transfer_opportunity_id.as_deref(),
                item.solved,
                true,
            );
            if item.solved {
                solved += 1;
            }
            per_item.push(TransferEvalItem {
                abstraction_id: item
                    .abstraction_id
                    .unwrap_or_else(|| problem.abstraction_id.into()),
                transfer_opportunity_id: item
                    .transfer_opportunity_id
                    .unwrap_or_else(|| format!("transfer-eval::{}", problem.abstraction_id)),
                domain: item.domain,
                expression: item.expression,
                solved: item.solved,
                algorithm_used: item.algorithm_used,
            });
        }

        Ok(TransferEvalReport {
            suite: "transfer_suite_v1".into(),
            total: suite.len(),
            solved,
            per_item,
        })
    }
}

impl AbstractionEvalRunner {
    pub fn new() -> Self {
        Self
    }

    pub fn run(&self, suite: &[AbstractionEvalProblem]) -> Result<AbstractionEvalReport> {
        let mut per_item = Vec::with_capacity(suite.len());
        let mut solved = 0usize;

        for problem in suite {
            let db = Db::open_in_memory()?;
            let engine = GeneralizationEngine::new(&db);
            let mut record = sample_eval_abstraction(
                problem.abstraction_id,
                problem.status.clone(),
                "technology",
                AbstractionKind::ConceptSchema,
                "mechanism frame",
            );
            if matches!(
                problem.status,
                AbstractionStatus::TransferVerified | AbstractionStatus::Active
            ) {
                record.transfer_pass_rate = 1.0;
            }
            engine.upsert_abstraction(&record)?;
            for idx in 0..problem.solved_replays {
                engine.record_prediction(&PredictionLedgerEntry {
                    id: format!("prediction::{}::success::{idx}", problem.abstraction_id),
                    domain: "technology".into(),
                    source_kind: "retention_review".into(),
                    expression: "retention success".into(),
                    predicted_answer: None,
                    predicted_transform: Some("semantic_grounding".into()),
                    predicted_mechanism: None,
                    expected_evidence: vec!["mechanism".into()],
                    actual_answer: Some("success".into()),
                    actual_transform: Some("semantic_grounding".into()),
                    actual_mechanism: Some("mechanism".into()),
                    observed_evidence: vec!["mechanism".into()],
                    solved: true,
                    surprise: 0.1,
                    abstraction_id: Some(problem.abstraction_id.into()),
                    transfer_opportunity_id: None,
                    created_at: chrono::Utc::now().to_rfc3339(),
                })?;
            }
            let mut updated = engine.abstraction(problem.abstraction_id)?.unwrap();
            if problem.solved_replays > 0 {
                updated.reuse_count = problem.solved_replays as u64;
            }
            if problem.failed_replays > 0 {
                updated.failure_count = problem.failed_replays as u64;
            }
            engine.upsert_abstraction(&updated)?;
            for idx in 0..problem.failed_replays {
                engine.record_prediction(&PredictionLedgerEntry {
                    id: format!("prediction::{}::failure::{idx}", problem.abstraction_id),
                    domain: "technology".into(),
                    source_kind: "retention_review".into(),
                    expression: "retention failure".into(),
                    predicted_answer: None,
                    predicted_transform: Some("semantic_grounding".into()),
                    predicted_mechanism: None,
                    expected_evidence: vec!["mechanism".into()],
                    actual_answer: None,
                    actual_transform: Some("semantic_grounding".into()),
                    actual_mechanism: Some("failure".into()),
                    observed_evidence: vec!["failure".into()],
                    solved: false,
                    surprise: 1.0,
                    abstraction_id: Some(problem.abstraction_id.into()),
                    transfer_opportunity_id: None,
                    created_at: chrono::Utc::now().to_rfc3339(),
                })?;
            }
            let _ = engine.retention_tick(32)?;
            let after = engine.abstraction(problem.abstraction_id)?.unwrap();
            if after.status == problem.expected_status {
                solved += 1;
            }
            per_item.push(AbstractionEvalItem {
                abstraction_id: problem.abstraction_id.into(),
                status_before: problem.status.clone(),
                status_after: after.status,
                solved_replays: problem.solved_replays,
                failed_replays: problem.failed_replays,
            });
        }

        Ok(AbstractionEvalReport {
            suite: "abstraction_suite_v1".into(),
            total: suite.len(),
            solved,
            per_item,
        })
    }
}

fn seed_grounded_eval_problem(db: &Db, problem: &GroundedEvalProblem) -> Result<()> {
    let learning_repo = LearningRepo::new(db);
    for artifact in problem.artifacts {
        learning_repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact.artifact_key.to_string(),
            domain: problem.domain.to_string(),
            source_kind: artifact.source_kind.to_string(),
            source_locator: format!("grounded-eval://{}", artifact.artifact_key),
            title: artifact.title.to_string(),
            verified: true,
            priority_boost: 0.8,
            reused_in_solving: 1,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.3,
            payload: serde_json::json!({ "text": artifact.text }),
        })?;
    }

    if !problem.prototypes.is_empty() {
        let latent = LatentMemory {
            prototypes: problem
                .prototypes
                .iter()
                .map(|proto| LatentPrototype {
                    domain: problem.domain.to_string(),
                    domain_family: problem.domain.to_string(),
                    representation_family: proto.representation_family.to_string(),
                    support: proto.support,
                    keywords: proto.keywords.iter().map(|kw| kw.to_string()).collect(),
                    average_confidence: 0.8,
                    learning_value: proto.learning_value,
                    transfer_value: proto.transfer_value,
                })
                .collect(),
        };
        learning_repo.save_snapshot("latent_memory", &serde_json::to_value(&latent)?)?;
    }

    if !problem.facts.is_empty() {
        let repo = WorldModelRepo::new(db);
        for seed in problem.facts {
            let mut fact = Fact::simple(problem.domain, seed.subject, seed.predicate);
            fact.value = seed.value.to_string();
            repo.upsert_fact(&fact)?;
        }
    }

    if !problem.causal_links.is_empty() {
        let repo = WorldModelRepo::new(db);
        for seed in problem.causal_links {
            repo.upsert_causal(&CausalLink {
                domain: problem.domain.to_string(),
                cause: seed.cause.to_string(),
                effect: seed.effect.to_string(),
                mechanism: seed.mechanism.to_string(),
                confidence: 0.85,
                evidence_count: 3,
                last_observed: None,
            })?;
        }
    }

    Ok(())
}

fn seed_transfer_eval_problem(db: &Db, problem: &TransferEvalProblem) -> Result<()> {
    let repo = AbstractionRepo::new(db);
    repo.upsert(&sample_eval_abstraction(
        problem.abstraction_id,
        AbstractionStatus::EvalVerified,
        problem.source_domain,
        problem.kind.clone(),
        problem.canonical_form,
    ))?;
    repo.upsert_transfer(&TransferOpportunity {
        id: format!("transfer-eval::{}", problem.abstraction_id),
        abstraction_id: problem.abstraction_id.to_string(),
        source_domain: problem.source_domain.to_string(),
        target_domain: problem.target_domain.to_string(),
        target_representation_family: problem.target_representation_family.to_string(),
        mapping: serde_json::json!({
            "structural_role": problem.structural_role,
        }),
        expected_invariants: vec!["value_preserved".into()],
        distance: TransferDistance::Mid,
        confidence: 0.8,
        status: "pending".into(),
        generated_from: "eval".into(),
        created_at: chrono::Utc::now().to_rfc3339(),
        last_attempt_at: None,
    })?;
    Ok(())
}

fn sample_eval_abstraction(
    abstraction_id: &str,
    status: AbstractionStatus,
    domain: &str,
    kind: AbstractionKind,
    canonical_form: &str,
) -> AbstractionRecord {
    AbstractionRecord {
        id: abstraction_id.to_string(),
        kind,
        status,
        origin: AbstractionOrigin::RuleInduction,
        canonical_form: canonical_form.to_string(),
        description: canonical_form.to_string(),
        domain: domain.to_string(),
        source_domains: vec![domain.to_string()],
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
        last_verified_at: Some(chrono::Utc::now().to_rfc3339()),
        last_transfer_at: None,
        last_used_at: None,
        payload: serde_json::json!({"canonical_form": canonical_form}),
    }
}

fn read_git_sha() -> Option<String> {
    // Best-effort: `git rev-parse --short HEAD` from the cwd. Quiet on
    // failure so eval still works in detached checkouts / CI tarballs.
    use std::process::Command;
    let out = Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8(out.stdout).ok()?.trim().to_string();
    if s.is_empty() {
        None
    } else {
        Some(s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suite_v1_parses_cleanly() {
        // No problem in the canonical suite should be a parse error — that
        // would silently inflate "unsolved" counts and corrupt the metric.
        let report = EvalRunner::new().run(SUITE_V1, None);
        assert_eq!(
            report.parse_errors,
            0,
            "suite contains unparseable items: {:?}",
            report
                .per_item
                .iter()
                .filter(|i| i.parse_error)
                .collect::<Vec<_>>()
        );
        assert_eq!(report.total, SUITE_V1.len());
    }

    #[test]
    fn base_tier_must_all_solve_today() {
        // The first 12 problems in SUITE_V1 are the regression-guard tier:
        // anything we ship MUST keep solving them all. If this fails, a
        // recent change broke a known capability — bisect, do not weaken
        // the suite.
        let report = EvalRunner::new().run(&SUITE_V1[..12], None);
        assert_eq!(
            report.solved,
            12,
            "base tier regressed: {:#?}",
            report
                .per_item
                .iter()
                .filter(|i| !i.solved)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn stretch_tier_has_at_least_one_unsolved_problem() {
        // The stretch tier is headroom for "real learning" claims. We
        // require that AT LEAST ONE stretch problem stay unsolved by
        // default_registry() alone — otherwise the suite no longer
        // falsifies learning (if everything already solves, induction
        // can't demonstrate a lift). Currently the distribution-heavy
        // problem `((P∧Q)∨(P∧R)) ∧ ((¬P)∨(Q∧R))` stays unsolved
        // because the registry has no distribution rule.
        //
        // If this ever becomes zero unsolved, add a genuinely harder
        // item in the same missing-rule family rather than silently
        // letting the suite become trivial.
        let report = EvalRunner::new().run(&SUITE_V1[12..], None);
        let unsolved = report.total - report.solved;
        assert!(
            unsolved >= 1,
            "stretch tier fully solved without induction — add a harder problem: {:#?}",
            report.per_item
        );
    }

    #[test]
    fn persist_writes_one_row() {
        let db = Db::open_in_memory().unwrap();
        let mut runner = EvalRunner::new();
        let report = runner.run_and_persist(&db).unwrap();
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM eval_runs", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
        assert_eq!(report.total, SUITE_V1.len());
    }

    #[test]
    fn eval_does_not_pollute_episodes() {
        // Eval must not write Episode rows, regardless of solve result.
        // This is the load-bearing property of "held-out".
        let db = Db::open_in_memory().unwrap();
        let mut runner = EvalRunner::new();
        let _ = runner.run_and_persist(&db).unwrap();
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0, "eval leaked into episodes table");
    }

    #[test]
    fn grounded_suite_v1_solves_all_cases_today() {
        let report = GroundedEvalRunner::new().run(GROUNDED_SUITE_V1).unwrap();
        assert_eq!(report.total, GROUNDED_SUITE_V1.len());
        assert_eq!(
            report.solved,
            GROUNDED_SUITE_V1.len(),
            "grounded suite regressed: {:#?}",
            report
                .per_item
                .iter()
                .filter(|item| !item.solved)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn grounded_eval_case_does_not_persist_episodes() {
        let db = Db::open_in_memory().unwrap();
        seed_grounded_eval_problem(&db, &GROUNDED_SUITE_V1[0]).unwrap();
        let report = SolveLoop::new()
            .run_grounded_eval_case(
                &db,
                &SolveItem::new(GROUNDED_SUITE_V1[0].expression)
                    .with_domain(GROUNDED_SUITE_V1[0].domain)
                    .with_source_kind("grounded_review"),
            )
            .unwrap();
        assert!(report.solved);
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 0, "grounded eval must not persist episode rows");
    }

    #[test]
    fn transfer_suite_v1_solves_seeded_cases() {
        let report = TransferEvalRunner::new().run(TRANSFER_SUITE_V1).unwrap();
        assert_eq!(report.total, TRANSFER_SUITE_V1.len());
        assert_eq!(
            report.solved,
            TRANSFER_SUITE_V1.len(),
            "{:#?}",
            report.per_item
        );
    }

    #[test]
    fn abstraction_suite_v1_updates_lifecycle() {
        let report = AbstractionEvalRunner::new()
            .run(ABSTRACTION_SUITE_V1)
            .unwrap();
        assert_eq!(report.total, ABSTRACTION_SUITE_V1.len());
        assert_eq!(
            report.solved,
            ABSTRACTION_SUITE_V1.len(),
            "{:#?}",
            report.per_item
        );
    }
}
