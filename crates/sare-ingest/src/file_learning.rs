use crate::heldout_mutation::{evaluate_variants, HeldoutReport};
use crate::import::{ImportReport, SectionReport};
use crate::CandidateGraph;
use anyhow::{Context, Result};
use chrono::Utc;
use sare_core::energy::EnergyEvaluator;
use sare_core::{default_registry, parse, BeamSearch, SearchConfig};
use sare_memory::{
    ArtifactRecord, CausalLink, ConceptFormationRepo, ConceptRule, Db, Fact, LearningRepo,
    LearningTask, WorldModelRepo,
};
use serde_json::{json, Value};
use std::collections::{hash_map::DefaultHasher, HashMap, HashSet};
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;
use tree_sitter::{Node, Parser};

#[derive(Debug, Clone)]
struct TaskCandidate {
    domain: String,
    expression: String,
    origin: String,
    expected: Option<String>,
}

#[derive(Debug, Clone)]
struct ProcedureCandidate {
    domain: String,
    name: String,
    steps: Vec<String>,
    origin: String,
}

#[derive(Debug, Clone)]
struct ValidationOutcome {
    parsed: bool,
    solved: bool,
    final_energy: Option<f64>,
    expansions: usize,
    heldout: HeldoutReport,
}

#[derive(Debug, Clone, Default)]
struct ConceptEvidence {
    support: i64,
    heldout_tests: usize,
    heldout_wins: usize,
}

const MAX_PENDING_GROUNDED_PER_DOMAIN: usize = 96;
const MAX_PENDING_GENERALIZATION_PER_DOMAIN: usize = 48;
const MAX_PENDING_UNCERTAINTY_PER_DOMAIN: usize = 32;
const MAX_PENDING_TRANSFER_PER_DOMAIN: usize = 24;

pub fn import_learning_file(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let source_kind = "file_learning";
    let file_key = format!(
        "file-learning::file::{:016x}",
        stable_hash(&path.display().to_string())
    );
    let repo = LearningRepo::new(db);
    let world = WorldModelRepo::new(db);
    let concepts = ConceptFormationRepo::new(db);

    let chunks = extract_text_chunks(path, &raw);
    let candidate_graph = CandidateGraph::from_chunks(path, &chunks);
    let mut report = ImportReport::default();
    let mut artifact_section = SectionReport {
        name: "file_learning_artifacts".into(),
        ..Default::default()
    };
    let mut task_section = SectionReport {
        name: "file_learning_tasks".into(),
        ..Default::default()
    };
    let mut fact_section = SectionReport {
        name: "file_learning_facts".into(),
        ..Default::default()
    };
    let mut concept_section = SectionReport {
        name: "file_learning_concepts".into(),
        ..Default::default()
    };
    let mut relation_section = SectionReport {
        name: "file_learning_relations".into(),
        ..Default::default()
    };
    let mut semantic_equivalence_section = SectionReport {
        name: "file_learning_semantic_equivalences".into(),
        ..Default::default()
    };
    let mut explanation_section = SectionReport {
        name: "file_learning_explanations".into(),
        ..Default::default()
    };
    let mut causal_section = SectionReport {
        name: "file_learning_causal_claims".into(),
        ..Default::default()
    };
    let mut procedure_section = SectionReport {
        name: "file_learning_procedures".into(),
        ..Default::default()
    };
    let mut analogy_section = SectionReport {
        name: "file_learning_analogies".into(),
        ..Default::default()
    };
    let mut inconsistency_section = SectionReport {
        name: "file_learning_inconsistencies".into(),
        ..Default::default()
    };

    let mut source_summary = json!({
        "path": path.display().to_string(),
        "chunks": chunks.len(),
        "candidate_graph": crate::graph_payload(&candidate_graph),
    });
    repo.upsert_artifact(&ArtifactRecord {
        artifact_key: file_key.clone(),
        domain: infer_domain_from_path(path),
        source_kind: source_kind.into(),
        source_locator: path.display().to_string(),
        title: format!(
            "Learned file {}",
            path.file_name().and_then(|v| v.to_str()).unwrap_or("input")
        ),
        verified: true,
        priority_boost: 0.6,
        reused_in_solving: 0,
        heldout_target_wins: 0,
        heldout_target_tests: 0,
        free_solve_gain: 0.0,
        payload: source_summary.clone(),
    })?;
    artifact_section.seen += 1;
    artifact_section.imported += 1;

    let mut seen_facts = HashSet::new();
    let mut seen_tasks = HashSet::new();
    let mut seen_causal = HashSet::new();
    let mut seen_procedures = HashSet::new();
    let mut concept_support: HashMap<(String, String, Vec<String>), ConceptEvidence> =
        HashMap::new();
    let mut verified_tasks = 0usize;
    let mut pending_tasks = 0usize;
    let mut heldout_tests = 0usize;
    let mut heldout_wins = 0usize;
    let mut domain_counts: HashMap<String, usize> = HashMap::new();

    for relation in &candidate_graph.relations {
        relation_section.seen += 1;
        let artifact_key = format!(
            "file-learning::relation::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}::{}",
                path.display(),
                relation.lhs,
                relation.relation,
                relation.rhs
            ))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: relation.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: format!("Relation {} {}", relation.lhs, relation.relation),
            verified: false,
            priority_boost: 0.3,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "relation",
                "lhs": relation.lhs,
                "relation": relation.relation,
                "rhs": relation.rhs,
                "confidence": relation.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "grounded_review",
            &relation.domain,
            MAX_PENDING_GROUNDED_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::relation::{:016x}", stable_hash(&artifact_key)),
                domain: relation.domain.clone(),
                expression: format!("{} {} {}", relation.lhs, relation.relation, relation.rhs),
                source_kind: "grounded_review".into(),
                artifact_key,
                suite_name: "semantic_relation_review".into(),
                priority: 1.9,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "semantic_relation_review",
                    "candidate_kind": "relation",
                    "lhs": relation.lhs,
                    "rhs": relation.rhs,
                }),
            })?;
        }
        relation_section.imported += 1;
    }

    for equivalence in &candidate_graph.semantic_equivalences {
        semantic_equivalence_section.seen += 1;
        let artifact_key = format!(
            "file-learning::semantic-equivalence::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}",
                path.display(),
                equivalence.left,
                equivalence.right
            ))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: equivalence.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: format!("{} {}", equivalence.left, equivalence.relation),
            verified: false,
            priority_boost: 0.34,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "semantic_equivalence",
                "left": equivalence.left,
                "right": equivalence.right,
                "relation": equivalence.relation,
                "confidence": equivalence.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "grounded_review",
            &equivalence.domain,
            MAX_PENDING_GROUNDED_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::equivalence::{:016x}", stable_hash(&artifact_key)),
                domain: equivalence.domain.clone(),
                expression: format!("{} == {}", equivalence.left, equivalence.right),
                source_kind: "grounded_review".into(),
                artifact_key,
                suite_name: "semantic_equivalence_review".into(),
                priority: 2.05,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "semantic_equivalence_review",
                    "candidate_kind": "semantic_equivalence",
                    "left": equivalence.left,
                    "right": equivalence.right,
                    "relation": equivalence.relation,
                }),
            })?;
        }
        semantic_equivalence_section.imported += 1;
    }

    for explanation in &candidate_graph.explanations {
        explanation_section.seen += 1;
        let artifact_key = format!(
            "file-learning::explanation::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}",
                path.display(),
                explanation.subject,
                explanation.explanation
            ))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: explanation.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: format!("{} {}", explanation.subject, explanation.marker),
            verified: false,
            priority_boost: 0.35,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "explanation",
                "subject": explanation.subject,
                "explanation": explanation.explanation,
                "marker": explanation.marker,
                "confidence": explanation.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "grounded_review",
            &explanation.domain,
            MAX_PENDING_GROUNDED_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::explanation::{:016x}", stable_hash(&artifact_key)),
                domain: explanation.domain.clone(),
                expression: format!(
                    "{} because {}",
                    explanation.subject, explanation.explanation
                ),
                source_kind: "grounded_review".into(),
                artifact_key,
                suite_name: "explanation_review".into(),
                priority: 2.1,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "explanation_review",
                    "candidate_kind": "explanation",
                    "subject": explanation.subject,
                    "explanation": explanation.explanation,
                }),
            })?;
        }
        explanation_section.imported += 1;
    }

    for claim in &candidate_graph.causal_claims {
        causal_section.seen += 1;
        let artifact_key = format!(
            "file-learning::causal::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}",
                path.display(),
                claim.cause,
                claim.effect
            ))
        );
        world.upsert_causal(&CausalLink {
            domain: claim.domain.clone(),
            cause: claim.cause.clone(),
            effect: claim.effect.clone(),
            mechanism: claim.mechanism.clone(),
            confidence: claim.confidence,
            evidence_count: 1,
            last_observed: Some(Utc::now()),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "uncertainty_reduction",
            &claim.domain,
            MAX_PENDING_UNCERTAINTY_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::causal::{:016x}", stable_hash(&artifact_key)),
                domain: claim.domain.clone(),
                expression: format!("{} causes {}", claim.cause, claim.effect),
                source_kind: "uncertainty_reduction".into(),
                artifact_key,
                suite_name: "causal_claim_review".into(),
                priority: 2.1,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "causal_claim_review",
                    "candidate_kind": "causal_claim",
                    "cause": claim.cause,
                    "effect": claim.effect,
                }),
            })?;
        }
        causal_section.imported += 1;
    }

    for procedure in &candidate_graph.procedures {
        procedure_section.seen += 1;
        let artifact_key = format!(
            "file-learning::procedure::{:016x}",
            stable_hash(&format!("{}::{:?}", path.display(), procedure.steps))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: procedure.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: procedure.name.clone(),
            verified: false,
            priority_boost: 0.28,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "procedure",
                "steps": procedure.steps,
                "confidence": procedure.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "concept_generalization",
            &procedure.domain,
            MAX_PENDING_GENERALIZATION_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::procedure::{:016x}", stable_hash(&artifact_key)),
                domain: procedure.domain.clone(),
                expression: procedure.steps.join(" then "),
                source_kind: "concept_generalization".into(),
                artifact_key,
                suite_name: "procedure_semantic_generalization".into(),
                priority: 2.0,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "procedure_semantic_generalization",
                    "candidate_kind": "procedure",
                    "procedure_name": procedure.name,
                }),
            })?;
        }
        procedure_section.imported += 1;
    }

    for analogy in &candidate_graph.analogies {
        analogy_section.seen += 1;
        let artifact_key = format!(
            "file-learning::analogy::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}",
                path.display(),
                analogy.source,
                analogy.target
            ))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: analogy.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: format!("{} {}", analogy.source, analogy.mapping),
            verified: false,
            priority_boost: 0.26,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "analogy",
                "source": analogy.source,
                "target": analogy.target,
                "mapping": analogy.mapping,
                "confidence": analogy.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "transfer_probe",
            &analogy.domain,
            MAX_PENDING_TRANSFER_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("semantic::analogy::{:016x}", stable_hash(&artifact_key)),
                domain: analogy.domain.clone(),
                expression: format!("{} is like {}", analogy.source, analogy.target),
                source_kind: "transfer_probe".into(),
                artifact_key,
                suite_name: "analogy_semantic_transfer".into(),
                priority: 2.15,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "analogy_semantic_transfer",
                    "candidate_kind": "analogy",
                    "source": analogy.source,
                    "target": analogy.target,
                }),
            })?;
        }
        analogy_section.imported += 1;
    }

    for inconsistency in &candidate_graph.inconsistencies {
        inconsistency_section.seen += 1;
        let artifact_key = format!(
            "file-learning::inconsistency::{:016x}",
            stable_hash(&format!(
                "{}::{}::{}",
                path.display(),
                inconsistency.left,
                inconsistency.right
            ))
        );
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: inconsistency.domain.clone(),
            source_kind: source_kind.into(),
            source_locator: path.display().to_string(),
            title: format!("Conflict {} vs {}", inconsistency.left, inconsistency.right),
            verified: false,
            priority_boost: 0.4,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "candidate_kind": "inconsistency",
                "left": inconsistency.left,
                "right": inconsistency.right,
                "reason": inconsistency.reason,
                "confidence": inconsistency.confidence,
            }),
        })?;
        if can_queue_source_domain_task(
            &repo,
            "uncertainty_reduction",
            &inconsistency.domain,
            MAX_PENDING_UNCERTAINTY_PER_DOMAIN,
        )? {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!(
                    "semantic::inconsistency::{:016x}",
                    stable_hash(&artifact_key)
                ),
                domain: inconsistency.domain.clone(),
                expression: format!(
                    "{} conflicts with {}",
                    inconsistency.left, inconsistency.right
                ),
                source_kind: "uncertainty_reduction".into(),
                artifact_key,
                suite_name: "inconsistency_resolution".into(),
                priority: 2.2,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "inconsistency_resolution",
                    "candidate_kind": "inconsistency",
                    "left": inconsistency.left,
                    "right": inconsistency.right,
                }),
            })?;
        }
        inconsistency_section.imported += 1;
    }

    for chunk in &chunks {
        for fact in extract_fact_candidates(path, chunk) {
            fact_section.seen += 1;
            let fact_key = format!(
                "{}::{}::{}::{}",
                fact.domain, fact.subject, fact.predicate, fact.key
            );
            if !seen_facts.insert(fact_key) {
                fact_section.skipped += 1;
                continue;
            }
            world.upsert_fact(&fact)?;
            fact_section.imported += 1;
        }

        for causal in extract_causal_candidates(path, chunk) {
            causal_section.seen += 1;
            let causal_key = format!("{}::{}::{}", causal.domain, causal.cause, causal.effect);
            if !seen_causal.insert(causal_key) {
                causal_section.skipped += 1;
                continue;
            }
            let artifact_key = format!(
                "file-learning::raw-causal::{:016x}",
                stable_hash(&format!(
                    "{}::{}::{}::{}",
                    path.display(),
                    causal.domain,
                    causal.cause,
                    causal.effect
                ))
            );
            repo.upsert_artifact(&ArtifactRecord {
                artifact_key: artifact_key.clone(),
                domain: causal.domain.clone(),
                source_kind: source_kind.into(),
                source_locator: path.display().to_string(),
                title: format!("{} causes {}", causal.cause, causal.effect),
                verified: false,
                priority_boost: 0.36,
                reused_in_solving: 0,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.0,
                payload: json!({
                    "candidate_kind": "raw_text_causal",
                    "cause": causal.cause,
                    "effect": causal.effect,
                    "mechanism": causal.mechanism,
                    "confidence": causal.confidence,
                    "origin": chunk,
                }),
            })?;
            world.upsert_causal(&causal)?;
            if can_queue_source_domain_task(
                &repo,
                "uncertainty_reduction",
                &causal.domain,
                MAX_PENDING_UNCERTAINTY_PER_DOMAIN,
            )? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!("semantic::raw-causal::{:016x}", stable_hash(&artifact_key)),
                    domain: causal.domain.clone(),
                    expression: format!("{} causes {}", causal.cause, causal.effect),
                    source_kind: "uncertainty_reduction".into(),
                    artifact_key,
                    suite_name: "raw_text_causal_review".into(),
                    priority: 2.18,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "raw_text_causal_review",
                        "candidate_kind": "causal_claim",
                        "cause": causal.cause,
                        "effect": causal.effect,
                        "mechanism": causal.mechanism,
                    }),
                })?;
            }
            causal_section.imported += 1;
        }

        for procedure in extract_procedure_candidates(chunk) {
            procedure_section.seen += 1;
            let procedure_key = format!(
                "{}::{}",
                procedure.domain,
                procedure.steps.join(" -> ").to_ascii_lowercase()
            );
            if !seen_procedures.insert(procedure_key) {
                procedure_section.skipped += 1;
                continue;
            }
            let artifact_key = format!(
                "file-learning::raw-procedure::{:016x}",
                stable_hash(&format!(
                    "{}::{}::{:?}",
                    path.display(),
                    procedure.domain,
                    procedure.steps
                ))
            );
            repo.upsert_artifact(&ArtifactRecord {
                artifact_key: artifact_key.clone(),
                domain: procedure.domain.clone(),
                source_kind: source_kind.into(),
                source_locator: path.display().to_string(),
                title: procedure.name.clone(),
                verified: false,
                priority_boost: 0.32,
                reused_in_solving: 0,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.0,
                payload: json!({
                    "candidate_kind": "raw_text_procedure",
                    "name": procedure.name,
                    "steps": procedure.steps,
                    "origin": procedure.origin,
                }),
            })?;
            if can_queue_source_domain_task(
                &repo,
                "grounded_review",
                &procedure.domain,
                MAX_PENDING_GROUNDED_PER_DOMAIN,
            )? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "semantic::raw-procedure::{:016x}",
                        stable_hash(&artifact_key)
                    ),
                    domain: procedure.domain.clone(),
                    expression: procedure.steps.join(" then "),
                    source_kind: "grounded_review".into(),
                    artifact_key,
                    suite_name: "raw_text_procedure_review".into(),
                    priority: 2.08,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "raw_text_procedure_review",
                        "candidate_kind": "procedure",
                        "procedure_name": procedure.name,
                        "steps": procedure.steps,
                    }),
                })?;
            }
            procedure_section.imported += 1;
        }

        for task in extract_task_candidates(chunk) {
            task_section.seen += 1;
            let normalized = normalize_expression(&task.domain, &task.expression);
            let dedupe_key = format!("{}::{normalized}", task.domain);
            if !seen_tasks.insert(dedupe_key) {
                task_section.skipped += 1;
                continue;
            }

            let validation = validate_candidate(&task.domain, &normalized);
            let artifact_key = format!(
                "file-learning::task::{:016x}",
                stable_hash(&format!("{}::{}", path.display(), normalized))
            );
            let priority_boost = base_priority_boost(&task.domain)
                + if validation.solved {
                    0.8
                } else if validation.parsed {
                    0.35
                } else {
                    0.0
                }
                + heldout_priority_boost(&validation);
            let artifact_verified = validation.solved && validation.heldout.promotion_ready();

            repo.upsert_artifact(&ArtifactRecord {
                artifact_key: artifact_key.clone(),
                domain: task.domain.clone(),
                source_kind: source_kind.into(),
                source_locator: format!("{}#{}", path.display(), task.origin),
                title: format!(
                    "Task from {}",
                    path.file_name().and_then(|v| v.to_str()).unwrap_or("file")
                ),
                verified: artifact_verified,
                priority_boost,
                reused_in_solving: if validation.solved { 1 } else { 0 },
                heldout_target_wins: validation.heldout.wins as i64,
                heldout_target_tests: validation.heldout.tests as i64,
                free_solve_gain: if validation.solved { 1.0 } else { 0.0 },
                payload: json!({
                    "expression": normalized,
                    "origin": task.origin,
                    "expected": task.expected,
                    "parsed": validation.parsed,
                    "solved": validation.solved,
                    "final_energy": validation.final_energy,
                    "expansions": validation.expansions,
                    "heldout_tests": validation.heldout.tests,
                    "heldout_wins": validation.heldout.wins,
                    "heldout_variants": validation.heldout.variants,
                    "path": path.display().to_string(),
                }),
            })?;
            artifact_section.seen += 1;
            artifact_section.imported += 1;
            heldout_tests += validation.heldout.tests;
            heldout_wins += validation.heldout.wins;

            if validation.parsed && !validation.solved {
                pending_tasks += 1;
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "file-task::{:016x}",
                        stable_hash(&format!("{}::{}", path.display(), normalized))
                    ),
                    domain: task.domain.clone(),
                    expression: normalized.clone(),
                    source_kind: source_kind.into(),
                    artifact_key: artifact_key.clone(),
                    suite_name: "file_learning".into(),
                    priority: priority_boost,
                    heldout: false,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "origin": task.origin,
                        "path": path.display().to_string(),
                    }),
                })?;
                task_section.imported += 1;
            } else if validation.parsed {
                task_section.imported += 1;
            } else {
                task_section.skipped += 1;
                continue;
            }

            *domain_counts.entry(task.domain.clone()).or_default() += 1;
            if artifact_verified {
                verified_tasks += 1;
                for (concept_name, chain) in concept_signals(&task.domain, &normalized) {
                    let evidence = concept_support
                        .entry((task.domain.clone(), concept_name, chain))
                        .or_default();
                    evidence.support += 1;
                    evidence.heldout_tests += validation.heldout.tests;
                    evidence.heldout_wins += validation.heldout.wins;
                }
            }
        }
    }

    let mut concept_promoted = 0usize;
    let mut concept_blocked = 0usize;
    for ((domain, concept_name, chain), evidence) in concept_support {
        concept_section.seen += 1;
        let pass_rate = if evidence.heldout_tests == 0 {
            1.0
        } else {
            evidence.heldout_wins as f64 / evidence.heldout_tests as f64
        };
        if evidence.support < 2 || pass_rate < 0.5 {
            concept_section.skipped += 1;
            concept_blocked += 1;
            continue;
        }
        concepts.upsert_concept(&ConceptRule {
            domain: domain.clone(),
            concept_name,
            transform_chain: chain,
            abstraction_level: 1,
            verified_count: evidence.support,
            state: "promoted".into(),
            heldout_wins: evidence.heldout_wins as i64,
            heldout_tests: evidence.heldout_tests as i64,
            cross_context_wins: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })?;
        concept_section.imported += 1;
        concept_promoted += 1;
    }

    for concept in &candidate_graph.concepts {
        concept_section.seen += 1;
        concepts.upsert_concept(&ConceptRule {
            domain: concept.domain.clone(),
            concept_name: concept.label.clone(),
            transform_chain: vec!["semantic_candidate".into()],
            abstraction_level: 1,
            verified_count: 1,
            state: "promoted".into(),
            heldout_wins: 0,
            heldout_tests: 0,
            cross_context_wins: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })?;
        concept_section.imported += 1;
    }

    let source_gain = if artifact_section.imported > 0 {
        (verified_tasks as f64 / artifact_section.imported as f64).clamp(0.15, 0.95)
    } else {
        0.15
    };
    repo.upsert_trainer_stat("source_expected_gain::file_learning", &json!(source_gain))?;
    for (domain, count) in domain_counts {
        let key = format!("domain_expected_gain::{domain}");
        let current = repo.trainer_stat_scalar(&key)?.unwrap_or(0.0);
        let learned = (count as f64 * 0.08).clamp(0.1, 0.9);
        repo.upsert_trainer_stat(&key, &json!(current.max(learned)))?;
    }

    source_summary["verified_tasks"] = json!(verified_tasks);
    source_summary["pending_tasks"] = json!(pending_tasks);
    source_summary["facts_imported"] = json!(fact_section.imported);
    source_summary["concepts_imported"] = json!(concept_section.imported);
    source_summary["concepts_promoted"] = json!(concept_promoted);
    source_summary["concepts_blocked"] = json!(concept_blocked);
    source_summary["heldout_tests"] = json!(heldout_tests);
    source_summary["heldout_wins"] = json!(heldout_wins);
    source_summary["relations_imported"] = json!(relation_section.imported);
    source_summary["semantic_equivalences_imported"] = json!(semantic_equivalence_section.imported);
    source_summary["explanations_imported"] = json!(explanation_section.imported);
    source_summary["causal_imported"] = json!(causal_section.imported);
    source_summary["procedures_imported"] = json!(procedure_section.imported);
    source_summary["analogies_imported"] = json!(analogy_section.imported);
    source_summary["inconsistencies_imported"] = json!(inconsistency_section.imported);
    repo.save_snapshot("file_learning_import", &source_summary)?;

    report.add_section(artifact_section);
    report.add_section(task_section);
    report.add_section(fact_section);
    report.add_section(concept_section);
    report.add_section(relation_section);
    report.add_section(semantic_equivalence_section);
    report.add_section(explanation_section);
    report.add_section(causal_section);
    report.add_section(procedure_section);
    report.add_section(analogy_section);
    report.add_section(inconsistency_section);
    Ok(report)
}

pub fn import_learning_folder(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let root = path.as_ref();
    let repo = LearningRepo::new(db);
    let mut report = ImportReport::default();
    let mut files_seen = 0usize;
    let mut files_imported = 0usize;
    let mut files_skipped = 0usize;

    for file in collect_learning_files(root)? {
        files_seen += 1;
        match import_learning_file(&file, db) {
            Ok(file_report) => {
                for section in file_report.sections {
                    report.add_section(section);
                }
                files_imported += 1;
            }
            Err(err) => {
                files_skipped += 1;
                tracing::warn!(path = %file.display(), error = %err, "skipping unreadable learning file");
            }
        }
    }

    report.add_section(SectionReport {
        name: "file_learning_folder".into(),
        seen: files_seen,
        imported: files_imported,
        skipped: files_skipped,
    });
    repo.save_snapshot(
        "file_learning_folder_import",
        &json!({
            "path": root.display().to_string(),
            "files_seen": files_seen,
            "files_imported": files_imported,
            "files_skipped": files_skipped,
            "records_seen": report.records_seen,
            "records_imported": report.records_imported,
            "records_skipped": report.records_skipped,
        }),
    )?;
    Ok(report)
}

pub fn build_candidate_graph_from_file(path: impl AsRef<Path>) -> Result<CandidateGraph> {
    let path = path.as_ref();
    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let chunks = extract_text_chunks(path, &raw);
    Ok(CandidateGraph::from_chunks(path, &chunks))
}

fn collect_learning_files(root: &Path) -> Result<Vec<std::path::PathBuf>> {
    let mut out = Vec::new();
    collect_learning_files_recursive(root, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_learning_files_recursive(root: &Path, out: &mut Vec<std::path::PathBuf>) -> Result<()> {
    if root.is_file() {
        if is_supported_learning_file(root) {
            out.push(root.to_path_buf());
        }
        return Ok(());
    }
    for entry in fs::read_dir(root).with_context(|| format!("read dir {}", root.display()))? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            collect_learning_files_recursive(&path, out)?;
        } else if is_supported_learning_file(&path) {
            out.push(path);
        }
    }
    Ok(())
}

fn is_supported_learning_file(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|ext| ext.to_str())
            .map(|ext| ext.to_ascii_lowercase()),
        Some(ext)
            if matches!(
                ext.as_str(),
                "md" | "txt" | "json" | "jsonl" | "csv" | "tsv" | "py" | "rs" | "js" | "ts"
            )
    )
}

fn extract_text_chunks(path: &Path, raw: &str) -> Vec<String> {
    match path
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "json" | "jsonl" => extract_json_chunks(raw),
        "csv" => extract_delimited_chunks(raw, ','),
        "tsv" => extract_delimited_chunks(raw, '\t'),
        "rs" => extract_rust_ast_chunks(raw),
        "py" | "js" | "ts" => extract_code_chunks(raw),
        "md" => extract_markdown_chunks(raw),
        _ => extract_plaintext_chunks(raw),
    }
}

fn extract_rust_ast_chunks(raw: &str) -> Vec<String> {
    let mut parser = Parser::new();
    if parser.set_language(tree_sitter_rust::language()).is_err() {
        return extract_code_chunks(raw);
    }
    let Some(tree) = parser.parse(raw, None) else {
        return extract_code_chunks(raw);
    };
    let mut out = Vec::new();
    walk_rust_tree(tree.root_node(), raw, &mut out);
    if out.is_empty() {
        extract_code_chunks(raw)
    } else {
        out
    }
}

fn walk_rust_tree(node: Node<'_>, source: &str, out: &mut Vec<String>) {
    match node.kind() {
        "function_item" => {
            let mut cursor = node.walk();
            let children: Vec<_> = node.children(&mut cursor).collect();
            if let Some(name) = children
                .into_iter()
                .find(|child| child.kind() == "identifier")
                .and_then(|child| child.utf8_text(source.as_bytes()).ok())
            {
                out.push(format!("{name} means rust function"));
            }
        }
        "const_item" | "let_declaration" => {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                if let Some(expr) = extract_rust_assignment_expression(text) {
                    out.push(expr);
                }
            }
        }
        "binary_expression" | "unary_expression" => {
            if let Ok(text) = node.utf8_text(source.as_bytes()) {
                let normalized = normalize_rust_expression(text);
                if looks_like_math_expression(&normalized)
                    || looks_like_logic_expression(&normalized)
                {
                    out.push(normalized);
                }
            }
        }
        _ => {}
    }

    let mut cursor = node.walk();
    let children: Vec<_> = node.children(&mut cursor).collect();
    for child in children {
        walk_rust_tree(child, source, out);
    }
}

fn extract_rust_assignment_expression(text: &str) -> Option<String> {
    let rhs = text.split('=').nth(1)?.trim();
    let rhs = rhs.trim_end_matches(';').trim();
    let normalized = normalize_rust_expression(rhs);
    if looks_like_math_expression(&normalized) || looks_like_logic_expression(&normalized) {
        Some(normalized)
    } else {
        None
    }
}

fn normalize_rust_expression(text: &str) -> String {
    text.replace("||", " OR ")
        .replace("&&", " AND ")
        .replace('!', " NOT ")
        .replace("true", "TRUE")
        .replace("false", "FALSE")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_json_chunks(raw: &str) -> Vec<String> {
    if raw.lines().count() > 1 {
        let mut lines = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
                let mut path = Vec::new();
                collect_json_strings(&value, &mut path, &mut lines);
            }
        }
        if !lines.is_empty() {
            return dedupe_learning_chunks(lines);
        }
    }
    serde_json::from_str::<Value>(raw)
        .map(|value| {
            let mut out = Vec::new();
            let mut path = Vec::new();
            collect_json_strings(&value, &mut path, &mut out);
            dedupe_learning_chunks(out)
        })
        .unwrap_or_else(|_| extract_plaintext_chunks(raw))
}

fn collect_json_strings(value: &Value, path: &mut Vec<String>, out: &mut Vec<String>) {
    match value {
        Value::String(text) => {
            if let Some(parent_key) = path.last() {
                if is_content_json_key(parent_key) {
                    push_semantic_text_chunks(out, text);
                } else if looks_like_semantic_text(text) {
                    push_semantic_text_chunks(out, text);
                }
            } else if looks_like_semantic_text(text) {
                push_semantic_text_chunks(out, text);
            }
        }
        Value::Number(_) | Value::Bool(_) => {}
        Value::Array(items) => {
            for item in items {
                collect_json_strings(item, path, out);
            }
        }
        Value::Object(map) => {
            for chunk in json_object_summary_chunks(map) {
                push_semantic_text_chunks(out, &chunk);
            }
            for (key, value) in map {
                let normalized_key = normalize_json_key(key);
                if should_ignore_json_subtree(&normalized_key) {
                    continue;
                }
                match value {
                    Value::String(_) | Value::Number(_) | Value::Bool(_) => {
                        if let Some(chunk) = json_kv_chunk(&normalized_key, value) {
                            push_semantic_text_chunks(out, &chunk);
                        }
                    }
                    _ => {
                        path.push(normalized_key);
                        collect_json_strings(value, path, out);
                        path.pop();
                    }
                }
            }
        }
        _ => {}
    }
}

fn extract_delimited_chunks(raw: &str, delim: char) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let cells: Vec<String> = line
            .split(delim)
            .map(str::trim)
            .filter(|cell| !cell.is_empty())
            .map(ToString::to_string)
            .collect();
        if cells.is_empty() {
            continue;
        }
        out.extend(cells.iter().cloned());
        if cells.len() >= 2 {
            let lhs = cells[0].trim();
            let rhs = cells[1].trim();
            if looks_like_math_expression(lhs) || looks_like_logic_expression(lhs) {
                out.push(format!("{lhs} = {rhs}"));
            } else if cells[0]
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == ' ')
            {
                out.push(format!("{lhs} means {rhs}"));
            }
        }
    }
    out
}

fn extract_markdown_chunks(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('|') && trimmed.matches('|').count() >= 2 {
            let cells: Vec<String> = trimmed
                .trim_matches('|')
                .split('|')
                .map(str::trim)
                .filter(|cell| !cell.is_empty() && !cell.chars().all(|ch| ch == '-'))
                .map(ToString::to_string)
                .collect();
            if cells.len() >= 2 {
                let lhs = &cells[0];
                let rhs = &cells[1];
                if looks_like_math_expression(lhs) || looks_like_logic_expression(lhs) {
                    out.push(format!("{lhs} = {rhs}"));
                } else {
                    out.push(format!("{lhs} means {rhs}"));
                }
                continue;
            }
        }
        out.extend(
            line.split(['.', '!', '?', ';'])
                .map(str::trim)
                .filter(|chunk| chunk.len() >= 3)
                .map(clean_markdown_prefixes),
        );
    }
    out
}

fn extract_code_chunks(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(signature_fact) = code_signature_chunk(trimmed) {
            out.push(signature_fact);
            continue;
        }
        if let Some(expr) = code_expression_chunk(trimmed) {
            out.push(expr);
            continue;
        }
        if trimmed.starts_with("//") || trimmed.starts_with('#') || trimmed.starts_with("///") {
            out.extend(extract_plaintext_chunks(
                trimmed.trim_start_matches('/').trim(),
            ));
        }
    }
    out
}

fn extract_plaintext_chunks(raw: &str) -> Vec<String> {
    raw.lines()
        .flat_map(|line| line.split(['.', '!', '?', ';']))
        .map(str::trim)
        .filter(|chunk| chunk.len() >= 3)
        .map(clean_markdown_prefixes)
        .filter(|chunk| !chunk.is_empty() && !is_noise_chunk(chunk))
        .collect()
}

fn clean_markdown_prefixes(text: &str) -> String {
    text.trim_start_matches('#')
        .trim_start_matches('-')
        .trim_start_matches('*')
        .trim()
        .to_string()
}

fn extract_fact_candidates(path: &Path, chunk: &str) -> Vec<Fact> {
    if is_noise_chunk(chunk) {
        return Vec::new();
    }
    let lower = chunk.to_ascii_lowercase();
    let pairs = [(" is ", "is"), (" are ", "are"), (" means ", "means")];
    for (needle, predicate) in pairs {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let subject = chunk[..lhs.len()].trim();
            let value = chunk[(lhs.len() + needle.len())..].trim();
            if subject.len() < 2
                || value.len() < 2
                || subject.len() > 140
                || value.len() > 220
                || is_noise_chunk(subject)
                || is_noise_chunk(value)
                || is_meta_reasoning_fragment(subject)
                || is_meta_reasoning_fragment(value)
                || looks_like_locator(subject)
                || looks_like_locator(value)
            {
                continue;
            }
            let mut fact = Fact::simple(infer_domain_from_text(chunk), subject, predicate);
            fact.value = value.to_string();
            fact.key = format!("{:016x}", stable_hash(chunk));
            fact.confidence = 0.62;
            fact.trust = 0.66;
            fact.evidence_for = 1;
            fact.strength = "file_ingest".into();
            fact.source = path.display().to_string();
            return vec![fact];
        }
    }
    Vec::new()
}

fn extract_causal_candidates(path: &Path, chunk: &str) -> Vec<CausalLink> {
    let trimmed = chunk.trim();
    if trimmed.len() < 8 || contains_worked_solution_scaffold(trimmed) {
        return Vec::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let domain = infer_domain_from_text(trimmed);
    let mut out = Vec::new();

    let mut push_link = |cause: &str, effect: &str, mechanism: &str, confidence: f64| {
        let cause = cause.trim().trim_matches(',').trim();
        let effect = effect.trim().trim_matches(',').trim();
        if cause.len() < 3
            || effect.len() < 3
            || cause == effect
            || cause.len() > 220
            || effect.len() > 220
            || is_noise_chunk(cause)
            || is_noise_chunk(effect)
            || is_meta_reasoning_fragment(cause)
            || is_meta_reasoning_fragment(effect)
        {
            return;
        }
        out.push(CausalLink {
            domain: domain.clone(),
            cause: cause.to_string(),
            effect: effect.to_string(),
            mechanism: format!("file_ingest::{mechanism}::{}", path.display()),
            confidence,
            evidence_count: 1,
            last_observed: Some(Utc::now()),
        });
    };

    if let Some((effect, _cause)) = lower.split_once(" because ") {
        push_link(
            &trimmed[(effect.len() + " because ".len())..],
            &trimmed[..effect.len()],
            "because",
            0.64,
        );
    }
    for (needle, mechanism, confidence) in [
        (" causes ", "causes", 0.66),
        (" leads to ", "leads_to", 0.64),
        (" results in ", "results_in", 0.64),
        (" produces ", "produces", 0.62),
        (" prevents ", "prevents", 0.61),
    ] {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let cause = &trimmed[..lhs.len()];
            let effect = &trimmed[(lhs.len() + needle.len())..];
            let effect = if mechanism == "prevents" {
                format!("not {}", effect.trim())
            } else {
                effect.to_string()
            };
            push_link(cause, &effect, mechanism, confidence);
        }
    }

    out
}

fn extract_procedure_candidates(chunk: &str) -> Vec<ProcedureCandidate> {
    let trimmed = chunk.trim();
    if trimmed.len() < 12 || contains_worked_solution_scaffold(trimmed) {
        return Vec::new();
    }
    let lower = trimmed.to_ascii_lowercase();
    let has_procedure_marker = [
        " first ",
        " then ",
        " next ",
        " finally ",
        " step 1",
        " step one",
        " to ",
    ]
    .iter()
    .any(|needle| lower.contains(needle));
    if !has_procedure_marker {
        return Vec::new();
    }

    let steps = split_procedure_steps(trimmed);
    if steps.len() < 2 {
        return Vec::new();
    }
    let name = procedure_name(trimmed, &steps);
    vec![ProcedureCandidate {
        domain: infer_domain_from_text(trimmed),
        name,
        steps,
        origin: trimmed.to_string(),
    }]
}

fn extract_task_candidates(chunk: &str) -> Vec<TaskCandidate> {
    let trimmed = chunk.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::new();
    if let Some(candidate) = parse_math_candidate(trimmed) {
        out.push(candidate);
    }
    if let Some(candidate) = parse_logic_candidate(trimmed) {
        out.push(candidate);
    }
    out
}

fn parse_math_candidate(text: &str) -> Option<TaskCandidate> {
    let cleaned = text.replace("=", " = ");
    let parts: Vec<&str> = cleaned.split('=').map(str::trim).collect();
    let expression = parts.first()?.trim();
    if !looks_like_math_expression(expression) {
        return None;
    }
    Some(TaskCandidate {
        domain: "mathematics".into(),
        expression: expression.to_string(),
        origin: text.to_string(),
        expected: parts
            .get(1)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
    })
}

fn parse_logic_candidate(text: &str) -> Option<TaskCandidate> {
    if !looks_like_logic_expression(text) {
        return None;
    }
    Some(TaskCandidate {
        domain: "logic".into(),
        expression: text.to_string(),
        origin: text.to_string(),
        expected: None,
    })
}

fn looks_like_math_expression(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 3 || trimmed.len() > 120 {
        return false;
    }
    if !trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || "+-*/^(). _=".contains(ch))
    {
        return false;
    }
    let has_operator = trimmed
        .char_indices()
        .any(|(idx, ch)| is_math_operator_char(trimmed, idx, ch));
    if !has_operator {
        return false;
    }
    let mut has_digit = false;
    let mut short_variable_tokens = 0usize;
    for token in trimmed
        .split(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_')
        .filter(|token| !token.is_empty())
    {
        if token.chars().any(|ch| ch.is_ascii_digit()) {
            has_digit = true;
            continue;
        }
        if token.len() == 1 {
            short_variable_tokens += 1;
            continue;
        }
        let lower = token.to_ascii_lowercase();
        if matches!(
            lower.as_str(),
            "sin" | "cos" | "tan" | "log" | "ln" | "exp" | "sqrt" | "abs" | "min" | "max" | "pi"
        ) {
            continue;
        }
        return false;
    }
    has_digit || short_variable_tokens >= 2
}

fn looks_like_logic_expression(text: &str) -> bool {
    text.contains("AND")
        || text.contains("OR")
        || text.contains("NOT")
        || text.contains(" and ")
        || text.contains(" or ")
        || text.contains(" not ")
        || text.contains("TRUE")
        || text.contains("FALSE")
}

fn validate_candidate(domain: &str, expression: &str) -> ValidationOutcome {
    let graph = match parse(expression) {
        Ok(graph) => graph,
        Err(_) => {
            return ValidationOutcome {
                parsed: false,
                solved: false,
                final_energy: None,
                expansions: 0,
                heldout: HeldoutReport::default(),
            };
        }
    };
    let evaluator = EnergyEvaluator::default();
    let registry = default_registry();
    let config = search_config_for_domain(domain);
    let summary = BeamSearch.search(&graph, &evaluator, &registry, &config);
    let heldout = evaluate_variants(domain, expression, &evaluator, &registry, &config);
    ValidationOutcome {
        parsed: true,
        solved: summary.solved,
        final_energy: Some(summary.final_energy.total()),
        expansions: summary.expansions,
        heldout,
    }
}

fn search_config_for_domain(domain: &str) -> SearchConfig {
    let mut cfg = SearchConfig::default();
    if domain == "logic" {
        cfg.beam_width = 8;
        cfg.max_depth = 12;
    } else {
        cfg.beam_width = 6;
        cfg.max_depth = 10;
    }
    cfg
}

fn concept_signals(domain: &str, expression: &str) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    match domain {
        "mathematics" => {
            if expression.contains('+') {
                out.push((
                    "file_pattern::addition".into(),
                    vec!["simplify_constants".into()],
                ));
            }
            if expression.contains('*') {
                out.push((
                    "file_pattern::multiplication".into(),
                    vec!["combine_factors".into()],
                ));
            }
            if expression.contains('/') {
                out.push((
                    "file_pattern::division".into(),
                    vec!["reduce_fraction".into()],
                ));
            }
        }
        "logic" => {
            if expression.contains("and") {
                out.push((
                    "file_pattern::conjunction".into(),
                    vec!["fold_boolean".into()],
                ));
            }
            if expression.contains("or") {
                out.push((
                    "file_pattern::disjunction".into(),
                    vec!["fold_boolean".into()],
                ));
            }
            if expression.contains("not") {
                out.push((
                    "file_pattern::negation".into(),
                    vec!["double_negation".into()],
                ));
            }
        }
        "technology" => {
            if expression.contains("return") {
                out.push((
                    "file_pattern::return_expression".into(),
                    vec!["inspect_code_path".into()],
                ));
            }
        }
        _ => {}
    }
    out
}

fn base_priority_boost(domain: &str) -> f64 {
    match domain {
        "mathematics" | "logic" => 1.2,
        "technology" => 0.8,
        _ => 0.4,
    }
}

fn heldout_priority_boost(validation: &ValidationOutcome) -> f64 {
    if validation.heldout.tests == 0 {
        return 0.0;
    }
    validation.heldout.pass_rate() * 0.9
}

fn normalize_expression(domain: &str, expression: &str) -> String {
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

fn infer_domain_from_path(path: &Path) -> String {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| match ext.to_ascii_lowercase().as_str() {
            "md" | "txt" => "knowledge".to_string(),
            "json" | "jsonl" | "csv" | "tsv" => "dataset".to_string(),
            "py" | "rs" | "js" | "ts" => "technology".to_string(),
            _ => "knowledge".to_string(),
        })
        .unwrap_or_else(|| "knowledge".into())
}

fn infer_domain_from_text(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if looks_like_math_expression(text) {
        "mathematics".into()
    } else if text.contains(" and ") || text.contains(" or ") || text.contains(" not ") {
        "logic".into()
    } else if [
        "pressure",
        "temperature",
        "force",
        "velocity",
        "acceleration",
        "gas",
        "motion",
        "energy",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "physics".into()
    } else if [
        "reaction", "molecule", "compound", "acid", "base", "solute", "solvent", "atom",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "chemistry".into()
    } else if [
        "function", "variable", "memory", "borrow", "compile", "thread", "program", "sensor",
        "probe",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "technology".into()
    } else {
        "knowledge".into()
    }
}

fn is_math_operator_char(text: &str, idx: usize, ch: char) -> bool {
    match ch {
        '+' | '*' | '/' | '^' | '=' => true,
        '-' => {
            let bytes = text.as_bytes();
            let prev = idx
                .checked_sub(1)
                .and_then(|pos| bytes.get(pos))
                .copied()
                .map(char::from);
            let next = bytes.get(idx + 1).copied().map(char::from);
            matches!(
                (prev, next),
                (Some(left), Some(right))
                    if (left.is_ascii_whitespace() || left.is_ascii_digit() || left == ')')
                        && (right.is_ascii_whitespace()
                            || right.is_ascii_digit()
                            || right.is_ascii_alphabetic()
                            || right == '(')
            )
        }
        _ => false,
    }
}

fn split_procedure_steps(text: &str) -> Vec<String> {
    let mut normalized = format!(" {text} ");
    for marker in [
        ", first ",
        " first ",
        ", then ",
        " then ",
        ", next ",
        " next ",
        ", finally ",
        " finally ",
        " after that ",
        " step 1 ",
        " step one ",
        " -> ",
    ] {
        normalized = normalized.replace(marker, " | ");
    }
    normalized
        .split('|')
        .map(normalize_procedure_step)
        .filter(|step| step.len() >= 4)
        .collect()
}

fn normalize_procedure_step(step: &str) -> String {
    step.trim()
        .trim_matches(',')
        .trim_matches(':')
        .trim_start_matches("to ")
        .trim_start_matches("first ")
        .trim_start_matches("then ")
        .trim_start_matches("next ")
        .trim_start_matches("finally ")
        .trim_start_matches("step 1 ")
        .trim_start_matches("step one ")
        .trim()
        .to_string()
}

fn procedure_name(text: &str, steps: &[String]) -> String {
    let lower = text.to_ascii_lowercase();
    if let Some(idx) = lower.find(" first ") {
        let prefix = text[..idx].trim().trim_matches(',').trim();
        if !prefix.is_empty() {
            return prefix.to_string();
        }
    }
    if let Some(first) = steps.first() {
        format!("Procedure: {first}")
    } else {
        "Procedure".into()
    }
}

fn json_kv_chunk(key: &str, value: &Value) -> Option<String> {
    if should_skip_json_scalar_key(key) {
        return None;
    }
    match value {
        Value::String(text) => {
            let compact = compact_semantic_field(text)?;
            if is_content_json_key(key) {
                Some(compact)
            } else if is_semantic_json_key(key) {
                Some(format!("{} means {}", key.replace('_', " "), compact))
            } else {
                None
            }
        }
        Value::Number(number) => is_numeric_signal_key(key)
            .then(|| format!("{} means {}", key.replace('_', " "), number)),
        Value::Bool(flag) => {
            is_boolean_signal_key(key).then(|| format!("{} means {}", key.replace('_', " "), flag))
        }
        _ => None,
    }
}

fn json_object_summary_chunks(map: &serde_json::Map<String, Value>) -> Vec<String> {
    let mut out = Vec::new();
    if let (Some(cause), Some(effect)) = (
        json_string_field(map, &["cause", "trigger", "input"]),
        json_string_field(map, &["effect", "outcome", "result"]),
    ) {
        if let Some(mechanism) = json_string_field(map, &["mechanism", "rationale", "because"]) {
            out.push(format!("{cause} causes {effect} because {mechanism}"));
        } else {
            out.push(format!("{cause} causes {effect}"));
        }
    }
    if let (Some(term), Some(definition)) = (
        json_string_field(map, &["term", "concept", "name", "title"]),
        json_string_field(
            map,
            &["definition", "description", "summary", "explanation"],
        ),
    ) {
        out.push(format!("{term} means {definition}"));
    }
    if let (Some(question), Some(answer)) = (
        json_string_field(map, &["question", "prompt"]),
        json_string_field(map, &["answer", "response"]),
    ) {
        out.push(format!("{question} means {answer}"));
    }
    out
}

fn json_string_field(map: &serde_json::Map<String, Value>, keys: &[&str]) -> Option<String> {
    for key in keys {
        let value = map.get(*key)?;
        if let Value::String(text) = value {
            if let Some(compact) = compact_semantic_field(text) {
                return Some(compact);
            }
        }
    }
    None
}

fn normalize_json_key(key: &str) -> String {
    key.trim().to_ascii_lowercase().replace(['-', ' '], "_")
}

fn should_ignore_json_subtree(key: &str) -> bool {
    matches!(
        key,
        "metadata"
            | "seo"
            | "frontmatter"
            | "front_matter"
            | "theme"
            | "layout"
            | "navigation"
            | "nav"
            | "menu"
            | "footer"
            | "header"
            | "sidebar"
            | "table_of_contents"
            | "toc"
            | "breadcrumbs"
            | "assets"
            | "styles"
            | "style"
            | "scripts"
            | "script"
            | "headers"
            | "cookies"
            | "analytics"
            | "tracking"
            | "social"
    )
}

fn should_skip_json_scalar_key(key: &str) -> bool {
    matches!(
        key,
        "id" | "uuid"
            | "slug"
            | "path"
            | "file"
            | "filename"
            | "url"
            | "uri"
            | "href"
            | "src"
            | "image"
            | "icon"
            | "avatar"
            | "generator"
            | "template"
            | "class"
            | "css"
            | "js"
            | "etag"
            | "sha"
            | "hash"
            | "checksum"
            | "created_at"
            | "updated_at"
            | "published_at"
            | "timestamp"
    )
}

fn is_content_json_key(key: &str) -> bool {
    matches!(
        key,
        "content"
            | "body"
            | "text"
            | "problem"
            | "problem_statement"
            | "statement"
            | "solution"
            | "summary"
            | "description"
            | "details"
            | "detail"
            | "abstract"
            | "excerpt"
            | "notes"
            | "note"
            | "explanation"
            | "passage"
            | "mechanism"
    )
}

fn is_semantic_json_key(key: &str) -> bool {
    is_content_json_key(key)
        || matches!(
            key,
            "title"
                | "headline"
                | "caption"
                | "label"
                | "term"
                | "concept"
                | "definition"
                | "question"
                | "answer"
                | "final_answer"
                | "prompt"
                | "cause"
                | "effect"
                | "result"
                | "outcome"
                | "rationale"
                | "invariant"
                | "constraint"
                | "rule"
                | "claim"
                | "conclusion"
                | "observation"
                | "evidence"
        )
}

fn is_numeric_signal_key(key: &str) -> bool {
    matches!(
        key,
        "score"
            | "confidence"
            | "probability"
            | "priority"
            | "difficulty"
            | "weight"
            | "expected"
            | "result"
    )
}

fn is_boolean_signal_key(key: &str) -> bool {
    matches!(
        key,
        "verified" | "supported" | "resolved" | "active" | "enabled"
    )
}

fn push_semantic_text_chunks(out: &mut Vec<String>, text: &str) {
    let normalized = normalize_semantic_text(text);
    if normalized.is_empty() {
        return;
    }
    if normalized.len() > 240 {
        for chunk in extract_plaintext_chunks(&normalized) {
            if let Some(compact) = compact_semantic_field(&chunk) {
                out.push(compact);
            }
        }
    } else if let Some(compact) = compact_semantic_field(&normalized) {
        out.push(compact);
    }
}

fn normalize_semantic_text(text: &str) -> String {
    text.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

fn dedupe_learning_chunks(chunks: Vec<String>) -> Vec<String> {
    let mut seen = HashSet::new();
    chunks
        .into_iter()
        .map(|chunk| normalize_semantic_text(&chunk))
        .filter(|chunk| !chunk.is_empty() && !is_noise_chunk(chunk))
        .filter(|chunk| seen.insert(chunk.clone()))
        .collect()
}

fn looks_like_semantic_text(text: &str) -> bool {
    let Some(normalized) = compact_semantic_field(text) else {
        return false;
    };
    normalized.contains(' ')
        || normalized.contains(" is ")
        || normalized.contains(" are ")
        || normalized.contains(" means ")
        || normalized.contains(" causes ")
        || normalized.contains(" because ")
}

fn looks_like_locator(text: &str) -> bool {
    let trimmed = text.trim();
    trimmed.starts_with("http://")
        || trimmed.starts_with("https://")
        || trimmed.starts_with("www.")
        || trimmed.starts_with('/')
        || trimmed.starts_with("./")
        || trimmed.starts_with("../")
        || (trimmed.contains('/')
            && !trimmed.contains(' ')
            && trimmed
                .chars()
                .any(|ch| ch == '.' || ch == '_' || ch == '-'))
}

fn is_noise_chunk(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if looks_like_math_expression(trimmed) || looks_like_logic_expression(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if looks_like_locator(trimmed) {
        return true;
    }
    if contains_worked_solution_scaffold(trimmed) || is_meta_reasoning_fragment(trimmed) {
        return true;
    }
    if [
        "powered by",
        "all rights reserved",
        "copyright",
        "toggle navigation",
        "skip to content",
        "just a moment",
        "enable javascript",
        "cookies to continue",
        "table of contents",
        "read more",
        "sign in",
        "log in",
        "menu",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return true;
    }
    if matches!(
        lower.as_str(),
        "home" | "about" | "tags" | "archives" | "next" | "previous"
    ) {
        return true;
    }
    let alpha_count = trimmed
        .chars()
        .filter(|ch| ch.is_ascii_alphabetic())
        .count();
    if alpha_count == 0 && !trimmed.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    if trimmed.len() <= 4 && alpha_count <= 2 {
        return true;
    }
    false
}

fn compact_semantic_field(text: &str) -> Option<String> {
    let normalized = normalize_semantic_text(text);
    if normalized.is_empty()
        || looks_like_locator(&normalized)
        || contains_worked_solution_scaffold(&normalized)
    {
        return None;
    }
    if normalized.len() <= 220 && !is_noise_chunk_without_scaffold(&normalized) {
        return Some(normalized);
    }
    for sentence in normalized
        .split_terminator(['.', '!', '?'])
        .map(str::trim)
        .filter(|sentence| sentence.len() >= 16)
    {
        if sentence.len() <= 220
            && !is_noise_chunk_without_scaffold(sentence)
            && !contains_worked_solution_scaffold(sentence)
            && !is_meta_reasoning_fragment(sentence)
        {
            return Some(sentence.to_string());
        }
    }
    None
}

fn contains_worked_solution_scaffold(text: &str) -> bool {
    let lower = normalize_semantic_text(text).to_ascii_lowercase();
    if lower.starts_with("solution means ") || lower.starts_with("problem means ") {
        return true;
    }
    [
        "problem statement",
        "solution strategy",
        "step-by-step solution",
        "step by step solution",
        "final answer",
        "key variables and constraints",
        "rewrite the problem in clear terms",
        "highlight key variables and constraints",
        "show each mathematical step",
        "include intermediate calculations",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn is_meta_reasoning_fragment(text: &str) -> bool {
    let lower = normalize_semantic_text(text).to_ascii_lowercase();
    [
        "we will ",
        "we need to ",
        "we observe ",
        "consider the expansion",
        "relevant formulas",
        "verify that ",
        "to verify the answer",
        "the problem asks us to",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle) || lower.contains(needle))
}

fn is_noise_chunk_without_scaffold(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    if looks_like_math_expression(trimmed) || looks_like_logic_expression(trimmed) {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if looks_like_locator(trimmed) {
        return true;
    }
    if [
        "powered by",
        "all rights reserved",
        "copyright",
        "toggle navigation",
        "skip to content",
        "just a moment",
        "enable javascript",
        "cookies to continue",
        "table of contents",
        "read more",
        "sign in",
        "log in",
        "menu",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return true;
    }
    if matches!(
        lower.as_str(),
        "home" | "about" | "tags" | "archives" | "next" | "previous"
    ) {
        return true;
    }
    let alpha_count = trimmed
        .chars()
        .filter(|ch| ch.is_ascii_alphabetic())
        .count();
    if alpha_count == 0 && !trimmed.chars().any(|ch| ch.is_ascii_digit()) {
        return true;
    }
    if trimmed.len() <= 4 && alpha_count <= 2 {
        return true;
    }
    false
}

fn code_signature_chunk(line: &str) -> Option<String> {
    let patterns = ["fn ", "def ", "function "];
    for pattern in patterns {
        if let Some(rest) = line.strip_prefix(pattern) {
            let name = rest
                .split(['(', ' ', '<'])
                .next()
                .unwrap_or_default()
                .trim();
            if !name.is_empty() {
                return Some(format!("{name} means function {}", line.trim()));
            }
        }
    }
    None
}

fn code_expression_chunk(line: &str) -> Option<String> {
    let candidates = ["return ", "let ", "const ", "var ", "="];
    for marker in candidates {
        if let Some(rest) = line.split_once(marker).map(|(_, rhs)| rhs.trim()) {
            let expr = rest
                .trim_end_matches(';')
                .trim_end_matches('{')
                .trim()
                .trim_start_matches('=')
                .trim();
            if looks_like_math_expression(expr) || looks_like_logic_expression(expr) {
                return Some(expr.to_string());
            }
        }
    }
    None
}

fn can_queue_source_domain_task(
    repo: &LearningRepo<'_>,
    source_kind: &str,
    domain: &str,
    cap: usize,
) -> Result<bool> {
    let pending = repo.pending_tasks_by_source(source_kind, 512)?;
    let count = pending.iter().filter(|task| task.domain == domain).count();
    Ok(count < cap)
}

fn stable_hash(input: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    input.hash(&mut hasher);
    hasher.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{Db, LearningRepo, WorldModelRepo};
    use tempfile::{Builder, NamedTempFile, TempDir};

    #[test]
    fn imports_tasks_facts_and_concepts_from_markdown() {
        let file = NamedTempFile::new().unwrap();
        fs::write(
            file.path(),
            "# Notes\n2 + 2\n3 + 4\n5 + 6\nWater is wet.\nFire is hot.\nA OR (NOT A)\n",
        )
        .unwrap();
        let db = Db::open_in_memory().unwrap();

        let report = import_learning_file(file.path(), &db).unwrap();

        assert!(report.records_imported >= 5);
        assert!(WorldModelRepo::new(&db).fact_count().unwrap() >= 2);
        assert!(ConceptFormationRepo::new(&db).concept_count().unwrap() >= 1);
        assert!(LearningRepo::new(&db)
            .latest_snapshot("file_learning_import")
            .unwrap()
            .is_some());
    }

    #[test]
    fn imports_code_and_table_signals_with_heldout_stats() {
        let code = Builder::new().suffix(".rs").tempfile().unwrap();
        fs::write(
            code.path(),
            "fn add(a: i64, b: i64) -> i64 { 2 + 2 }\nconst ALWAYS: bool = true || !false;\n",
        )
        .unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_learning_file(code.path(), &db).unwrap();
        assert!(report.records_imported >= 3);
        let snapshot = LearningRepo::new(&db)
            .latest_snapshot("file_learning_import")
            .unwrap()
            .unwrap();
        assert!(
            snapshot.payload["heldout_tests"]
                .as_u64()
                .unwrap_or_default()
                >= 1
        );

        let table = Builder::new().suffix(".csv").tempfile().unwrap();
        fs::write(
            table.path(),
            "expr,result\n2 + 2,4\n3 + 3,6\nA OR (NOT A),true\n",
        )
        .unwrap();
        let report = import_learning_file(table.path(), &db).unwrap();
        assert!(report.records_imported >= 4);
    }

    #[test]
    fn concept_promotion_records_gate_outcomes() {
        let file = NamedTempFile::new().unwrap();
        fs::write(file.path(), "2 + 2\n3 + 3\n4 + 4\n").unwrap();
        let db = Db::open_in_memory().unwrap();
        import_learning_file(file.path(), &db).unwrap();
        let snapshot = LearningRepo::new(&db)
            .latest_snapshot("file_learning_import")
            .unwrap()
            .unwrap();
        assert!(
            snapshot.payload["concepts_promoted"]
                .as_u64()
                .unwrap_or_default()
                >= 1
        );
        assert!(snapshot.payload.get("concepts_blocked").is_some());
    }

    #[test]
    fn imports_raw_text_causal_and_procedural_structure() {
        let file = NamedTempFile::new().unwrap();
        fs::write(
            file.path(),
            "Heating gas causes pressure to increase.\nTo calibrate the sensor, first clean the probe, then connect power, finally record baseline.\n",
        )
        .unwrap();
        let db = Db::open_in_memory().unwrap();

        let report = import_learning_file(file.path(), &db).unwrap();

        assert!(report.records_imported >= 2);
        let causal_links = WorldModelRepo::new(&db)
            .causal_links_for_domain("physics")
            .unwrap();
        assert!(causal_links.iter().any(|link| {
            link.cause.contains("Heating gas") && link.effect.contains("pressure to increase")
        }));

        let pending = LearningRepo::new(&db).pending_learning_tasks(200).unwrap();
        assert!(pending.iter().any(|task| {
            task.source_kind == "grounded_review"
                && task
                    .expression
                    .contains("clean the probe then connect power")
        }));
    }

    #[test]
    fn imports_learning_folder_recursively() {
        let dir = TempDir::new().unwrap();
        let nested = dir.path().join("nested");
        fs::create_dir_all(&nested).unwrap();
        fs::write(dir.path().join("notes.md"), "2 + 2\nWater is wet.\n").unwrap();
        fs::write(nested.join("logic.csv"), "expr,result\nA OR (NOT A),true\n").unwrap();
        fs::write(nested.join("ignore.bin"), [0_u8, 1_u8, 2_u8]).unwrap();
        let db = Db::open_in_memory().unwrap();

        let report = import_learning_folder(dir.path(), &db).unwrap();

        assert!(report.records_imported >= 4);
        let snapshot = LearningRepo::new(&db)
            .latest_snapshot("file_learning_folder_import")
            .unwrap()
            .unwrap();
        assert_eq!(
            snapshot.payload["files_imported"]
                .as_u64()
                .unwrap_or_default(),
            2
        );
    }

    #[test]
    fn json_chunks_skip_metadata_and_keep_semantic_content() {
        let raw = r#"{
            "title": "Universal Scalability Law",
            "url": "https://example.com/usl",
            "generator": "Hydejack v9.1.6",
            "nav": ["Home", "Tags", "Archives"],
            "content": "Increasing concurrency improves throughput only until coordination cost dominates. At high concurrency, contention and crosstalk reduce throughput."
        }"#;

        let chunks = extract_json_chunks(raw);

        assert!(chunks
            .iter()
            .any(|chunk| chunk.contains("coordination cost dominates")));
        assert!(!chunks.iter().any(|chunk| chunk.contains("Hydejack")));
        assert!(!chunks.iter().any(|chunk| chunk.contains("https://")));
        assert!(!chunks
            .iter()
            .any(|chunk| chunk == "Home" || chunk == "Tags" || chunk == "Archives"));
    }

    #[test]
    fn json_chunks_promote_structured_causal_records() {
        let raw = r#"{
            "cause": "Increasing concurrency",
            "effect": "throughput drops at high load",
            "mechanism": "coordination cost grows quadratically"
        }"#;

        let chunks = extract_json_chunks(raw);

        assert!(chunks.iter().any(|chunk| {
            chunk.contains("Increasing concurrency causes throughput drops at high load because coordination cost grows quadratically")
        }));
    }

    #[test]
    fn math_detection_rejects_hyphenated_prose() {
        assert!(!looks_like_math_expression("well-known coordination cost"));
        assert_eq!(
            infer_domain_from_text("Powered by Hydejack theme"),
            "knowledge"
        );
        assert!(looks_like_math_expression("2 + 2"));
    }

    #[test]
    fn json_chunks_keep_problem_and_solution_fields() {
        let raw = r#"{
            "problem": "Solve 2 + 2 = 4.",
            "solution": "First combine constants. The result is 4.",
            "metrics": {"length": 42, "has_latex": false}
        }"#;

        let chunks = extract_json_chunks(raw);

        assert!(chunks.iter().any(|chunk| chunk.contains("Solve 2 + 2 = 4")));
        assert!(chunks
            .iter()
            .any(|chunk| chunk.contains("First combine constants")));
        assert!(!chunks.iter().any(|chunk| chunk.contains("length means 42")));
    }

    #[test]
    fn json_chunks_drop_worked_solution_scaffolding() {
        let raw = "{\n\
            \"solution\": \"### 1. Problem Statement Solve x. Solution Strategy: We will solve for y and then convert back to x. Final Answer: 4\",\n\
            \"problem\": \"A retry policy must distinguish transient failures from deterministic validation failures.\"\n\
        }";

        let chunks = extract_json_chunks(raw);

        assert!(chunks
            .iter()
            .any(|chunk| chunk.contains("retry policy must distinguish transient failures")));
        assert!(!chunks
            .iter()
            .any(|chunk| chunk.contains("Solution Strategy")));
        assert!(!chunks.iter().any(|chunk| chunk.contains("Final Answer")));
    }
}
