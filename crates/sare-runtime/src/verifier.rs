use anyhow::Result;
use chrono::Utc;
use sare_ingest::{
    CandidateAnalogy, CandidateCausalClaim, CandidateConcept, CandidateExplanation, CandidateGraph,
    CandidateInconsistency, CandidateProcedure, CandidateRelation, CandidateSemanticEquivalence,
};
use sare_memory::{
    ArtifactRecord, CausalLink, ConceptFormationRepo, ConceptRule, Db, LearningRepo, WorldModelRepo,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct VerificationBucket {
    pub seen: usize,
    pub verified: usize,
    pub blocked: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct VerificationSummary {
    pub relations: VerificationBucket,
    pub semantic_equivalences: VerificationBucket,
    pub explanations: VerificationBucket,
    pub causal_claims: VerificationBucket,
    pub procedures: VerificationBucket,
    pub analogies: VerificationBucket,
    pub inconsistencies: VerificationBucket,
    pub concepts: VerificationBucket,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerificationReport {
    pub source_path: String,
    pub source_kind: String,
    pub summary: VerificationSummary,
    pub details: VerificationDetails,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct VerificationDetails {
    pub verified_relations: Vec<serde_json::Value>,
    pub blocked_relations: Vec<serde_json::Value>,
    pub verified_semantic_equivalences: Vec<serde_json::Value>,
    pub blocked_semantic_equivalences: Vec<serde_json::Value>,
    pub verified_explanations: Vec<serde_json::Value>,
    pub blocked_explanations: Vec<serde_json::Value>,
    pub verified_causal_claims: Vec<serde_json::Value>,
    pub blocked_causal_claims: Vec<serde_json::Value>,
    pub verified_procedures: Vec<serde_json::Value>,
    pub blocked_procedures: Vec<serde_json::Value>,
    pub verified_analogies: Vec<serde_json::Value>,
    pub blocked_analogies: Vec<serde_json::Value>,
    pub verified_inconsistencies: Vec<serde_json::Value>,
    pub blocked_inconsistencies: Vec<serde_json::Value>,
    pub verified_concepts: Vec<serde_json::Value>,
    pub blocked_concepts: Vec<serde_json::Value>,
}

#[derive(Debug, Clone, Default)]
pub struct CandidateVerifier;

impl CandidateVerifier {
    pub fn verify_graph(&self, db: &Db, graph: &CandidateGraph) -> Result<VerificationReport> {
        let mut summary = VerificationSummary::default();
        let mut details = VerificationDetails::default();

        for relation in &graph.relations {
            summary.relations.seen += 1;
            if self.verify_relation(db, relation)? {
                self.apply_relation_feedback(db, graph, relation, true)?;
                self.save_event(
                    db,
                    "relation",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": relation.domain,
                        "lhs": relation.lhs,
                        "relation": relation.relation,
                        "rhs": relation.rhs,
                    }),
                )?;
                summary.relations.verified += 1;
                details.verified_relations.push(json!({
                    "domain": relation.domain,
                    "lhs": relation.lhs,
                    "relation": relation.relation,
                    "rhs": relation.rhs,
                }));
            } else {
                self.apply_relation_feedback(db, graph, relation, false)?;
                self.save_event(
                    db,
                    "relation",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": relation.domain,
                        "lhs": relation.lhs,
                        "relation": relation.relation,
                        "rhs": relation.rhs,
                    }),
                )?;
                summary.relations.blocked += 1;
                details.blocked_relations.push(json!({
                    "domain": relation.domain,
                    "lhs": relation.lhs,
                    "relation": relation.relation,
                    "rhs": relation.rhs,
                }));
            }
        }
        for equivalence in &graph.semantic_equivalences {
            summary.semantic_equivalences.seen += 1;
            if self.verify_semantic_equivalence(db, equivalence)? {
                self.apply_semantic_equivalence_feedback(db, graph, equivalence, true)?;
                self.save_event(
                    db,
                    "semantic_equivalence",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": equivalence.domain,
                        "left": equivalence.left,
                        "right": equivalence.right,
                        "relation": equivalence.relation,
                    }),
                )?;
                summary.semantic_equivalences.verified += 1;
                details.verified_semantic_equivalences.push(json!({
                    "domain": equivalence.domain,
                    "left": equivalence.left,
                    "right": equivalence.right,
                    "relation": equivalence.relation,
                }));
            } else {
                self.apply_semantic_equivalence_feedback(db, graph, equivalence, false)?;
                self.save_event(
                    db,
                    "semantic_equivalence",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": equivalence.domain,
                        "left": equivalence.left,
                        "right": equivalence.right,
                        "relation": equivalence.relation,
                    }),
                )?;
                summary.semantic_equivalences.blocked += 1;
                details.blocked_semantic_equivalences.push(json!({
                    "domain": equivalence.domain,
                    "left": equivalence.left,
                    "right": equivalence.right,
                    "relation": equivalence.relation,
                }));
            }
        }
        for explanation in &graph.explanations {
            summary.explanations.seen += 1;
            if self.verify_explanation(db, explanation)? {
                self.apply_explanation_feedback(db, graph, explanation, true)?;
                self.save_event(
                    db,
                    "explanation",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": explanation.domain,
                        "subject": explanation.subject,
                        "explanation": explanation.explanation,
                        "marker": explanation.marker,
                    }),
                )?;
                summary.explanations.verified += 1;
                details.verified_explanations.push(json!({
                    "domain": explanation.domain,
                    "subject": explanation.subject,
                    "explanation": explanation.explanation,
                    "marker": explanation.marker,
                }));
            } else {
                self.apply_explanation_feedback(db, graph, explanation, false)?;
                self.save_event(
                    db,
                    "explanation",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": explanation.domain,
                        "subject": explanation.subject,
                        "explanation": explanation.explanation,
                        "marker": explanation.marker,
                    }),
                )?;
                summary.explanations.blocked += 1;
                details.blocked_explanations.push(json!({
                    "domain": explanation.domain,
                    "subject": explanation.subject,
                    "explanation": explanation.explanation,
                    "marker": explanation.marker,
                }));
            }
        }
        for claim in &graph.causal_claims {
            summary.causal_claims.seen += 1;
            if self.verify_causal_claim(db, claim)? {
                self.apply_causal_feedback(db, claim, true)?;
                self.save_event(
                    db,
                    "causal_claim",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": claim.domain,
                        "cause": claim.cause,
                        "effect": claim.effect,
                        "mechanism": claim.mechanism,
                    }),
                )?;
                summary.causal_claims.verified += 1;
                details.verified_causal_claims.push(json!({
                    "domain": claim.domain,
                    "cause": claim.cause,
                    "effect": claim.effect,
                    "mechanism": claim.mechanism,
                }));
            } else {
                self.apply_causal_feedback(db, claim, false)?;
                self.save_event(
                    db,
                    "causal_claim",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": claim.domain,
                        "cause": claim.cause,
                        "effect": claim.effect,
                        "mechanism": claim.mechanism,
                    }),
                )?;
                summary.causal_claims.blocked += 1;
                details.blocked_causal_claims.push(json!({
                    "domain": claim.domain,
                    "cause": claim.cause,
                    "effect": claim.effect,
                    "mechanism": claim.mechanism,
                }));
            }
        }
        for procedure in &graph.procedures {
            summary.procedures.seen += 1;
            if self.verify_procedure(db, procedure)? {
                self.apply_procedure_feedback(db, graph, procedure, true)?;
                self.save_event(
                    db,
                    "procedure",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": procedure.domain,
                        "name": procedure.name,
                        "steps": procedure.steps,
                    }),
                )?;
                summary.procedures.verified += 1;
                details.verified_procedures.push(json!({
                    "domain": procedure.domain,
                    "name": procedure.name,
                    "steps": procedure.steps,
                }));
            } else {
                self.apply_procedure_feedback(db, graph, procedure, false)?;
                self.save_event(
                    db,
                    "procedure",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": procedure.domain,
                        "name": procedure.name,
                        "steps": procedure.steps,
                    }),
                )?;
                summary.procedures.blocked += 1;
                details.blocked_procedures.push(json!({
                    "domain": procedure.domain,
                    "name": procedure.name,
                    "steps": procedure.steps,
                }));
            }
        }
        for analogy in &graph.analogies {
            summary.analogies.seen += 1;
            if self.verify_analogy(db, analogy)? {
                self.apply_analogy_feedback(db, graph, analogy, true)?;
                self.save_event(
                    db,
                    "analogy",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": analogy.domain,
                        "source": analogy.source,
                        "target": analogy.target,
                        "mapping": analogy.mapping,
                    }),
                )?;
                summary.analogies.verified += 1;
                details.verified_analogies.push(json!({
                    "domain": analogy.domain,
                    "source": analogy.source,
                    "target": analogy.target,
                    "mapping": analogy.mapping,
                }));
            } else {
                self.apply_analogy_feedback(db, graph, analogy, false)?;
                self.save_event(
                    db,
                    "analogy",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": analogy.domain,
                        "source": analogy.source,
                        "target": analogy.target,
                        "mapping": analogy.mapping,
                    }),
                )?;
                summary.analogies.blocked += 1;
                details.blocked_analogies.push(json!({
                    "domain": analogy.domain,
                    "source": analogy.source,
                    "target": analogy.target,
                    "mapping": analogy.mapping,
                }));
            }
        }
        for inconsistency in &graph.inconsistencies {
            summary.inconsistencies.seen += 1;
            if self.verify_inconsistency(db, inconsistency)? {
                self.apply_inconsistency_feedback(db, graph, inconsistency, true)?;
                self.save_event(
                    db,
                    "inconsistency",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": inconsistency.domain,
                        "left": inconsistency.left,
                        "right": inconsistency.right,
                        "reason": inconsistency.reason,
                    }),
                )?;
                summary.inconsistencies.verified += 1;
                details.verified_inconsistencies.push(json!({
                    "domain": inconsistency.domain,
                    "left": inconsistency.left,
                    "right": inconsistency.right,
                    "reason": inconsistency.reason,
                }));
            } else {
                self.apply_inconsistency_feedback(db, graph, inconsistency, false)?;
                self.save_event(
                    db,
                    "inconsistency",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": inconsistency.domain,
                        "left": inconsistency.left,
                        "right": inconsistency.right,
                        "reason": inconsistency.reason,
                    }),
                )?;
                summary.inconsistencies.blocked += 1;
                details.blocked_inconsistencies.push(json!({
                    "domain": inconsistency.domain,
                    "left": inconsistency.left,
                    "right": inconsistency.right,
                    "reason": inconsistency.reason,
                }));
            }
        }
        for concept in &graph.concepts {
            summary.concepts.seen += 1;
            if self.verify_concept(db, concept)? {
                self.apply_concept_feedback(db, concept, true)?;
                self.save_event(
                    db,
                    "concept",
                    true,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": concept.domain,
                        "label": concept.label,
                        "evidence": concept.evidence,
                    }),
                )?;
                summary.concepts.verified += 1;
                details.verified_concepts.push(json!({
                    "domain": concept.domain,
                    "label": concept.label,
                    "evidence": concept.evidence,
                }));
            } else {
                self.apply_concept_feedback(db, concept, false)?;
                self.save_event(
                    db,
                    "concept",
                    false,
                    &json!({
                        "source_path": graph.source_path,
                        "domain": concept.domain,
                        "label": concept.label,
                        "evidence": concept.evidence,
                    }),
                )?;
                summary.concepts.blocked += 1;
                details.blocked_concepts.push(json!({
                    "domain": concept.domain,
                    "label": concept.label,
                    "evidence": concept.evidence,
                }));
            }
        }

        let report = VerificationReport {
            source_path: graph.source_path.clone(),
            source_kind: graph.source_kind.clone(),
            summary,
            details,
        };
        LearningRepo::new(db).save_snapshot(
            "candidate_verification",
            &json!({
                "source_path": report.source_path,
                "source_kind": report.source_kind,
                "summary": report.summary,
                "details": report.details,
            }),
        )?;
        Ok(report)
    }

    fn verify_relation(&self, db: &Db, relation: &CandidateRelation) -> Result<bool> {
        let repo = LearningRepo::new(db);
        let artifacts = repo.verified_artifacts_for_domain(&relation.domain)?;
        Ok(artifacts.iter().any(|artifact| {
            artifact.source_kind == "file_learning"
                && artifact.artifact_key.contains(&stable_token(&relation.lhs))
                && artifact.artifact_key.contains(&stable_token(&relation.rhs))
        }) || relation.confidence >= 0.6)
    }

    fn verify_semantic_equivalence(
        &self,
        _db: &Db,
        equivalence: &CandidateSemanticEquivalence,
    ) -> Result<bool> {
        Ok(equivalence.left != equivalence.right && equivalence.confidence >= 0.58)
    }

    fn verify_causal_claim(&self, db: &Db, claim: &CandidateCausalClaim) -> Result<bool> {
        let repo = WorldModelRepo::new(db);
        let existing = repo.causal_links_for_domain(&claim.domain)?;
        Ok(existing
            .iter()
            .any(|link| link.cause == claim.cause && link.effect == claim.effect)
            || claim.confidence >= 0.6)
    }

    fn verify_procedure(&self, _db: &Db, procedure: &CandidateProcedure) -> Result<bool> {
        Ok(procedure.steps.len() >= 2 && procedure.confidence >= 0.55)
    }

    fn verify_explanation(&self, _db: &Db, explanation: &CandidateExplanation) -> Result<bool> {
        Ok(explanation.subject != explanation.explanation && explanation.confidence >= 0.58)
    }

    fn verify_analogy(&self, db: &Db, analogy: &CandidateAnalogy) -> Result<bool> {
        let repo = LearningRepo::new(db);
        let source = repo.verified_artifacts_for_domain(&analogy.domain)?;
        Ok(source.iter().any(|artifact| artifact.reused_in_solving > 0)
            && analogy.confidence >= 0.5)
    }

    fn verify_inconsistency(
        &self,
        _db: &Db,
        inconsistency: &CandidateInconsistency,
    ) -> Result<bool> {
        Ok(inconsistency.left != inconsistency.right && inconsistency.confidence >= 0.55)
    }

    fn verify_concept(&self, _db: &Db, concept: &CandidateConcept) -> Result<bool> {
        Ok(concept.label.len() >= 3 && concept.confidence >= 0.5)
    }

    fn apply_relation_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        relation: &CandidateRelation,
        verified: bool,
    ) -> Result<()> {
        let repo = LearningRepo::new(db);
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: relation_artifact_key(graph, relation),
            domain: relation.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: format!("Relation {} {}", relation.lhs, relation.relation),
            verified,
            priority_boost: if verified { 0.7 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.2 } else { 0.0 },
            payload: json!({
                "candidate_kind": "relation",
                "verification": if verified { "verified" } else { "blocked" },
                "lhs": relation.lhs,
                "relation": relation.relation,
                "rhs": relation.rhs,
            }),
        })?;
        Ok(())
    }

    fn apply_semantic_equivalence_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        equivalence: &CandidateSemanticEquivalence,
        verified: bool,
    ) -> Result<()> {
        LearningRepo::new(db).upsert_artifact(&ArtifactRecord {
            artifact_key: format!(
                "semantic_equivalence::{}::{}",
                equivalence.domain,
                stable_token(&format!("{}::{}", equivalence.left, equivalence.right))
            ),
            domain: equivalence.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: format!("{} {}", equivalence.left, equivalence.relation),
            verified,
            priority_boost: if verified { 0.72 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.18 } else { 0.0 },
            payload: json!({
                "candidate_kind": "semantic_equivalence",
                "verification": if verified { "verified" } else { "blocked" },
                "left": equivalence.left,
                "right": equivalence.right,
                "relation": equivalence.relation,
            }),
        })?;
        Ok(())
    }

    fn apply_causal_feedback(
        &self,
        db: &Db,
        claim: &CandidateCausalClaim,
        verified: bool,
    ) -> Result<()> {
        WorldModelRepo::new(db).upsert_causal(&CausalLink {
            domain: claim.domain.clone(),
            cause: claim.cause.clone(),
            effect: claim.effect.clone(),
            mechanism: if verified {
                format!("verified::{}", claim.mechanism)
            } else {
                format!("candidate::{}", claim.mechanism)
            },
            confidence: if verified {
                claim.confidence.max(0.75)
            } else {
                0.2
            },
            evidence_count: if verified { 2 } else { 1 },
            last_observed: Some(Utc::now()),
        })?;
        Ok(())
    }

    fn apply_explanation_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        explanation: &CandidateExplanation,
        verified: bool,
    ) -> Result<()> {
        LearningRepo::new(db).upsert_artifact(&ArtifactRecord {
            artifact_key: explanation_artifact_key(graph, explanation),
            domain: explanation.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: format!("{} {}", explanation.subject, explanation.marker),
            verified,
            priority_boost: if verified { 0.74 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.19 } else { 0.0 },
            payload: json!({
                "candidate_kind": "explanation",
                "verification": if verified { "verified" } else { "blocked" },
                "subject": explanation.subject,
                "explanation": explanation.explanation,
                "marker": explanation.marker,
            }),
        })?;
        Ok(())
    }

    fn apply_procedure_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        procedure: &CandidateProcedure,
        verified: bool,
    ) -> Result<()> {
        LearningRepo::new(db).upsert_artifact(&ArtifactRecord {
            artifact_key: procedure_artifact_key(graph, procedure),
            domain: procedure.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: procedure.name.clone(),
            verified,
            priority_boost: if verified { 0.65 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.15 } else { 0.0 },
            payload: json!({
                "candidate_kind": "procedure",
                "verification": if verified { "verified" } else { "blocked" },
                "steps": procedure.steps,
            }),
        })?;
        Ok(())
    }

    fn apply_analogy_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        analogy: &CandidateAnalogy,
        verified: bool,
    ) -> Result<()> {
        LearningRepo::new(db).upsert_artifact(&ArtifactRecord {
            artifact_key: analogy_artifact_key(graph, analogy),
            domain: analogy.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: format!("{} {}", analogy.source, analogy.mapping),
            verified,
            priority_boost: if verified { 0.75 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.25 } else { 0.0 },
            payload: json!({
                "candidate_kind": "analogy",
                "verification": if verified { "verified" } else { "blocked" },
                "source": analogy.source,
                "target": analogy.target,
                "mapping": analogy.mapping,
            }),
        })?;
        Ok(())
    }

    fn apply_inconsistency_feedback(
        &self,
        db: &Db,
        graph: &CandidateGraph,
        inconsistency: &CandidateInconsistency,
        verified: bool,
    ) -> Result<()> {
        LearningRepo::new(db).upsert_artifact(&ArtifactRecord {
            artifact_key: inconsistency_artifact_key(graph, inconsistency),
            domain: inconsistency.domain.clone(),
            source_kind: "file_learning".into(),
            source_locator: graph.source_path.clone(),
            title: format!("Conflict {} vs {}", inconsistency.left, inconsistency.right),
            verified,
            priority_boost: if verified { 0.8 } else { 0.05 },
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: if verified { 0.3 } else { 0.0 },
            payload: json!({
                "candidate_kind": "inconsistency",
                "verification": if verified { "verified" } else { "blocked" },
                "left": inconsistency.left,
                "right": inconsistency.right,
                "reason": inconsistency.reason,
            }),
        })?;
        Ok(())
    }

    fn apply_concept_feedback(
        &self,
        db: &Db,
        concept: &CandidateConcept,
        verified: bool,
    ) -> Result<()> {
        ConceptFormationRepo::new(db).upsert_concept(&ConceptRule {
            domain: concept.domain.clone(),
            concept_name: concept.label.clone(),
            transform_chain: vec!["semantic_candidate".into()],
            abstraction_level: 1,
            verified_count: if verified { 2 } else { 1 },
            state: if verified {
                "generalizing".into()
            } else {
                "blocked".into()
            },
            heldout_wins: 0,
            heldout_tests: 0,
            cross_context_wins: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        })?;
        Ok(())
    }

    fn save_event(
        &self,
        db: &Db,
        candidate_kind: &str,
        verified: bool,
        payload: &serde_json::Value,
    ) -> Result<()> {
        LearningRepo::new(db).save_snapshot(
            &format!(
                "candidate_verification_event::{}::{}",
                candidate_kind,
                if verified { "verified" } else { "blocked" }
            ),
            payload,
        )?;
        Ok(())
    }
}

fn stable_token(input: &str) -> String {
    input
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .collect::<String>()
        .to_ascii_lowercase()
}

fn relation_artifact_key(graph: &CandidateGraph, relation: &CandidateRelation) -> String {
    format!(
        "file-learning::relation::{}",
        stable_token(&format!(
            "{}::{}::{}::{}",
            graph.source_path, relation.lhs, relation.relation, relation.rhs
        ))
    )
}

fn procedure_artifact_key(graph: &CandidateGraph, procedure: &CandidateProcedure) -> String {
    format!(
        "file-learning::procedure::{}",
        stable_token(&format!("{}::{:?}", graph.source_path, procedure.steps))
    )
}

fn explanation_artifact_key(graph: &CandidateGraph, explanation: &CandidateExplanation) -> String {
    format!(
        "file-learning::explanation::{}",
        stable_token(&format!(
            "{}::{}::{}",
            graph.source_path, explanation.subject, explanation.explanation
        ))
    )
}

fn analogy_artifact_key(graph: &CandidateGraph, analogy: &CandidateAnalogy) -> String {
    format!(
        "file-learning::analogy::{}",
        stable_token(&format!(
            "{}::{}::{}",
            graph.source_path, analogy.source, analogy.target
        ))
    )
}

fn inconsistency_artifact_key(
    graph: &CandidateGraph,
    inconsistency: &CandidateInconsistency,
) -> String {
    format!(
        "file-learning::inconsistency::{}",
        stable_token(&format!(
            "{}::{}::{}",
            graph.source_path, inconsistency.left, inconsistency.right
        ))
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_ingest::CandidateGraph;
    use tempfile::NamedTempFile;

    #[test]
    fn verifier_persists_summary_snapshot() {
        let db = Db::open_in_memory().unwrap();
        let graph = CandidateGraph::from_chunks(
            NamedTempFile::new().unwrap().path(),
            &[
                "gravity causes acceleration".into(),
                "earth is like atom".into(),
                "first parse input, then normalize output".into(),
                "knowledge is a graph".into(),
            ],
        );
        let report = CandidateVerifier.verify_graph(&db, &graph).unwrap();
        assert!(report.summary.causal_claims.seen >= 1);
        assert!(LearningRepo::new(&db)
            .latest_snapshot("candidate_verification")
            .unwrap()
            .is_some());
    }

    #[test]
    fn verifier_updates_artifacts_and_concepts() {
        let db = Db::open_in_memory().unwrap();
        let graph = CandidateGraph::from_chunks(
            NamedTempFile::new().unwrap().path(),
            &["alpha but not beta".into(), "knowledge is a graph".into()],
        );
        CandidateVerifier.verify_graph(&db, &graph).unwrap();

        assert!(LearningRepo::new(&db)
            .latest_snapshot("candidate_verification")
            .unwrap()
            .is_some());

        let concepts = ConceptFormationRepo::new(&db)
            .get_concepts_by_domain("knowledge")
            .unwrap();
        assert!(!concepts.is_empty());
    }
}
