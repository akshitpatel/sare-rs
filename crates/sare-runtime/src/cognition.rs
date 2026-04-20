use anyhow::Result;
use serde::{Deserialize, Serialize};

use sare_memory::{Db, WorldModelRepo};

use crate::embeddings::EmbeddingsIndex;
use crate::latent_memory::LatentMemory;
use crate::working_memory::WorkingMemoryEngine;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptCluster {
    pub label: String,
    pub size: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CognitionContext {
    pub domain: String,
    pub focus_expression: Option<String>,
    pub fact_count: usize,
    pub top_predicates: Vec<ConceptCluster>,
    pub top_subjects: Vec<String>,
    pub retrieval_score: f64,
    pub semantic_matches: Vec<String>,
    pub semantic_cross_representation_matches: usize,
    pub latent_matches: Vec<String>,
    pub working_memory: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct CognitionEngine;

impl CognitionEngine {
    pub fn build_context(
        &self,
        db: &Db,
        domain: &str,
        focus_expression: Option<&str>,
    ) -> Result<CognitionContext> {
        let facts = WorldModelRepo::new(db).facts_by_domain(domain)?;
        let mut predicate_counts = std::collections::BTreeMap::<String, usize>::new();
        let mut subjects = Vec::new();
        let mut confidence_total = 0.0;
        for fact in facts.iter().take(32) {
            *predicate_counts.entry(fact.predicate.clone()).or_default() += 1;
            if subjects.len() < 6 && !fact.subject.is_empty() && !subjects.contains(&fact.subject) {
                subjects.push(fact.subject.clone());
            }
            confidence_total += fact.confidence;
        }
        let mut top_predicates: Vec<ConceptCluster> = predicate_counts
            .into_iter()
            .map(|(label, size)| ConceptCluster { label, size })
            .collect();
        top_predicates.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.label.cmp(&b.label)));
        top_predicates.truncate(6);
        let fact_count = facts.len();
        let semantic_query = if let Some(expression) = focus_expression {
            format!("{domain} {expression}")
        } else if subjects.is_empty() {
            domain.to_string()
        } else {
            format!("{domain} {}", subjects.join(" "))
        };
        let mut embeddings = EmbeddingsIndex::load(db)?;
        if embeddings.is_empty() {
            let _ = embeddings.rebuild_from_memory(db, 2_000)?;
            let _ = embeddings.save(db);
        }
        let semantic_match_rows = embeddings
            .query_hybrid(&semantic_query, domain, 6, true)
            .into_iter()
            .collect::<Vec<_>>();
        let semantic_cross_representation_matches = semantic_match_rows
            .iter()
            .filter(|m| m.domain != domain || m.representation_family != "textual")
            .count();
        let semantic_matches = semantic_match_rows
            .into_iter()
            .map(|m| {
                format!(
                    "{}::{}::{:.3}::lv={:.2}::tv={:.2}",
                    m.id, m.representation_family, m.score, m.learning_value, m.transfer_value
                )
            })
            .collect();
        let latent_matches = LatentMemory::load(db)
            .unwrap_or_default()
            .query(domain, &semantic_query, 4)
            .into_iter()
            .map(|proto| {
                format!(
                    "{}::{}::support={}::lv={:.2}::tv={:.2}::{}",
                    proto.domain,
                    proto.representation_family,
                    proto.support,
                    proto.learning_value,
                    proto.transfer_value,
                    proto.keywords.join(",")
                )
            })
            .collect();
        let working_memory = WorkingMemoryEngine
            .build_snapshot(db, domain, focus_expression, 8)?
            .items
            .into_iter()
            .map(|item| format!("{:?}::{:.2}::{}", item.kind, item.salience, item.summary))
            .collect();
        Ok(CognitionContext {
            domain: domain.to_string(),
            focus_expression: focus_expression.map(str::to_string),
            fact_count,
            top_predicates,
            top_subjects: subjects,
            retrieval_score: if fact_count > 0 {
                confidence_total / fact_count.min(32) as f64
            } else {
                0.0
            },
            semantic_matches,
            semantic_cross_representation_matches,
            latent_matches,
            working_memory,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{ArtifactRecord, Fact, LearningRepo, WorldModelRepo};
    use serde_json::json;

    #[test]
    fn build_context_clusters_facts_by_predicate() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[
                Fact::simple("science", "water", "liquid"),
                Fact::simple("science", "ice", "solid"),
                Fact::simple("science", "steam", "gas"),
                Fact::simple("science", "metal", "solid"),
            ],
        )
        .unwrap();
        let ctx = CognitionEngine.build_context(&db, "science", None).unwrap();
        assert_eq!(ctx.domain, "science");
        assert_eq!(ctx.fact_count, 4);
        assert_eq!(ctx.top_predicates[0].label, "solid");
    }

    #[test]
    fn build_context_returns_semantic_matches() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(&mut db, &[Fact::simple("science", "water", "liquid")])
            .unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::science::water".into(),
                domain: "science".into(),
                source_kind: "file_learning".into(),
                source_locator: "memory".into(),
                title: "Water science".into(),
                verified: true,
                priority_boost: 0.0,
                reused_in_solving: 0,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.0,
                payload: json!({"text":"water liquid science"}),
            })
            .unwrap();
        let ctx = CognitionEngine
            .build_context(&db, "science", Some("water is liquid"))
            .unwrap();
        assert!(!ctx.semantic_matches.is_empty());
        assert!(!ctx.working_memory.is_empty());
    }
}
