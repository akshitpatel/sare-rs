//! Concept Formation Repository – replaces `data/memory/concept_memory.json`.
//! This stores abstract concepts or "macros" the model forms through repetition.

use crate::schema::Db;
use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptRule {
    pub domain: String,
    pub concept_name: String,
    pub transform_chain: Vec<String>,
    pub abstraction_level: i64,
    pub verified_count: i64,
    pub state: String,
    pub heldout_wins: i64,
    pub heldout_tests: i64,
    pub cross_context_wins: i64,
    pub created_at: DateTime<Utc>,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ConceptLifecycleSummary {
    pub promoted: i64,
    pub blocked: i64,
    pub unstable: i64,
    pub generalizing: i64,
    pub generalized: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DomainConceptCount {
    pub domain: String,
    pub concepts: i64,
    pub total_verified: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptScore {
    pub domain: String,
    pub concept_name: String,
    pub reuse_score: f64,
    pub heldout_score: f64,
    pub transfer_score: f64,
    pub representation_score: f64,
    pub compression_gain: f64,
    pub prediction_gain: f64,
    pub strength: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptMergeSuggestion {
    pub domain: String,
    pub concepts: Vec<String>,
    pub overlap_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptSplitSuggestion {
    pub domain: String,
    pub concept_name: String,
    pub reason: String,
}

pub struct ConceptFormationRepo<'a> {
    db: &'a Db,
}

const GENERALIZING_MIN_PASS_RATE: f64 = 0.6;
const GENERALIZED_MIN_PASS_RATE: f64 = 0.75;
const GENERALIZED_MIN_HELDOUT_TESTS: i64 = 4;
const GENERALIZED_MIN_TRANSFER_WINS: i64 = 3;
const GENERALIZED_MIN_REPRESENTATION_SCORE: f64 = 0.34;

impl<'a> ConceptFormationRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    pub fn upsert_concept(&self, rule: &ConceptRule) -> Result<()> {
        let chain_str = serde_json::to_string(&rule.transform_chain)?;
        let mut stmt = self.db.conn().prepare_cached(
            "INSERT INTO concepts
                (domain, concept_name, transform_chain, abstraction_level, verified_count, state,
                 heldout_wins, heldout_tests, cross_context_wins, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
             ON CONFLICT (domain, concept_name) DO UPDATE SET
                transform_chain = excluded.transform_chain,
                abstraction_level = MAX(concepts.abstraction_level, excluded.abstraction_level),
                verified_count = MAX(concepts.verified_count, excluded.verified_count),
                state = CASE
                    WHEN excluded.state = 'blocked' THEN 'blocked'
                    WHEN concepts.state IN ('unstable', 'generalizing', 'generalized')
                         AND excluded.state = 'promoted' THEN concepts.state
                    ELSE excluded.state
                END,
                heldout_wins = MAX(concepts.heldout_wins, excluded.heldout_wins),
                heldout_tests = MAX(concepts.heldout_tests, excluded.heldout_tests),
                cross_context_wins = MAX(concepts.cross_context_wins, excluded.cross_context_wins),
                updated_at = excluded.updated_at",
        )?;
        stmt.execute(params![
            rule.domain,
            rule.concept_name,
            chain_str,
            rule.abstraction_level,
            rule.verified_count,
            rule.state,
            rule.heldout_wins,
            rule.heldout_tests,
            rule.cross_context_wins,
            rule.created_at.to_rfc3339(),
            rule.updated_at.to_rfc3339(),
        ])?;
        Ok(())
    }

    pub fn get_concepts_by_domain(&self, domain: &str) -> Result<Vec<ConceptRule>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, concept_name, transform_chain, abstraction_level, verified_count,
                    state, heldout_wins, heldout_tests, cross_context_wins, created_at, updated_at
             FROM concepts WHERE domain = ?1
             ORDER BY verified_count DESC",
        )?;
        let rows = stmt
            .query_map([domain], |row| {
                let chain_str: String = row.get(2)?;
                let chain: Vec<String> = serde_json::from_str(&chain_str).unwrap_or_default();
                let created_str: String = row.get(9)?;
                let updated_str: String = row.get(10)?;
                Ok(ConceptRule {
                    domain: row.get(0)?,
                    concept_name: row.get(1)?,
                    transform_chain: chain,
                    abstraction_level: row.get(3)?,
                    verified_count: row.get(4)?,
                    state: row.get(5)?,
                    heldout_wins: row.get(6)?,
                    heldout_tests: row.get(7)?,
                    cross_context_wins: row.get(8)?,
                    created_at: DateTime::parse_from_rfc3339(&created_str)
                        .ok()
                        .map(|d| d.with_timezone(&Utc))
                        .unwrap_or_else(Utc::now),
                    updated_at: DateTime::parse_from_rfc3339(&updated_str)
                        .ok()
                        .map(|d| d.with_timezone(&Utc))
                        .unwrap_or_else(Utc::now),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn concept_count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM concepts", [], |row| row.get(0))?)
    }

    pub fn top_concepts(&self, limit: i64) -> Result<Vec<ConceptRule>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, concept_name, transform_chain, abstraction_level, verified_count,
                    state, heldout_wins, heldout_tests, cross_context_wins, created_at, updated_at
             FROM concepts
             ORDER BY verified_count DESC, heldout_wins DESC, abstraction_level DESC, concept_name ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |row| {
                let chain_str: String = row.get(2)?;
                let chain: Vec<String> = serde_json::from_str(&chain_str).unwrap_or_default();
                let created_str: String = row.get(9)?;
                let updated_str: String = row.get(10)?;
                Ok(ConceptRule {
                    domain: row.get(0)?,
                    concept_name: row.get(1)?,
                    transform_chain: chain,
                    abstraction_level: row.get(3)?,
                    verified_count: row.get(4)?,
                    state: row.get(5)?,
                    heldout_wins: row.get(6)?,
                    heldout_tests: row.get(7)?,
                    cross_context_wins: row.get(8)?,
                    created_at: DateTime::parse_from_rfc3339(&created_str)
                        .ok()
                        .map(|d| d.with_timezone(&Utc))
                        .unwrap_or_else(Utc::now),
                    updated_at: DateTime::parse_from_rfc3339(&updated_str)
                        .ok()
                        .map(|d| d.with_timezone(&Utc))
                        .unwrap_or_else(Utc::now),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn concept_scores(&self, limit: i64) -> Result<Vec<ConceptScore>> {
        let concepts = self.top_concepts(limit)?;
        Ok(concepts
            .into_iter()
            .map(|concept| {
                let reuse_score = (concept.verified_count as f64 / 6.0).clamp(0.0, 1.0);
                let heldout_score = if concept.heldout_tests > 0 {
                    concept.heldout_wins as f64 / concept.heldout_tests as f64
                } else {
                    0.0
                };
                let transfer_diversity = self
                    .transfer_diversity_score(&concept.domain, &concept.concept_name)
                    .unwrap_or(0.0);
                let representation_diversity = self
                    .representation_diversity_score(&concept.domain, &concept.concept_name)
                    .unwrap_or(0.0);
                let transfer_score = ((concept.cross_context_wins as f64 / 3.0) * 0.6
                    + transfer_diversity * 0.4)
                    .clamp(0.0, 1.0);
                let compression_gain = ((concept.transform_chain.len() as f64)
                    / (concept.abstraction_level.max(1) as f64 + 1.0))
                    .clamp(0.0, 1.0);
                let prediction_gain = match concept.state.as_str() {
                    "generalized" => 1.0,
                    "generalizing" => 0.75,
                    "unstable" => 0.2,
                    "blocked" => 0.0,
                    _ => 0.4,
                };
                let strength = (reuse_score * 0.25
                    + heldout_score * 0.2
                    + transfer_score * 0.18
                    + representation_diversity * 0.12
                    + compression_gain * 0.12
                    + prediction_gain * 0.13)
                    .clamp(0.0, 1.0);
                ConceptScore {
                    domain: concept.domain,
                    concept_name: concept.concept_name,
                    reuse_score,
                    heldout_score,
                    transfer_score,
                    representation_score: representation_diversity,
                    compression_gain,
                    prediction_gain,
                    strength,
                }
            })
            .collect())
    }

    fn transfer_diversity_score(&self, source_domain: &str, concept_name: &str) -> Result<f64> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT target_domain
             FROM transfer_events
             WHERE source_domain = ?1
               AND proposed_transform = ?2
               AND heldout_target_tests > 0",
        )?;
        let rows = stmt
            .query_map(params![source_domain, concept_name], |row| {
                row.get::<_, String>(0)
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let unique_targets: HashSet<String> = rows.into_iter().collect();
        Ok((unique_targets.len() as f64 / 4.0).clamp(0.0, 1.0))
    }

    fn representation_diversity_score(
        &self,
        source_domain: &str,
        concept_name: &str,
    ) -> Result<f64> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT metadata_json
             FROM transfer_events
             WHERE source_domain = ?1
               AND proposed_transform = ?2
               AND heldout_target_tests > 0",
        )?;
        let rows = stmt
            .query_map(params![source_domain, concept_name], |row| {
                row.get::<_, String>(0)
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut families = HashSet::new();
        for raw in rows {
            let metadata: serde_json::Value =
                serde_json::from_str(&raw).unwrap_or(serde_json::Value::Null);
            if let Some(family) = metadata
                .get("target_representation")
                .or_else(|| metadata.get("target_domain_family"))
                .and_then(serde_json::Value::as_str)
            {
                families.insert(family.to_string());
            }
        }
        Ok((families.len() as f64 / 4.0).clamp(0.0, 1.0))
    }

    pub fn merge_suggestions(&self, limit: i64) -> Result<Vec<ConceptMergeSuggestion>> {
        let concepts = self.top_concepts(limit)?;
        let mut out = Vec::new();
        for (idx, left) in concepts.iter().enumerate() {
            for right in concepts.iter().skip(idx + 1) {
                if left.domain != right.domain {
                    continue;
                }
                let overlap = transform_overlap(&left.transform_chain, &right.transform_chain);
                if overlap >= 0.66 {
                    out.push(ConceptMergeSuggestion {
                        domain: left.domain.clone(),
                        concepts: vec![left.concept_name.clone(), right.concept_name.clone()],
                        overlap_score: overlap,
                    });
                }
            }
        }
        Ok(out)
    }

    pub fn split_suggestions(&self, limit: i64) -> Result<Vec<ConceptSplitSuggestion>> {
        let concepts = self.top_concepts(limit)?;
        Ok(concepts
            .into_iter()
            .filter_map(|concept| {
                if concept.transform_chain.len() >= 4 && concept.cross_context_wins == 0 {
                    Some(ConceptSplitSuggestion {
                        domain: concept.domain,
                        concept_name: concept.concept_name,
                        reason: "broad_chain_without_transfer".into(),
                    })
                } else {
                    None
                }
            })
            .collect())
    }

    pub fn concept_counts_by_domain(&self, limit: i64) -> Result<Vec<DomainConceptCount>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain,
                    COUNT(*) AS concepts,
                    COALESCE(SUM(verified_count), 0) AS total_verified
             FROM concepts
             GROUP BY domain
             ORDER BY concepts DESC, total_verified DESC, domain ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit], |row| {
                Ok(DomainConceptCount {
                    domain: row.get(0)?,
                    concepts: row.get(1)?,
                    total_verified: row.get(2)?,
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn set_concept_state(&self, domain: &str, concept_name: &str, state: &str) -> Result<()> {
        self.db.conn().execute(
            "UPDATE concepts
             SET state = ?3,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE domain = ?1 AND concept_name = ?2",
            params![domain, concept_name, state],
        )?;
        Ok(())
    }

    pub fn record_generalization_outcome(
        &self,
        domain: &str,
        concept_name: &str,
        solved: bool,
        cross_context: bool,
    ) -> Result<()> {
        let concept = self.find_concept(domain, concept_name)?;
        let Some(concept) = concept else {
            return Ok(());
        };

        let next_tests = concept.heldout_tests + 1;
        let next_wins = concept.heldout_wins + if solved { 1 } else { 0 };
        let next_transfer_wins =
            concept.cross_context_wins + if solved && cross_context { 1 } else { 0 };
        let next_pass_rate = if next_tests > 0 {
            next_wins as f64 / next_tests as f64
        } else {
            0.0
        };
        let representation_score = self
            .representation_diversity_score(domain, concept_name)
            .unwrap_or(0.0);
        let next_state = if !solved {
            "unstable"
        } else if cross_context
            && next_tests >= GENERALIZED_MIN_HELDOUT_TESTS
            && next_transfer_wins >= GENERALIZED_MIN_TRANSFER_WINS
            && next_pass_rate >= GENERALIZED_MIN_PASS_RATE
            && representation_score >= GENERALIZED_MIN_REPRESENTATION_SCORE
        {
            "generalized"
        } else if next_pass_rate >= GENERALIZING_MIN_PASS_RATE {
            "generalizing"
        } else {
            "unstable"
        };

        self.db.conn().execute(
            "UPDATE concepts
             SET heldout_tests = heldout_tests + 1,
                 heldout_wins = heldout_wins + ?3,
                 cross_context_wins = cross_context_wins + ?4,
                 state = ?5,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE domain = ?1 AND concept_name = ?2",
            params![
                domain,
                concept_name,
                if solved { 1 } else { 0 },
                if solved && cross_context { 1 } else { 0 },
                next_state,
            ],
        )?;
        Ok(())
    }

    pub fn lifecycle_summary(&self) -> Result<ConceptLifecycleSummary> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT state, COUNT(*)
             FROM concepts
             GROUP BY state",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let mut summary = ConceptLifecycleSummary {
            promoted: 0,
            blocked: 0,
            unstable: 0,
            generalizing: 0,
            generalized: 0,
        };
        for (state, count) in rows {
            match state.as_str() {
                "blocked" => summary.blocked = count,
                "unstable" => summary.unstable = count,
                "generalizing" => summary.generalizing = count,
                "generalized" => summary.generalized = count,
                _ => summary.promoted = count,
            }
        }
        Ok(summary)
    }

    pub fn find_concept(&self, domain: &str, concept_name: &str) -> Result<Option<ConceptRule>> {
        Ok(self
            .get_concepts_by_domain(domain)?
            .into_iter()
            .find(|concept| concept.concept_name == concept_name))
    }
}

fn transform_overlap(left: &[String], right: &[String]) -> f64 {
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    let overlap = left
        .iter()
        .filter(|item| right.iter().any(|other| other == *item))
        .count() as f64;
    overlap / left.len().max(right.len()) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Db;

    fn sample_concept() -> ConceptRule {
        ConceptRule {
            domain: "logic".into(),
            concept_name: "double_negation".into(),
            transform_chain: vec!["not_not".into()],
            abstraction_level: 2,
            verified_count: 4,
            state: "promoted".into(),
            heldout_wins: 0,
            heldout_tests: 0,
            cross_context_wins: 0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
        }
    }

    #[test]
    fn concept_needs_multiple_transfer_wins_to_generalize() {
        let db = Db::open_in_memory().unwrap();
        let repo = ConceptFormationRepo::new(&db);
        repo.upsert_concept(&sample_concept()).unwrap();

        let learning_repo = crate::repos::learning::LearningRepo::new(&db);
        for (target_domain, family) in [
            ("technology", "code"),
            ("knowledge", "textual"),
            ("physics", "grounded"),
        ] {
            learning_repo
                .upsert_transfer_event(&crate::repos::learning::TransferEvent {
                    source_domain: "logic".into(),
                    target_domain: target_domain.into(),
                    source_role: "test".into(),
                    proposed_transform: "double_negation".into(),
                    status: "verified".into(),
                    verified: true,
                    evaluation_type: "heldout".into(),
                    heldout_target_wins: 1,
                    heldout_target_tests: 1,
                    delta: Some(1.0),
                    verified_at: Some(Utc::now()),
                    solve_uuid: None,
                    metadata: serde_json::json!({
                        "target_representation": family,
                        "target_domain_family": family,
                    }),
                })
                .unwrap();
        }

        repo.record_generalization_outcome("logic", "double_negation", true, true)
            .unwrap();
        let concept = repo
            .find_concept("logic", "double_negation")
            .unwrap()
            .unwrap();
        assert_eq!(concept.state, "generalizing");
        assert_eq!(concept.cross_context_wins, 1);

        repo.record_generalization_outcome("logic", "double_negation", true, false)
            .unwrap();
        repo.record_generalization_outcome("logic", "double_negation", true, false)
            .unwrap();
        let concept = repo
            .find_concept("logic", "double_negation")
            .unwrap()
            .unwrap();
        assert_eq!(concept.state, "generalizing");

        repo.record_generalization_outcome("logic", "double_negation", true, true)
            .unwrap();
        repo.record_generalization_outcome("logic", "double_negation", true, true)
            .unwrap();
        let concept = repo
            .find_concept("logic", "double_negation")
            .unwrap()
            .unwrap();
        assert_eq!(concept.state, "generalized");
        assert_eq!(concept.cross_context_wins, 3);
        assert_eq!(concept.heldout_tests, 5);
    }

    #[test]
    fn concept_drops_to_unstable_when_pass_rate_is_too_low() {
        let db = Db::open_in_memory().unwrap();
        let repo = ConceptFormationRepo::new(&db);
        let mut concept = sample_concept();
        concept.heldout_wins = 1;
        concept.heldout_tests = 2;
        concept.state = "generalizing".into();
        repo.upsert_concept(&concept).unwrap();

        repo.record_generalization_outcome("logic", "double_negation", true, false)
            .unwrap();
        let concept = repo
            .find_concept("logic", "double_negation")
            .unwrap()
            .unwrap();
        assert_eq!(concept.state, "generalizing");

        repo.record_generalization_outcome("logic", "double_negation", false, true)
            .unwrap();
        let concept = repo
            .find_concept("logic", "double_negation")
            .unwrap()
            .unwrap();
        assert_eq!(concept.state, "unstable");
    }
}
