use anyhow::Result;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

use sare_memory::{Db, LearningRepo, WorldModelRepo};

use crate::embeddings::EmbeddingsIndex;
use crate::latent_memory::LatentMemory;
use crate::text_hygiene::compact_causal_summary;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum WorkingMemoryKind {
    Belief,
    Contradiction,
    Hypothesis,
    CausalLink,
    SemanticCue,
    LatentCue,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkingMemoryItem {
    pub kind: WorkingMemoryKind,
    pub domain: String,
    pub key: String,
    pub summary: String,
    pub salience: f64,
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorkingMemorySnapshot {
    pub generated_at: DateTime<Utc>,
    pub focus_domain: String,
    pub focus_expression: Option<String>,
    pub items: Vec<WorkingMemoryItem>,
    pub active_beliefs: usize,
    pub active_hypotheses: usize,
    pub active_contradictions: usize,
    pub active_causal_links: usize,
    pub total_salience: f64,
}

impl WorkingMemorySnapshot {
    pub fn empty(focus_domain: &str, focus_expression: Option<&str>) -> Self {
        Self {
            generated_at: Utc::now(),
            focus_domain: focus_domain.to_string(),
            focus_expression: focus_expression.map(str::to_string),
            items: Vec::new(),
            active_beliefs: 0,
            active_hypotheses: 0,
            active_contradictions: 0,
            active_causal_links: 0,
            total_salience: 0.0,
        }
    }

    pub fn salience_for_domain(&self, domain: &str) -> f64 {
        self.items
            .iter()
            .filter(|item| item.domain == domain)
            .take(4)
            .map(|item| item.salience)
            .sum::<f64>()
            .min(4.0)
    }

    pub fn kind_count_in_domain(&self, kind: WorkingMemoryKind, domain: &str) -> usize {
        self.items
            .iter()
            .filter(|item| item.kind == kind && item.domain == domain)
            .count()
    }
}

#[derive(Debug, Clone, Default)]
pub struct WorkingMemoryEngine;

impl WorkingMemoryEngine {
    pub fn build_snapshot(
        &self,
        db: &Db,
        focus_domain: &str,
        focus_expression: Option<&str>,
        limit: usize,
    ) -> Result<WorkingMemorySnapshot> {
        if limit == 0 {
            return Ok(WorkingMemorySnapshot::empty(focus_domain, focus_expression));
        }

        let repo = LearningRepo::new(db);
        let world_repo = WorldModelRepo::new(db);
        let query = focus_expression
            .filter(|expression| !expression.trim().is_empty())
            .map(|expression| format!("{focus_domain} {expression}"))
            .unwrap_or_else(|| focus_domain.to_string());

        let mut items = Vec::new();

        for belief in world_repo
            .beliefs_by_domain(focus_domain)?
            .into_iter()
            .take(8)
        {
            let mut salience = belief.confidence;
            salience += (belief.evidence_for as f64).min(4.0) * 0.08;
            salience += (belief.evidence_against as f64).min(3.0) * 0.18;
            if belief.strength.starts_with("split_candidate:") {
                salience += 0.9;
            } else if belief.strength.starts_with("sleep_decay:") {
                salience += 0.55;
            } else if belief.strength.starts_with("bootstrap_hypothesis") {
                salience += 0.25;
            }
            items.push(WorkingMemoryItem {
                kind: WorkingMemoryKind::Belief,
                domain: belief.domain.clone(),
                key: belief.key.clone(),
                summary: format_belief_summary(&belief.subject, &belief.predicate, &belief.value),
                salience,
                source: belief.strength.clone(),
            });
        }

        let mut contradiction_edges = world_repo
            .belief_graph_by_domain(focus_domain)?
            .into_iter()
            .filter(|edge| edge.relation == "split_tension")
            .collect::<Vec<_>>();
        contradiction_edges.sort_by(|a, b| {
            b.weight
                .partial_cmp(&a.weight)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for edge in contradiction_edges.into_iter().take(4) {
            items.push(WorkingMemoryItem {
                kind: WorkingMemoryKind::Contradiction,
                domain: edge.domain.clone(),
                key: format!("{}::{}", edge.source_key, edge.target_key),
                summary: format!("belief_tension {} <-> {}", edge.source_key, edge.target_key),
                salience: edge.weight + 1.0,
                source: edge.relation,
            });
        }

        for link in world_repo
            .causal_links_for_domain(focus_domain)?
            .into_iter()
        {
            let Some((cause, effect, mechanism)) =
                compact_causal_summary(&link.cause, &link.effect, &link.mechanism)
            else {
                continue;
            };
            items.push(WorkingMemoryItem {
                kind: WorkingMemoryKind::CausalLink,
                domain: link.domain.clone(),
                key: format!("{cause}__{mechanism}__{effect}"),
                summary: format!("{cause} -> {effect} [{mechanism}]"),
                salience: link.confidence + (link.evidence_count as f64).min(5.0) * 0.1,
                source: "causal_links".into(),
            });
            if items
                .iter()
                .filter(|item| item.kind == WorkingMemoryKind::CausalLink)
                .count()
                >= 6
            {
                break;
            }
        }

        if let Some(snapshot) = repo.latest_snapshot("hypothesis_generation")? {
            if snapshot_matches_domain(&snapshot.payload, focus_domain) {
                for probe in snapshot
                    .payload
                    .get("probes")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                    .take(4)
                {
                    let domain = probe
                        .get("domain")
                        .and_then(Value::as_str)
                        .unwrap_or(focus_domain);
                    items.push(WorkingMemoryItem {
                        kind: WorkingMemoryKind::Hypothesis,
                        domain: domain.to_string(),
                        key: probe_key(probe),
                        summary: format!(
                            "{} {}",
                            probe.get("kind").and_then(Value::as_str).unwrap_or("probe"),
                            probe.get("focus_key").and_then(Value::as_str).unwrap_or("")
                        )
                        .trim()
                        .to_string(),
                        salience: probe.get("priority").and_then(Value::as_f64).unwrap_or(0.0)
                            + 0.8,
                        source: "hypothesis_generation".into(),
                    });
                }
            }
        }

        if let Some(snapshot) = repo.latest_snapshot("hypothesis_feedback")? {
            for event in snapshot
                .payload
                .get("events")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter(|event| {
                    event
                        .get("domain")
                        .and_then(Value::as_str)
                        .unwrap_or(focus_domain)
                        == focus_domain
                })
                .take(4)
            {
                let succeeded = event
                    .get("succeeded")
                    .and_then(Value::as_bool)
                    .unwrap_or(false);
                items.push(WorkingMemoryItem {
                    kind: if succeeded {
                        WorkingMemoryKind::Hypothesis
                    } else {
                        WorkingMemoryKind::Contradiction
                    },
                    domain: focus_domain.to_string(),
                    key: format!(
                        "feedback::{}::{}",
                        event.get("kind").and_then(Value::as_str).unwrap_or("probe"),
                        event
                            .get("focus_key")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown")
                    ),
                    summary: format!(
                        "{} {}",
                        if succeeded { "confirmed" } else { "failed" },
                        event
                            .get("focus_key")
                            .and_then(Value::as_str)
                            .unwrap_or("hypothesis")
                    ),
                    salience: if succeeded { 1.0 } else { 1.35 },
                    source: "hypothesis_feedback".into(),
                });
            }
        }

        if let Some(snapshot) = repo.latest_snapshot("world_model_revision")? {
            if snapshot_matches_domain(&snapshot.payload, focus_domain) {
                let contradictions = snapshot
                    .payload
                    .get("revision_summary")
                    .and_then(|v| v.get("contradictions_found"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                let weakened = snapshot
                    .payload
                    .get("revision_summary")
                    .and_then(|v| v.get("beliefs_weakened"))
                    .and_then(Value::as_u64)
                    .unwrap_or(0);
                if contradictions > 0 || weakened > 0 {
                    items.push(WorkingMemoryItem {
                        kind: WorkingMemoryKind::Contradiction,
                        domain: focus_domain.to_string(),
                        key: format!("revision::{focus_domain}"),
                        summary: format!(
                            "revision contradictions={} weakened={}",
                            contradictions, weakened
                        ),
                        salience: 1.0 + contradictions as f64 * 0.2 + weakened as f64 * 0.1,
                        source: "world_model_revision".into(),
                    });
                }
            }
        }

        let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
        for hit in embeddings
            .query_hybrid(&query, focus_domain, 4, true)
            .into_iter()
            .take(4)
        {
            items.push(WorkingMemoryItem {
                kind: WorkingMemoryKind::SemanticCue,
                domain: hit.domain.clone(),
                key: hit.id.clone(),
                summary: format!(
                    "{} {} lv={:.2} tv={:.2}",
                    hit.domain, hit.representation_family, hit.learning_value, hit.transfer_value
                ),
                salience: hit.score + hit.learning_value * 0.2 + hit.transfer_value * 0.2,
                source: "semantic_memory".into(),
            });
        }

        for proto in LatentMemory::load(db)?
            .query(focus_domain, &query, 3)
            .into_iter()
            .take(3)
        {
            items.push(WorkingMemoryItem {
                kind: WorkingMemoryKind::LatentCue,
                domain: proto.domain.clone(),
                key: format!(
                    "{}::{}::{}",
                    proto.domain, proto.domain_family, proto.representation_family
                ),
                summary: format!(
                    "{} {} {}",
                    proto.domain_family,
                    proto.representation_family,
                    proto.keywords.join(",")
                ),
                salience: proto.average_confidence
                    + proto.support as f64 * 0.05
                    + proto.learning_value * 0.15
                    + proto.transfer_value * 0.15,
                source: "latent_memory".into(),
            });
        }

        let mut seen = HashSet::new();
        items.retain(|item| seen.insert((item.kind, item.key.clone())));
        items.sort_by(|a, b| {
            b.salience
                .partial_cmp(&a.salience)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.key.cmp(&b.key))
        });
        items.truncate(limit);

        let active_beliefs = items
            .iter()
            .filter(|item| item.kind == WorkingMemoryKind::Belief)
            .count();
        let active_hypotheses = items
            .iter()
            .filter(|item| item.kind == WorkingMemoryKind::Hypothesis)
            .count();
        let active_contradictions = items
            .iter()
            .filter(|item| item.kind == WorkingMemoryKind::Contradiction)
            .count();
        let active_causal_links = items
            .iter()
            .filter(|item| item.kind == WorkingMemoryKind::CausalLink)
            .count();
        let total_salience = items.iter().map(|item| item.salience).sum();

        Ok(WorkingMemorySnapshot {
            generated_at: Utc::now(),
            focus_domain: focus_domain.to_string(),
            focus_expression: focus_expression.map(str::to_string),
            items,
            active_beliefs,
            active_hypotheses,
            active_contradictions,
            active_causal_links,
            total_salience,
        })
    }
}

fn format_belief_summary(subject: &str, predicate: &str, value: &str) -> String {
    if value.trim().is_empty() {
        format!("{subject} {predicate}")
    } else {
        format!("{subject} {predicate} {value}")
    }
}

fn snapshot_matches_domain(payload: &Value, focus_domain: &str) -> bool {
    if payload.get("domain").and_then(Value::as_str) == Some(focus_domain) {
        return true;
    }
    payload
        .get("domains")
        .and_then(Value::as_array)
        .map(|domains| {
            domains
                .iter()
                .filter_map(Value::as_str)
                .any(|d| d == focus_domain)
        })
        .unwrap_or(false)
        || payload
            .get("delta")
            .and_then(|delta| delta.get("domains_affected"))
            .and_then(Value::as_array)
            .map(|domains| {
                domains
                    .iter()
                    .filter_map(Value::as_str)
                    .any(|d| d == focus_domain)
            })
            .unwrap_or(false)
}

fn probe_key(probe: &Value) -> String {
    format!(
        "{}::{}::{}",
        probe
            .get("domain")
            .and_then(Value::as_str)
            .unwrap_or("general"),
        probe.get("kind").and_then(Value::as_str).unwrap_or("probe"),
        probe
            .get("focus_key")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{Belief, CausalLink, Fact, WorldModelRepo};
    use serde_json::json;

    #[test]
    fn build_snapshot_collects_active_world_model_items() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[Fact {
                domain: "chemistry".into(),
                subject: "gas".into(),
                predicate: "obeys".into(),
                value: "pv=nrt".into(),
                key: "gas_rule".into(),
                confidence: 0.92,
                trust: 0.8,
                evidence_for: 6,
                evidence_against: 0,
                strength: "stable".into(),
                valid_until: None,
                source: "test".into(),
            }],
        )
        .unwrap();
        let world = WorldModelRepo::new(&db);
        world
            .upsert_belief(&Belief {
                domain: "chemistry".into(),
                subject: "gas".into(),
                predicate: "obeys".into(),
                value: "pv=nrt".into(),
                key: "gas_rule".into(),
                confidence: 0.81,
                evidence_for: 5,
                evidence_against: 0,
                strength: "stable".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();
        world
            .upsert_belief(&Belief {
                domain: "chemistry".into(),
                subject: "gas".into(),
                predicate: "obeys".into(),
                value: "not_pv=nrt".into(),
                key: "gas_rule_conflict".into(),
                confidence: 0.52,
                evidence_for: 1,
                evidence_against: 3,
                strength: "split_candidate:test".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();
        world
            .upsert_causal(&CausalLink {
                domain: "chemistry".into(),
                cause: "gas_law".into(),
                effect: "chemistry_solve".into(),
                mechanism: "verified_explanation::ideal_gas".into(),
                confidence: 0.83,
                evidence_count: 5,
                last_observed: Some(Utc::now()),
            })
            .unwrap();

        let repo = LearningRepo::new(&db);
        repo.save_snapshot(
            "hypothesis_generation",
            &json!({
                "domains": ["chemistry"],
                "probes": [{
                    "domain": "chemistry",
                    "kind": "causal_mechanism_test",
                    "focus_key": "gas_rule",
                    "priority": 1.7
                }]
            }),
        )
        .unwrap();
        repo.save_snapshot(
            "world_model_revision",
            &json!({
                "domain": "chemistry",
                "revision_summary": {
                    "contradictions_found": 1,
                    "beliefs_weakened": 1
                }
            }),
        )
        .unwrap();

        let snapshot = WorkingMemoryEngine
            .build_snapshot(&db, "chemistry", Some("PV = nRT"), 8)
            .unwrap();
        assert_eq!(snapshot.focus_domain, "chemistry");
        assert!(snapshot.active_beliefs > 0);
        assert!(snapshot.active_hypotheses > 0);
        assert!(snapshot.active_contradictions > 0);
        assert!(!snapshot.items.is_empty());
        assert!(snapshot.salience_for_domain("chemistry") > 0.0);
    }

    #[test]
    fn build_snapshot_skips_noisy_causal_links() {
        let db = Db::open_in_memory().unwrap();
        let world = WorldModelRepo::new(&db);
        world
            .upsert_causal(&CausalLink {
                domain: "technology".into(),
                cause: "solution means ### 1. Problem Statement queue depth".into(),
                effect: "verified_explanation::Solution Strategy: We will solve for y and then convert back to x. Final Answer: 4".into(),
                mechanism: "verified_explanation::worked_solution".into(),
                confidence: 0.9,
                evidence_count: 2,
                last_observed: Some(Utc::now()),
            })
            .unwrap();

        let snapshot = WorkingMemoryEngine
            .build_snapshot(&db, "technology", Some("queue depth"), 8)
            .unwrap();
        assert!(!snapshot
            .items
            .iter()
            .any(|item| item.summary.contains("Problem Statement")));
    }
}
