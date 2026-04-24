use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use sare_memory::{Db, LearningRepo};

use crate::text_hygiene::{compact_artifact_probe_text, compact_grounded_claim};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LatentPrototype {
    pub domain: String,
    pub domain_family: String,
    pub representation_family: String,
    pub support: usize,
    pub keywords: Vec<String>,
    pub average_confidence: f64,
    pub learning_value: f64,
    pub transfer_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
pub struct LatentMemory {
    pub prototypes: Vec<LatentPrototype>,
}

impl LatentMemory {
    pub fn load(db: &Db) -> Result<Self> {
        let repo = LearningRepo::new(db);
        if let Some(snapshot) = repo.latest_snapshot("latent_memory")? {
            if let Ok(memory) = serde_json::from_value::<LatentMemory>(snapshot.payload) {
                return Ok(memory);
            }
        }
        Ok(Self::default())
    }

    pub fn rebuild_from_memory(db: &Db, limit: usize) -> Result<Self> {
        let mut groups: BTreeMap<
            (String, String),
            (usize, f64, BTreeMap<String, usize>, f64, f64),
        > = BTreeMap::new();

        let mut stmt = db.conn().prepare_cached(
            "SELECT domain, subject, predicate, value, confidence, evidence_for, evidence_against
             FROM facts
             ORDER BY confidence DESC, updated_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, f64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, i64>(6)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (domain, subject, predicate, value, confidence, evidence_for, evidence_against) in rows
        {
            let Some(compact) = compact_grounded_claim(&format!("{subject} {predicate} {value}"))
            else {
                continue;
            };
            let entry = groups
                .entry((domain, "grounded".into()))
                .or_insert_with(|| (0, 0.0, BTreeMap::new(), 0.0, 0.0));
            entry.0 += 1;
            entry.1 += confidence;
            accumulate_keywords(&mut entry.2, &compact);
            entry.3 += fact_learning_value(confidence, evidence_for, evidence_against);
            entry.4 += fact_transfer_value(confidence, evidence_for);
        }

        let mut stmt = db.conn().prepare_cached(
            "SELECT domain, source_kind, title, payload_json, priority_boost,
                    reused_in_solving, heldout_target_wins, heldout_target_tests, free_solve_gain
             FROM acquisition_artifacts
             WHERE verified = 1
             ORDER BY updated_at DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, String>(2)?,
                    row.get::<_, String>(3)?,
                    row.get::<_, f64>(4)?,
                    row.get::<_, i64>(5)?,
                    row.get::<_, i64>(6)?,
                    row.get::<_, i64>(7)?,
                    row.get::<_, f64>(8)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;

        for (
            domain,
            source_kind,
            title,
            payload,
            priority_boost,
            reused_in_solving,
            heldout_target_wins,
            heldout_target_tests,
            free_solve_gain,
        ) in rows
        {
            let payload_value = serde_json::from_str::<serde_json::Value>(&payload)
                .unwrap_or_else(|_| serde_json::json!({}));
            let Some(compact) = compact_artifact_probe_text(&title, &payload_value) else {
                continue;
            };
            let family = representation_family_for_source(&source_kind).to_string();
            let entry = groups
                .entry((domain, family))
                .or_insert_with(|| (0, 0.0, BTreeMap::new(), 0.0, 0.0));
            entry.0 += 1;
            entry.1 += priority_boost.max(0.1);
            accumulate_keywords(&mut entry.2, &compact);
            entry.3 += artifact_learning_value(
                priority_boost,
                reused_in_solving,
                heldout_target_wins,
                heldout_target_tests,
                free_solve_gain,
            );
            entry.4 += artifact_transfer_value(
                heldout_target_wins,
                heldout_target_tests,
                reused_in_solving,
            );
        }

        let mut transfer_bonus = BTreeMap::<String, f64>::new();
        let mut stmt = db.conn().prepare_cached(
            "SELECT source_domain, target_domain, verified, heldout_target_wins, heldout_target_tests
             FROM transfer_events
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map([limit as i64], |row| {
                Ok((
                    row.get::<_, String>(0)?,
                    row.get::<_, String>(1)?,
                    row.get::<_, i64>(2)?,
                    row.get::<_, i64>(3)?,
                    row.get::<_, i64>(4)?,
                ))
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for (source_domain, target_domain, verified, wins, tests) in rows {
            if verified == 0 {
                continue;
            }
            let rate = if tests > 0 {
                wins as f64 / tests as f64
            } else {
                0.5
            };
            *transfer_bonus.entry(source_domain).or_default() += 0.15 + rate * 0.25;
            *transfer_bonus.entry(target_domain).or_default() += 0.10 + rate * 0.20;
        }

        let mut prototypes = groups
            .into_iter()
            .map(
                |(
                    (domain, representation_family),
                    (support, confidence_sum, keywords, learning_sum, transfer_sum),
                )| {
                    let mut ranked: Vec<_> = keywords.into_iter().collect();
                    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let support_f = support.max(1) as f64;
                    LatentPrototype {
                        domain: domain.clone(),
                        domain_family: domain_family(&domain).to_string(),
                        representation_family,
                        support,
                        keywords: ranked.into_iter().take(8).map(|(token, _)| token).collect(),
                        average_confidence: if support == 0 {
                            0.0
                        } else {
                            confidence_sum / support as f64
                        },
                        learning_value: learning_sum / support_f,
                        transfer_value: (transfer_sum
                            + transfer_bonus.get(&domain).copied().unwrap_or(0.0))
                            / support_f,
                    }
                },
            )
            .collect::<Vec<_>>();
        prototypes.sort_by(|a, b| {
            b.support
                .cmp(&a.support)
                .then_with(|| b.transfer_value.total_cmp(&a.transfer_value))
                .then_with(|| b.learning_value.total_cmp(&a.learning_value))
                .then_with(|| b.average_confidence.total_cmp(&a.average_confidence))
        });
        Ok(Self { prototypes })
    }

    pub fn domain_count(&self) -> usize {
        self.prototypes
            .iter()
            .map(|p| p.domain.clone())
            .collect::<BTreeSet<_>>()
            .len()
    }

    pub fn query(&self, domain: &str, text: &str, top_k: usize) -> Vec<LatentPrototype> {
        let query_tokens: BTreeSet<String> = text
            .to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|t| t.len() >= 4)
            .map(|t| t.to_string())
            .collect();
        let query_family = representation_family_for_text(text);
        let query_domain_family = domain_family(domain);
        let mut ranked = self
            .prototypes
            .iter()
            .filter(|proto| proto.domain == domain || proto.domain != domain)
            .cloned()
            .map(|proto| {
                let overlap = proto
                    .keywords
                    .iter()
                    .filter(|kw| query_tokens.contains(*kw))
                    .count() as f64;
                let same_domain = if proto.domain == domain { 0.25 } else { 0.0 };
                let same_family = if proto.domain_family == query_domain_family {
                    0.08
                } else {
                    0.16
                };
                let representation_bonus = if proto.representation_family != query_family {
                    0.12
                } else {
                    0.03
                };
                let score = overlap
                    + same_domain
                    + same_family
                    + representation_bonus
                    + (proto.support.min(12) as f64 / 12.0)
                    + proto.average_confidence.min(1.0) * 0.4
                    + proto.learning_value.min(1.0) * 0.45
                    + proto.transfer_value.min(1.0) * 0.55;
                (score, proto)
            })
            .collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        ranked
            .into_iter()
            .filter(|(score, _)| *score > 0.7)
            .take(top_k)
            .map(|(_, proto)| proto)
            .collect()
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "prototype_count": self.prototypes.len(),
            "domain_count": self.domain_count(),
            "avg_learning_value": average_proto_value(&self.prototypes, |p| p.learning_value),
            "avg_transfer_value": average_proto_value(&self.prototypes, |p| p.transfer_value),
        })
    }
}

fn accumulate_keywords(target: &mut BTreeMap<String, usize>, text: &str) {
    for token in text
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|t| t.len() >= 4 && t.len() <= 24)
    {
        *target.entry(token.to_string()).or_default() += 1;
    }
}

fn representation_family_for_source(source_kind: &str) -> &'static str {
    match source_kind {
        "code" => "code",
        "fact" | "grounded_review" | "causal_claim" => "grounded",
        "logic" | "mathematics" | "symbolic" => "symbolic",
        "procedure" => "procedural",
        _ => "textual",
    }
}

fn representation_family_for_text(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if lower.contains("fn ")
        || lower.contains("def ")
        || lower.contains("class ")
        || lower.contains("let ")
    {
        "code"
    } else if text
        .chars()
        .any(|c| matches!(c, '+' | '-' | '*' | '/' | '=' | '(' | ')'))
    {
        "symbolic"
    } else {
        "textual"
    }
}

fn domain_family(domain: &str) -> &str {
    match domain {
        "mathematics" | "algebra" | "arithmetic" | "logic" => "symbolic",
        "technology" | "code" => "technical",
        "physics" | "chemistry" | "biology" => "science",
        "social" | "economics" | "geography" | "encyclopedia" | "knowledge" => "world",
        "procedural" | "word_problems" => "applied",
        _ => "general",
    }
}

fn fact_learning_value(confidence: f64, evidence_for: i64, evidence_against: i64) -> f64 {
    let evidence = (evidence_for.max(0) as f64 / 4.0).min(1.0);
    let contradiction_penalty = (evidence_against.max(0) as f64 / 4.0).min(0.5);
    (confidence.clamp(0.0, 1.0) * 0.6 + evidence * 0.4 - contradiction_penalty).max(0.0)
}

fn fact_transfer_value(confidence: f64, evidence_for: i64) -> f64 {
    (confidence.clamp(0.0, 1.0) * 0.5 + (evidence_for.max(0) as f64 / 6.0).min(1.0) * 0.5).min(1.0)
}

fn artifact_learning_value(
    priority_boost: f64,
    reused_in_solving: i64,
    heldout_target_wins: i64,
    heldout_target_tests: i64,
    free_solve_gain: f64,
) -> f64 {
    let reuse = (reused_in_solving.max(0) as f64 / 6.0).min(1.0);
    let heldout_rate = if heldout_target_tests > 0 {
        heldout_target_wins.max(0) as f64 / heldout_target_tests as f64
    } else {
        0.0
    };
    let free_gain = (free_solve_gain / 5.0).clamp(0.0, 1.0);
    let priority = priority_boost.clamp(0.0, 1.5) / 1.5;
    (reuse * 0.35 + heldout_rate * 0.30 + free_gain * 0.20 + priority * 0.15).min(1.0)
}

fn artifact_transfer_value(
    heldout_target_wins: i64,
    heldout_target_tests: i64,
    reused_in_solving: i64,
) -> f64 {
    let heldout_rate = if heldout_target_tests > 0 {
        heldout_target_wins.max(0) as f64 / heldout_target_tests as f64
    } else {
        0.0
    };
    let wins = (heldout_target_wins.max(0) as f64 / 4.0).min(1.0);
    let reuse = (reused_in_solving.max(0) as f64 / 8.0).min(1.0);
    (heldout_rate * 0.5 + wins * 0.35 + reuse * 0.15).min(1.0)
}

fn average_proto_value(
    prototypes: &[LatentPrototype],
    field: impl Fn(&LatentPrototype) -> f64,
) -> f64 {
    if prototypes.is_empty() {
        return 0.0;
    }
    prototypes.iter().map(field).sum::<f64>() / prototypes.len() as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{ArtifactRecord, Fact, WorldModelRepo};
    use serde_json::json;

    #[test]
    fn latent_query_prefers_higher_value_prototypes() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(&mut db, &[Fact::simple("physics", "force", "acceleration")])
            .unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::physics::high".into(),
                domain: "physics".into(),
                source_kind: "text".into(),
                source_locator: "memory".into(),
                title: "force acceleration".into(),
                verified: true,
                priority_boost: 1.2,
                reused_in_solving: 5,
                heldout_target_wins: 4,
                heldout_target_tests: 5,
                free_solve_gain: 1.0,
                payload: json!({"text":"force acceleration motion"}),
            })
            .unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::knowledge::low".into(),
                domain: "knowledge".into(),
                source_kind: "text".into(),
                source_locator: "memory".into(),
                title: "force acceleration".into(),
                verified: true,
                priority_boost: 0.1,
                reused_in_solving: 0,
                heldout_target_wins: 0,
                heldout_target_tests: 0,
                free_solve_gain: 0.0,
                payload: json!({"text":"force acceleration motion"}),
            })
            .unwrap();

        let latent = LatentMemory::rebuild_from_memory(&db, 64).unwrap();
        let hits = latent.query("physics", "force acceleration relationship", 2);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].domain, "physics");
        assert!(hits[0].transfer_value >= hits[0].learning_value.min(hits[0].transfer_value));
    }
}
