//! World-model repository — replaces `data/memory/world_model_v2.json` (25 MB).
//!
//! The JSON file has four logical sections (`facts`, `causal_links`,
//! `schemas`, `beliefs`) plus a handful of metadata fields. Each section
//! becomes its own table; this repo spans all four so callers don't have
//! to compose four smaller repos for a common operation.

use crate::schema::Db;
use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Fact {
    pub domain: String,
    pub subject: String,
    pub predicate: String,
    pub value: String,
    pub key: String,
    pub confidence: f64,
    pub trust: f64,
    pub evidence_for: i64,
    pub evidence_against: i64,
    pub strength: String,
    pub valid_until: Option<DateTime<Utc>>,
    pub source: String,
}

impl Fact {
    pub fn simple(
        domain: impl Into<String>,
        subject: impl Into<String>,
        predicate: impl Into<String>,
    ) -> Self {
        Self {
            domain: domain.into(),
            subject: subject.into(),
            predicate: predicate.into(),
            value: String::new(),
            key: String::new(),
            confidence: 0.5,
            trust: 0.5,
            evidence_for: 0,
            evidence_against: 0,
            strength: "unknown".into(),
            valid_until: None,
            source: String::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalLink {
    pub domain: String,
    pub cause: String,
    pub effect: String,
    pub mechanism: String,
    pub confidence: f64,
    pub evidence_count: i64,
    pub last_observed: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Belief {
    pub domain: String,
    pub subject: String,
    pub predicate: String,
    pub value: String,
    pub key: String,
    pub confidence: f64,
    pub evidence_for: i64,
    pub evidence_against: i64,
    pub strength: String,
    pub valid_until: Option<DateTime<Utc>>,
    pub last_updated: Option<DateTime<Utc>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BeliefGraphEdge {
    pub domain: String,
    pub source_key: String,
    pub target_key: String,
    pub relation: String,
    pub weight: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalGapReport {
    pub domain: String,
    pub fact_count: i64,
    pub causal_link_count: i64,
    pub belief_count: i64,
    pub bootstrap_hypothesis_count: i64,
    pub weak_causal_links: i64,
    pub unsupported_facts: i64,
    pub mirrored_belief_ratio: f64,
    pub gap_score: f64,
}

pub struct WorldModelRepo<'a> {
    db: &'a Db,
}

impl<'a> WorldModelRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    // ── Facts ─────────────────────────────────────────────────────────

    /// Upsert on `(domain, subject, predicate, key)` — the uniqueness
    /// contract the Python world_model implicitly enforces.
    pub fn upsert_fact(&self, f: &Fact) -> Result<()> {
        let mut stmt = self.db.conn().prepare_cached(
            "INSERT INTO facts
                (domain, subject, predicate, value, key, confidence, trust,
                 evidence_for, evidence_against, strength, valid_until, source)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
             ON CONFLICT (domain, subject, predicate, key) DO UPDATE SET
                value = excluded.value,
                confidence = excluded.confidence,
                trust = excluded.trust,
                evidence_for = excluded.evidence_for,
                evidence_against = excluded.evidence_against,
                strength = excluded.strength,
                valid_until = excluded.valid_until,
                source = excluded.source,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
        )?;
        stmt.execute(params![
            f.domain,
            f.subject,
            f.predicate,
            f.value,
            f.key,
            f.confidence,
            f.trust,
            f.evidence_for,
            f.evidence_against,
            f.strength,
            f.valid_until.map(|d| d.to_rfc3339()),
            f.source,
        ])?;
        Ok(())
    }

    pub fn upsert_facts(db: &mut Db, facts: &[Fact]) -> Result<usize> {
        let tx = db.conn_mut().transaction()?;
        let mut n = 0;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO facts
                    (domain, subject, predicate, value, key, confidence, trust,
                     evidence_for, evidence_against, strength, valid_until, source)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12)
                 ON CONFLICT (domain, subject, predicate, key) DO UPDATE SET
                    value = excluded.value,
                    confidence = excluded.confidence,
                    trust = excluded.trust,
                    evidence_for = excluded.evidence_for,
                    evidence_against = excluded.evidence_against,
                    strength = excluded.strength,
                    valid_until = excluded.valid_until,
                    source = excluded.source,
                    updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            )?;
            for f in facts {
                stmt.execute(params![
                    f.domain,
                    f.subject,
                    f.predicate,
                    f.value,
                    f.key,
                    f.confidence,
                    f.trust,
                    f.evidence_for,
                    f.evidence_against,
                    f.strength,
                    f.valid_until.map(|d| d.to_rfc3339()),
                    f.source,
                ])?;
                n += 1;
            }
        }
        tx.commit()?;
        Ok(n)
    }

    pub fn fact_count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM facts", [], |r| r.get(0))?)
    }

    pub fn facts_by_domain(&self, domain: &str) -> Result<Vec<Fact>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, subject, predicate, value, key, confidence, trust,
                    evidence_for, evidence_against, strength, valid_until, source
             FROM facts WHERE domain = ?1
             ORDER BY confidence DESC",
        )?;
        let rows = stmt
            .query_map([domain], row_to_fact)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn fact_count_by_domain(&self, domain: &str) -> Result<i64> {
        Ok(self.db.conn().query_row(
            "SELECT COUNT(*) FROM facts WHERE domain = ?1",
            [domain],
            |row| row.get(0),
        )?)
    }

    // ── Causal links ──────────────────────────────────────────────────

    pub fn upsert_causal(&self, link: &CausalLink) -> Result<()> {
        let mut stmt = self.db.conn().prepare_cached(
            "INSERT INTO causal_links
                (domain, cause, effect, mechanism, confidence,
                 evidence_count, last_observed)
             VALUES (?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT (domain, cause, effect, mechanism) DO UPDATE SET
                confidence = excluded.confidence,
                evidence_count = causal_links.evidence_count + excluded.evidence_count,
                last_observed = excluded.last_observed",
        )?;
        stmt.execute(params![
            link.domain,
            link.cause,
            link.effect,
            link.mechanism,
            link.confidence,
            link.evidence_count,
            link.last_observed.map(|d| d.to_rfc3339()),
        ])?;
        Ok(())
    }

    pub fn causal_link_count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM causal_links", [], |r| r.get(0))?)
    }

    pub fn causal_links_for_domain(&self, domain: &str) -> Result<Vec<CausalLink>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, cause, effect, mechanism, confidence, evidence_count, last_observed
             FROM causal_links
             WHERE domain = ?1
             ORDER BY confidence DESC, evidence_count DESC",
        )?;
        let rows = stmt
            .query_map([domain], |row| {
                Ok(CausalLink {
                    domain: row.get(0)?,
                    cause: row.get(1)?,
                    effect: row.get(2)?,
                    mechanism: row.get(3)?,
                    confidence: row.get(4)?,
                    evidence_count: row.get(5)?,
                    last_observed: row
                        .get::<_, Option<String>>(6)?
                        .and_then(|v| chrono::DateTime::parse_from_rfc3339(&v).ok())
                        .map(|dt| dt.with_timezone(&Utc)),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // ── Beliefs ───────────────────────────────────────────────────────

    pub fn upsert_belief(&self, b: &Belief) -> Result<()> {
        let mut stmt = self.db.conn().prepare_cached(
            "INSERT INTO beliefs
                (domain, subject, predicate, value, key, confidence,
                 evidence_for, evidence_against, strength, valid_until, last_updated)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)
             ON CONFLICT (domain, subject, predicate, key) DO UPDATE SET
                value = excluded.value,
                confidence = excluded.confidence,
                evidence_for = excluded.evidence_for,
                evidence_against = excluded.evidence_against,
                strength = excluded.strength,
                last_updated = excluded.last_updated",
        )?;
        stmt.execute(params![
            b.domain,
            b.subject,
            b.predicate,
            b.value,
            b.key,
            b.confidence,
            b.evidence_for,
            b.evidence_against,
            b.strength,
            b.valid_until.map(|d| d.to_rfc3339()),
            b.last_updated.map(|d| d.to_rfc3339()),
        ])?;
        Ok(())
    }

    /// Fetch all beliefs for a domain ordered by confidence descending.
    pub fn beliefs_by_domain(&self, domain: &str) -> Result<Vec<Belief>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, subject, predicate, value, key, confidence,
                    evidence_for, evidence_against, strength, valid_until, last_updated
             FROM beliefs WHERE domain = ?1
             ORDER BY confidence DESC",
        )?;
        let rows = stmt
            .query_map([domain], |row| {
                let valid_until: Option<String> = row.get(9)?;
                let last_updated: Option<String> = row.get(10)?;
                Ok(Belief {
                    domain: row.get(0)?,
                    subject: row.get(1)?,
                    predicate: row.get(2)?,
                    value: row.get(3)?,
                    key: row.get(4)?,
                    confidence: row.get(5)?,
                    evidence_for: row.get(6)?,
                    evidence_against: row.get(7)?,
                    strength: row.get(8)?,
                    valid_until: valid_until
                        .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                        .map(|d| d.with_timezone(&Utc)),
                    last_updated: last_updated
                        .and_then(|s| chrono::DateTime::parse_from_rfc3339(&s).ok())
                        .map(|d| d.with_timezone(&Utc)),
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// All beliefs below a confidence threshold in a domain — used for decay.
    pub fn low_confidence_beliefs(&self, domain: &str, threshold: f64) -> Result<Vec<Belief>> {
        self.beliefs_by_domain(domain).map(|beliefs| {
            beliefs
                .into_iter()
                .filter(|b| b.confidence < threshold)
                .collect()
        })
    }

    pub fn mark_belief_split_candidate(
        &self,
        domain: &str,
        key: &str,
        reason: &str,
    ) -> Result<bool> {
        let beliefs = self.beliefs_by_domain(domain)?;
        let Some(mut belief) = beliefs.into_iter().find(|b| b.key == key) else {
            return Ok(false);
        };
        belief.last_updated = Some(Utc::now());
        belief.strength = format!("split_candidate:{reason}");
        self.upsert_belief(&belief)?;
        Ok(true)
    }

    pub fn merge_compatible_beliefs(&self, domain: &str) -> Result<usize> {
        let beliefs = self.beliefs_by_domain(domain)?;
        let mut groups = std::collections::HashMap::<(String, String, String), Vec<Belief>>::new();
        for belief in beliefs {
            groups
                .entry((
                    belief.subject.clone(),
                    belief.predicate.clone(),
                    belief.value.clone(),
                ))
                .or_default()
                .push(belief);
        }

        let mut merged = 0usize;
        for ((_subject, _predicate, _value), mut group) in groups {
            if group.len() < 2 {
                continue;
            }
            group.sort_by(|a, b| {
                b.confidence
                    .partial_cmp(&a.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| b.evidence_for.cmp(&a.evidence_for))
            });
            let mut primary = group.remove(0);
            primary.evidence_for += group.iter().map(|b| b.evidence_for).sum::<i64>();
            primary.evidence_against += group.iter().map(|b| b.evidence_against).sum::<i64>();
            primary.confidence = group
                .iter()
                .fold(primary.confidence, |acc, belief| acc.max(belief.confidence));
            primary.strength = "merged_belief_graph".into();
            primary.last_updated = Some(Utc::now());
            self.upsert_belief(&primary)?;

            for duplicate in group {
                self.db.conn().execute(
                    "DELETE FROM beliefs WHERE domain = ?1 AND key = ?2",
                    params![duplicate.domain, duplicate.key],
                )?;
                merged += 1;
            }
        }

        Ok(merged)
    }

    pub fn rewrite_belief_from_contradiction(
        &self,
        domain: &str,
        key: &str,
        counterpart: Option<&str>,
    ) -> Result<bool> {
        let beliefs = self.beliefs_by_domain(domain)?;
        let Some(mut belief) = beliefs.iter().find(|b| b.key == key).cloned() else {
            return Ok(false);
        };

        belief.evidence_against += 1;
        belief.confidence = (belief.confidence - 0.22).max(0.05);
        belief.last_updated = Some(Utc::now());

        if let Some(counterpart_key) = counterpart {
            if let Some(mut other) = beliefs
                .iter()
                .find(|b| b.key == counterpart_key && b.key != belief.key)
                .cloned()
            {
                other.evidence_against += 1;
                other.confidence = (other.confidence - 0.18).max(0.05);
                other.strength = "split_candidate:contradiction_cluster".into();
                other.last_updated = Some(Utc::now());
                self.upsert_belief(&other)?;

                belief.strength = "split_candidate:contradiction_cluster".into();
                self.upsert_schema_row(
                    domain,
                    &format!("contradiction::{}::{}", belief.subject, belief.predicate),
                    &json!({
                        "kind": "contradiction_cluster",
                        "subject": belief.subject,
                        "predicate": belief.predicate,
                        "alternatives": [belief.value, other.value],
                        "keys": [belief.key, other.key],
                    }),
                    0.58,
                    2,
                )?;
            } else {
                belief.strength = "rewritten_after_contradiction".into();
            }
        } else {
            belief.strength = "rewritten_after_contradiction".into();
        }

        self.upsert_belief(&belief)?;
        Ok(true)
    }

    pub fn belief_graph_by_domain(&self, domain: &str) -> Result<Vec<BeliefGraphEdge>> {
        let beliefs = self.beliefs_by_domain(domain)?;
        let mut edges = Vec::new();
        for (idx, left) in beliefs.iter().enumerate() {
            for right in beliefs.iter().skip(idx + 1) {
                if left.subject == right.subject && left.predicate == right.predicate {
                    if left.value == right.value {
                        edges.push(BeliefGraphEdge {
                            domain: domain.to_string(),
                            source_key: left.key.clone(),
                            target_key: right.key.clone(),
                            relation: "merge_candidate".into(),
                            weight: left.confidence.min(right.confidence),
                        });
                    } else {
                        edges.push(BeliefGraphEdge {
                            domain: domain.to_string(),
                            source_key: left.key.clone(),
                            target_key: right.key.clone(),
                            relation: "split_tension".into(),
                            weight: (left.evidence_against + right.evidence_against) as f64,
                        });
                    }
                }
            }
        }
        Ok(edges)
    }

    pub fn seed_beliefs_from_facts(&self, domain: &str, limit: usize) -> Result<usize> {
        if limit == 0 {
            return Ok(0);
        }
        let existing_beliefs = self.beliefs_by_domain(domain)?;
        let bootstrap_cap = limit.min(1);
        if existing_beliefs.len() >= bootstrap_cap {
            return Ok(0);
        }
        let existing: HashSet<String> = existing_beliefs
            .into_iter()
            .map(|belief| belief.key)
            .collect();
        let remaining = bootstrap_cap.saturating_sub(existing.len().min(bootstrap_cap));
        let mut seeded = 0usize;
        for fact in self.facts_by_domain(domain)?.into_iter() {
            if seeded >= remaining {
                break;
            }
            let key = if fact.key.trim().is_empty() {
                format!("{}::{}::{}", fact.subject, fact.predicate, fact.value)
            } else {
                fact.key.clone()
            };
            if existing.contains(&key) {
                continue;
            }
            let strong_fact =
                fact.confidence >= 0.94 && fact.evidence_for >= 8 && fact.evidence_against == 0;
            if !strong_fact {
                continue;
            }
            self.upsert_belief(&Belief {
                domain: fact.domain.clone(),
                subject: fact.subject.clone(),
                predicate: fact.predicate.clone(),
                value: fact.value.clone(),
                key,
                confidence: fact.confidence.clamp(0.18, 0.32),
                evidence_for: 1,
                evidence_against: fact.evidence_against,
                strength: "bootstrap_hypothesis_from_fact".into(),
                valid_until: fact.valid_until,
                last_updated: Some(Utc::now()),
            })?;
            seeded += 1;
        }
        Ok(seeded)
    }

    pub fn seed_beliefs_from_causal_links(&self, domain: &str, limit: usize) -> Result<usize> {
        if limit == 0 {
            return Ok(0);
        }
        let existing_beliefs = self.beliefs_by_domain(domain)?;
        let bootstrap_cap = limit.min(1);
        if existing_beliefs.len() >= bootstrap_cap {
            return Ok(0);
        }
        let existing: HashSet<String> = existing_beliefs
            .into_iter()
            .map(|belief| belief.key)
            .collect();
        let remaining = bootstrap_cap.saturating_sub(existing.len().min(bootstrap_cap));
        let mut seeded = 0usize;
        for link in self.causal_links_for_domain(domain)?.into_iter() {
            if seeded >= remaining {
                break;
            }
            let key = format!("{}__causes__{}", link.cause, link.effect);
            if existing.contains(&key) {
                continue;
            }
            let strong_link = link.confidence >= 0.9 && link.evidence_count >= 8;
            if !strong_link {
                continue;
            }
            self.upsert_belief(&Belief {
                domain: link.domain.clone(),
                subject: link.cause.clone(),
                predicate: "causes".into(),
                value: link.effect.clone(),
                key,
                confidence: link.confidence.clamp(0.2, 0.34),
                evidence_for: 1,
                evidence_against: 0,
                strength: format!("bootstrap_hypothesis_from_causal:{}", link.mechanism),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })?;
            seeded += 1;
        }
        Ok(seeded)
    }

    pub fn belief_mirroring_score(&self, domain: &str) -> Result<f64> {
        let beliefs = self.beliefs_by_domain(domain)?;
        if beliefs.is_empty() {
            return Ok(0.0);
        }
        let mirrored = beliefs
            .iter()
            .filter(|belief| {
                belief.strength.starts_with("bootstrap_hypothesis_from_")
                    || belief.strength.starts_with("seeded_from_")
                    || (belief.evidence_for <= 1 && belief.evidence_against == 0)
            })
            .count();
        Ok(mirrored as f64 / beliefs.len() as f64)
    }

    pub fn causal_gap_report(&self, domain: &str) -> Result<CausalGapReport> {
        let facts = self.fact_count_by_domain(domain)?;
        let causal_links = self.causal_links_for_domain(domain)?;
        let beliefs = self.beliefs_by_domain(domain)?;
        let weak_causal_links = causal_links
            .iter()
            .filter(|link| link.confidence < 0.75 || link.evidence_count < 3)
            .count() as i64;
        let bootstrap_hypothesis_count = beliefs
            .iter()
            .filter(|belief| belief.strength.starts_with("bootstrap_hypothesis_from_"))
            .count() as i64;
        let mirrored_belief_ratio = self.belief_mirroring_score(domain)?;
        let unsupported_facts = facts.saturating_sub(causal_links.len() as i64);
        let fact_pressure = if facts > 0 {
            unsupported_facts as f64 / facts as f64
        } else {
            0.0
        };
        let weak_link_pressure = if !causal_links.is_empty() {
            weak_causal_links as f64 / causal_links.len() as f64
        } else if facts > 0 {
            1.0
        } else {
            0.0
        };
        let gap_score =
            (fact_pressure * 0.45) + (weak_link_pressure * 0.35) + (mirrored_belief_ratio * 0.20);

        Ok(CausalGapReport {
            domain: domain.to_string(),
            fact_count: facts,
            causal_link_count: causal_links.len() as i64,
            belief_count: beliefs.len() as i64,
            bootstrap_hypothesis_count,
            weak_causal_links,
            unsupported_facts,
            mirrored_belief_ratio,
            gap_score: gap_score.clamp(0.0, 1.0),
        })
    }

    pub fn promote_schema_from_cluster(&self, domain: &str) -> Result<usize> {
        let causal_links = self.causal_links_for_domain(domain)?;
        let mut by_mechanism = HashMap::<String, Vec<&CausalLink>>::new();
        for link in &causal_links {
            let mechanism = link.mechanism.trim();
            if mechanism.is_empty() {
                continue;
            }
            by_mechanism
                .entry(mechanism.to_string())
                .or_default()
                .push(link);
        }

        let mut promoted = 0usize;
        for (mechanism, links) in by_mechanism {
            if links.len() < 2 {
                continue;
            }
            let avg_confidence =
                links.iter().map(|link| link.confidence).sum::<f64>() / links.len() as f64;
            let match_count = links
                .iter()
                .map(|link| link.evidence_count.max(1))
                .sum::<i64>()
                .max(links.len() as i64);
            self.upsert_schema_row(
                domain,
                &format!("mechanism::{mechanism}"),
                &json!({
                    "kind": "mechanism_cluster",
                    "mechanism": mechanism,
                    "links": links.iter().map(|link| {
                        json!({
                            "cause": link.cause,
                            "effect": link.effect,
                            "confidence": link.confidence,
                            "evidence_count": link.evidence_count,
                        })
                    }).collect::<Vec<Value>>(),
                }),
                avg_confidence,
                match_count,
            )?;
            promoted += 1;
        }

        Ok(promoted)
    }

    pub fn actionable_gap_reports(&self, limit: usize) -> Result<Vec<CausalGapReport>> {
        let mut reports = self
            .tracked_domains()?
            .into_iter()
            .map(|domain| self.causal_gap_report(&domain))
            .collect::<Result<Vec<_>>>()?;
        reports.retain(|report| {
            report.weak_causal_links > 0
                || report.bootstrap_hypothesis_count > 0
                || report.unsupported_facts > 0
        });
        reports.sort_by(|a, b| {
            b.gap_score
                .partial_cmp(&a.gap_score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| b.weak_causal_links.cmp(&a.weak_causal_links))
                .then_with(|| {
                    b.bootstrap_hypothesis_count
                        .cmp(&a.bootstrap_hypothesis_count)
                })
                .then_with(|| b.unsupported_facts.cmp(&a.unsupported_facts))
                .then_with(|| a.domain.cmp(&b.domain))
        });
        if reports.len() > limit {
            reports.truncate(limit);
        }
        Ok(reports)
    }

    pub fn belief_count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM beliefs", [], |r| r.get(0))?)
    }

    // ── Schemas ───────────────────────────────────────────────────────

    pub fn schema_count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM schemas", [], |r| r.get(0))?)
    }

    // ── Aggregate stats (mirrors Python world_model.report()) ─────────

    pub fn report(&self) -> Result<WorldModelReport> {
        let domains = self.tracked_domains()?;
        let avg_gap_score = if domains.is_empty() {
            0.0
        } else {
            domains
                .iter()
                .map(|domain| {
                    self.causal_gap_report(domain)
                        .map(|report| report.gap_score)
                })
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .sum::<f64>()
                / domains.len() as f64
        };
        let mirrored_belief_ratio = if domains.is_empty() {
            0.0
        } else {
            domains
                .iter()
                .map(|domain| self.belief_mirroring_score(domain))
                .collect::<Result<Vec<_>>>()?
                .into_iter()
                .sum::<f64>()
                / domains.len() as f64
        };
        let weak_causal_links = domains
            .iter()
            .map(|domain| {
                self.causal_gap_report(domain)
                    .map(|report| report.weak_causal_links)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .sum::<i64>();
        let bootstrap_hypothesis_count = domains
            .iter()
            .map(|domain| {
                self.causal_gap_report(domain)
                    .map(|report| report.bootstrap_hypothesis_count)
            })
            .collect::<Result<Vec<_>>>()?
            .into_iter()
            .sum::<i64>();
        Ok(WorldModelReport {
            fact_count: self.fact_count()?,
            causal_link_count: self.causal_link_count()?,
            schema_count: self.schema_count()?,
            belief_count: self.belief_count()?,
            bootstrap_hypothesis_count,
            weak_causal_links,
            mirrored_belief_ratio,
            avg_gap_score,
        })
    }

    fn upsert_schema_row(
        &self,
        domain: &str,
        name: &str,
        body: &Value,
        confidence: f64,
        match_count: i64,
    ) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO schemas (domain, name, body_json, confidence, match_count)
             VALUES (?1, ?2, ?3, ?4, ?5)
             ON CONFLICT (domain, name) DO UPDATE SET
                body_json = excluded.body_json,
                confidence = MAX(schemas.confidence, excluded.confidence),
                match_count = MAX(schemas.match_count, excluded.match_count)",
            params![
                domain,
                name,
                serde_json::to_string(body)?,
                confidence,
                match_count
            ],
        )?;
        Ok(())
    }

    fn tracked_domains(&self) -> Result<Vec<String>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain FROM facts
             UNION
             SELECT domain FROM causal_links
             UNION
             SELECT domain FROM beliefs",
        )?;
        let rows = stmt
            .query_map([], |row| row.get::<_, String>(0))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorldModelReport {
    pub fact_count: i64,
    pub causal_link_count: i64,
    pub schema_count: i64,
    pub belief_count: i64,
    pub bootstrap_hypothesis_count: i64,
    pub weak_causal_links: i64,
    pub mirrored_belief_ratio: f64,
    pub avg_gap_score: f64,
}

fn row_to_fact(row: &rusqlite::Row<'_>) -> rusqlite::Result<Fact> {
    let valid_until: Option<String> = row.get(10)?;
    Ok(Fact {
        domain: row.get(0)?,
        subject: row.get(1)?,
        predicate: row.get(2)?,
        value: row.get(3)?,
        key: row.get(4)?,
        confidence: row.get(5)?,
        trust: row.get(6)?,
        evidence_for: row.get(7)?,
        evidence_against: row.get(8)?,
        strength: row.get(9)?,
        valid_until: valid_until
            .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
            .map(|d| d.with_timezone(&Utc)),
        source: row.get(11)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upsert_fact_is_idempotent() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        let f = Fact::simple("arithmetic", "sum", "is_commutative");
        repo.upsert_fact(&f).unwrap();
        repo.upsert_fact(&f).unwrap();
        assert_eq!(repo.fact_count().unwrap(), 1);
    }

    #[test]
    fn upsert_causal_accumulates_evidence() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        let base = CausalLink {
            domain: "arithmetic".into(),
            cause: "x+0".into(),
            effect: "x".into(),
            mechanism: "zero is additive identity".into(),
            confidence: 0.99,
            evidence_count: 5,
            last_observed: None,
        };
        repo.upsert_causal(&base).unwrap();
        repo.upsert_causal(&base).unwrap();
        let total: i64 = db
            .conn()
            .query_row("SELECT evidence_count FROM causal_links", [], |r| r.get(0))
            .unwrap();
        assert_eq!(total, 10);
    }

    #[test]
    fn report_counts_are_zero_for_fresh_db() {
        let db = Db::open_in_memory().unwrap();
        let report = WorldModelRepo::new(&db).report().unwrap();
        assert_eq!(report.fact_count, 0);
        assert_eq!(report.causal_link_count, 0);
        assert_eq!(report.schema_count, 0);
        assert_eq!(report.belief_count, 0);
        assert_eq!(report.bootstrap_hypothesis_count, 0);
        assert_eq!(report.weak_causal_links, 0);
        assert_eq!(report.mirrored_belief_ratio, 0.0);
        assert_eq!(report.avg_gap_score, 0.0);
    }

    #[test]
    fn facts_filtered_by_domain() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[
                Fact::simple("arithmetic", "s1", "p"),
                Fact::simple("logic", "s2", "p"),
                Fact::simple("arithmetic", "s3", "p"),
            ],
        )
        .unwrap();
        let repo = WorldModelRepo::new(&db);
        assert_eq!(repo.facts_by_domain("arithmetic").unwrap().len(), 2);
        assert_eq!(repo.facts_by_domain("logic").unwrap().len(), 1);
    }

    #[test]
    fn merge_compatible_beliefs_collapses_duplicates() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "force".into(),
            predicate: "predicts".into(),
            value: "motion".into(),
            key: "b1".into(),
            confidence: 0.7,
            evidence_for: 2,
            evidence_against: 0,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "force".into(),
            predicate: "predicts".into(),
            value: "motion".into(),
            key: "b2".into(),
            confidence: 0.8,
            evidence_for: 3,
            evidence_against: 1,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();

        let merged = repo.merge_compatible_beliefs("physics").unwrap();
        assert_eq!(merged, 1);
        let beliefs = repo.beliefs_by_domain("physics").unwrap();
        assert_eq!(beliefs.len(), 1);
        assert_eq!(beliefs[0].evidence_for, 5);
        assert_eq!(beliefs[0].strength, "merged_belief_graph");
    }

    #[test]
    fn seed_beliefs_from_facts_and_causal_links_populates_belief_store() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_fact(&Fact {
            domain: "chemistry".into(),
            subject: "water".into(),
            predicate: "is".into(),
            value: "polar".into(),
            key: "water_is_polar".into(),
            confidence: 0.96,
            trust: 0.6,
            evidence_for: 9,
            evidence_against: 0,
            strength: "verified".into(),
            valid_until: None,
            source: "test".into(),
        })
        .unwrap();
        repo.upsert_causal(&CausalLink {
            domain: "chemistry".into(),
            cause: "heat".into(),
            effect: "reaction_rate_increase".into(),
            mechanism: "kinetics".into(),
            confidence: 0.92,
            evidence_count: 9,
            last_observed: Some(Utc::now()),
        })
        .unwrap();

        assert_eq!(repo.seed_beliefs_from_facts("chemistry", 8).unwrap(), 1);
        assert_eq!(
            repo.seed_beliefs_from_causal_links("chemistry", 8).unwrap(),
            0
        );
        assert_eq!(repo.belief_count().unwrap(), 1);
        assert_eq!(repo.seed_beliefs_from_facts("chemistry", 1).unwrap(), 0);
        assert_eq!(
            repo.seed_beliefs_from_causal_links("chemistry", 1).unwrap(),
            0
        );
    }

    #[test]
    fn causal_gap_report_detects_bootstrap_mirroring() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_fact(&Fact {
            domain: "biology".into(),
            subject: "mitochondria".into(),
            predicate: "function".into(),
            value: "energy_production".into(),
            key: "mitochondria_function".into(),
            confidence: 0.97,
            trust: 0.92,
            evidence_for: 10,
            evidence_against: 0,
            strength: "verified".into(),
            valid_until: None,
            source: "test".into(),
        })
        .unwrap();

        assert_eq!(repo.seed_beliefs_from_facts("biology", 4).unwrap(), 1);
        let report = repo.causal_gap_report("biology").unwrap();
        assert_eq!(report.bootstrap_hypothesis_count, 1);
        assert_eq!(report.unsupported_facts, 1);
        assert!(report.mirrored_belief_ratio >= 0.99);
        assert!(report.gap_score > 0.6);
    }

    #[test]
    fn rewrite_belief_from_contradiction_creates_schema_signal() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "light".into(),
            predicate: "state".into(),
            value: "wave".into(),
            key: "light_wave".into(),
            confidence: 0.8,
            evidence_for: 4,
            evidence_against: 0,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "light".into(),
            predicate: "state".into(),
            value: "particle".into(),
            key: "light_particle".into(),
            confidence: 0.75,
            evidence_for: 3,
            evidence_against: 0,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();

        assert!(repo
            .rewrite_belief_from_contradiction("physics", "light_wave", Some("light_particle"))
            .unwrap());
        assert_eq!(repo.schema_count().unwrap(), 1);
        let beliefs = repo.beliefs_by_domain("physics").unwrap();
        assert!(beliefs.iter().all(|belief| {
            belief.strength == "split_candidate:contradiction_cluster"
                || belief.strength == "rewritten_after_contradiction"
        }));
    }

    #[test]
    fn promote_schema_from_cluster_creates_mechanism_schema() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_causal(&CausalLink {
            domain: "technology".into(),
            cause: "borrow_check".into(),
            effect: "compiler_accepts".into(),
            mechanism: "ownership".into(),
            confidence: 0.82,
            evidence_count: 2,
            last_observed: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_causal(&CausalLink {
            domain: "technology".into(),
            cause: "lifetime_elision".into(),
            effect: "compiler_accepts".into(),
            mechanism: "ownership".into(),
            confidence: 0.87,
            evidence_count: 3,
            last_observed: Some(Utc::now()),
        })
        .unwrap();

        assert_eq!(repo.promote_schema_from_cluster("technology").unwrap(), 1);
        assert_eq!(repo.schema_count().unwrap(), 1);
    }

    #[test]
    fn actionable_gap_reports_prioritize_unresolved_domains() {
        let mut db = Db::open_in_memory().unwrap();
        WorldModelRepo::upsert_facts(&mut db, &[Fact::simple("chemistry", "reaction", "rate")])
            .unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_causal(&CausalLink {
            domain: "technology".into(),
            cause: "queue_depth".into(),
            effect: "coordination_cost".into(),
            mechanism: "contention".into(),
            confidence: 0.6,
            evidence_count: 1,
            last_observed: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_causal(&CausalLink {
            domain: "physics".into(),
            cause: "force".into(),
            effect: "acceleration".into(),
            mechanism: "newton".into(),
            confidence: 0.92,
            evidence_count: 4,
            last_observed: Some(Utc::now()),
        })
        .unwrap();

        let reports = repo.actionable_gap_reports(8).unwrap();
        let domains = reports
            .iter()
            .map(|report| report.domain.as_str())
            .collect::<Vec<_>>();
        assert!(domains.contains(&"chemistry"));
        assert!(domains.contains(&"technology"));
        assert!(!domains.contains(&"physics"));
        assert_eq!(
            reports.first().map(|report| report.domain.as_str()),
            Some("chemistry")
        );
    }
}
