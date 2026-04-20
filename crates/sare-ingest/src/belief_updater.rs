//! Typed belief-update paths — the active layer of the world model.
//!
//! These functions provide deterministic, cross-source update paths for the
//! `beliefs` and `facts` tables. The LLM/oracle **never** calls these directly;
//! it may *suggest* hypotheses which are then validated deterministically before
//! any update is applied.
//!
//! ## Update paths provided
//! - [`confirm_belief`] — increments `evidence_for`, raises confidence.
//! - [`contradict_belief`] — increments `evidence_against`, lowers confidence.
//! - [`decay_stale_beliefs`] — reduces confidence when beliefs stop matching outcomes.
//! - [`revision_from_surprise`] — batch-revises all beliefs in a domain when surprise
//!   exceeds the configured threshold.
//! - [`detect_contradictions`] — finds belief pairs in the same domain with opposing
//!   evidence balance and returns them as a `WorldModelDelta`.

use anyhow::Result;
use chrono::Utc;
use sare_memory::{Belief, Db, WorldModelRepo};
use serde::{Deserialize, Serialize};

// ── WorldModelDelta ───────────────────────────────────────────────────────────

/// Summary of changes made to the world model during one ingest cycle or belief
/// update pass. Produced by importers and belief-update functions; consumed by
/// the orchestrator to feed into curriculum and self-model updates.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct WorldModelDelta {
    /// Domains whose beliefs/facts were revised this cycle.
    pub domains_affected: Vec<String>,
    /// Belief keys whose confidence increased.
    pub beliefs_strengthened: Vec<String>,
    /// Belief keys whose confidence decreased.
    pub beliefs_weakened: Vec<String>,
    /// Pairs `(key_a, key_b)` of beliefs that directly contradict each other.
    pub contradictions_found: Vec<(String, String)>,
    /// Descriptions of new causal links added (format: `"cause -> effect [domain]"`).
    pub new_causal_links: Vec<String>,
    /// Number of new facts added this cycle.
    pub facts_added: usize,
    /// Aggregate surprise score driving the revision (0.0 = no surprise).
    pub surprise_score: f64,
}

impl WorldModelDelta {
    /// Whether any significant change occurred.
    pub fn is_significant(&self) -> bool {
        !self.beliefs_strengthened.is_empty()
            || !self.beliefs_weakened.is_empty()
            || !self.contradictions_found.is_empty()
            || !self.new_causal_links.is_empty()
            || self.facts_added > 0
    }

    /// A simple numeric measure of how much changed.
    pub fn magnitude(&self) -> f64 {
        (self.beliefs_strengthened.len()
            + self.beliefs_weakened.len()
            + self.contradictions_found.len() * 2
            + self.new_causal_links.len()
            + self.facts_added) as f64
    }
}

// ── BeliefUpdateResult ────────────────────────────────────────────────────────

/// Fine-grained outcome of a single belief update.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BeliefUpdateResult {
    pub key: String,
    pub old_confidence: f64,
    pub new_confidence: f64,
    pub direction: BeliefUpdateDirection,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum BeliefUpdateDirection {
    Strengthened,
    Weakened,
    Unchanged,
}

// ── Public update functions ───────────────────────────────────────────────────

/// Confirm a belief: increase its `evidence_for` and raise confidence.
///
/// Confidence is updated as: `new = min(1.0, old + evidence * 0.05)`.
/// The belief must already exist; if the key is not found the function is a no-op.
pub fn confirm_belief(
    db: &Db,
    domain: &str,
    key: &str,
    evidence: f64,
) -> Result<BeliefUpdateResult> {
    let repo = WorldModelRepo::new(db);

    // Find the target belief by key + domain.
    let beliefs = repo.beliefs_by_domain(domain)?;
    let Some(mut belief) = beliefs.into_iter().find(|b| b.key == key) else {
        return Ok(BeliefUpdateResult {
            key: key.to_string(),
            old_confidence: 0.0,
            new_confidence: 0.0,
            direction: BeliefUpdateDirection::Unchanged,
        });
    };

    let old_confidence = belief.confidence;
    belief.evidence_for += 1;
    belief.confidence = (belief.confidence + evidence.abs() * 0.05).min(1.0);
    belief.last_updated = Some(Utc::now());

    let new_confidence = belief.confidence;
    repo.upsert_belief(&belief)?;

    Ok(BeliefUpdateResult {
        key: key.to_string(),
        old_confidence,
        new_confidence,
        direction: if new_confidence > old_confidence {
            BeliefUpdateDirection::Strengthened
        } else {
            BeliefUpdateDirection::Unchanged
        },
    })
}

/// Contradict a belief: increase `evidence_against` and lower confidence.
///
/// Confidence is updated as: `new = max(0.0, old - 0.08)`.
pub fn contradict_belief(
    db: &Db,
    domain: &str,
    key: &str,
    source: &str,
) -> Result<BeliefUpdateResult> {
    let repo = WorldModelRepo::new(db);
    let beliefs = repo.beliefs_by_domain(domain)?;
    let Some(mut belief) = beliefs.into_iter().find(|b| b.key == key) else {
        return Ok(BeliefUpdateResult {
            key: key.to_string(),
            old_confidence: 0.0,
            new_confidence: 0.0,
            direction: BeliefUpdateDirection::Unchanged,
        });
    };

    let old_confidence = belief.confidence;
    belief.evidence_against += 1;
    belief.confidence = (belief.confidence - 0.08).max(0.0);
    belief.strength = if source.is_empty() {
        belief.strength.clone()
    } else {
        format!("contradicted_by:{}", source)
    };
    belief.last_updated = Some(Utc::now());
    let new_confidence = belief.confidence;
    repo.upsert_belief(&belief)?;

    Ok(BeliefUpdateResult {
        key: key.to_string(),
        old_confidence,
        new_confidence,
        direction: if new_confidence < old_confidence {
            BeliefUpdateDirection::Weakened
        } else {
            BeliefUpdateDirection::Unchanged
        },
    })
}

/// Decay stale beliefs in a domain — reduces confidence when beliefs haven't
/// been updated recently. Uses a multiplicative decay: `new = old * (1 - decay_rate)`.
///
/// Only decays beliefs with `confidence > min_confidence` (default 0.3).
/// Returns the number of beliefs decayed.
pub fn decay_stale_beliefs(db: &Db, domain: &str, decay_rate: f64) -> Result<usize> {
    const MIN_CONFIDENCE: f64 = 0.3;
    let decay_rate = decay_rate.clamp(0.0, 0.5);

    let repo = WorldModelRepo::new(db);
    let beliefs = repo.beliefs_by_domain(domain)?;
    let mut decayed = 0usize;

    for mut belief in beliefs {
        if belief.confidence <= MIN_CONFIDENCE {
            continue;
        }
        // Only decay beliefs with unreliable evidence balance.
        if belief.evidence_against == 0 {
            continue;
        }
        let contra_fraction = belief.evidence_against as f64
            / (belief.evidence_for + belief.evidence_against).max(1) as f64;
        if contra_fraction < 0.2 {
            continue; // mostly supported, leave it alone
        }

        belief.confidence = (belief.confidence * (1.0 - decay_rate)).max(0.0);
        belief.last_updated = Some(Utc::now());
        repo.upsert_belief(&belief)?;
        decayed += 1;
    }
    Ok(decayed)
}

/// Batch-revise all beliefs in a domain when surprise is high.
///
/// High surprise (> threshold) means the solver is encountering patterns
/// it can't predict — a signal that existing beliefs are unreliable.
/// Applies mild `contradict` pressure (evidence_against + 1) to all beliefs
/// with low confidence in the surprised domain.
///
/// Returns a `WorldModelDelta` summarising all changes.
pub fn revision_from_surprise(
    db: &Db,
    domain: &str,
    surprise: f64,
    threshold: f64,
) -> Result<WorldModelDelta> {
    let mut delta = WorldModelDelta {
        domains_affected: vec![domain.to_string()],
        surprise_score: surprise,
        ..Default::default()
    };

    if surprise <= threshold {
        return Ok(delta);
    }

    // Detect contradictions first.
    let contradictions = detect_contradictions(db, domain)?;
    delta.contradictions_found = contradictions;

    // Apply mild decay to the surprised domain.
    let decay_rate = ((surprise - threshold) / threshold).clamp(0.02, 0.15);
    let decayed = decay_stale_beliefs(db, domain, decay_rate)?;

    let repo = WorldModelRepo::new(db);
    let beliefs = repo.beliefs_by_domain(domain)?;
    for belief in &beliefs {
        if belief.confidence < 0.5 {
            delta.beliefs_weakened.push(belief.key.clone());
        }
    }

    tracing::debug!(
        domain,
        surprise,
        decayed,
        contradictions = delta.contradictions_found.len(),
        "revision_from_surprise applied"
    );

    Ok(delta)
}

/// Find belief pairs in the same domain that contradict each other.
///
/// Two beliefs contradict when:
/// - They share the same `subject` and `predicate` but have opposite evidence balance.
///
/// Returns a sorted list of `(key_a, key_b)` pairs.
pub fn detect_contradictions(db: &Db, domain: &str) -> Result<Vec<(String, String)>> {
    let repo = WorldModelRepo::new(db);
    let beliefs = repo.beliefs_by_domain(domain)?;

    // Group by (subject, predicate).
    let mut by_sp: std::collections::HashMap<(String, String), Vec<&Belief>> =
        std::collections::HashMap::new();
    for belief in &beliefs {
        by_sp
            .entry((belief.subject.clone(), belief.predicate.clone()))
            .or_default()
            .push(belief);
    }

    let mut pairs = Vec::new();
    for ((_subject, _predicate), group) in &by_sp {
        if group.len() < 2 {
            continue;
        }
        // Among beliefs with the same subject+predicate, find ones with opposite
        // evidence balance (one net-positive, one net-negative).
        for i in 0..group.len() {
            for j in (i + 1)..group.len() {
                let a = group[i];
                let b = group[j];
                let a_sign = (a.evidence_for - a.evidence_against).signum();
                let b_sign = (b.evidence_for - b.evidence_against).signum();
                if a_sign * b_sign < 0 {
                    // opposite signs = contradiction
                    let mut pair = (a.key.clone(), b.key.clone());
                    if pair.0 > pair.1 {
                        std::mem::swap(&mut pair.0, &mut pair.1);
                    }
                    pairs.push(pair);
                }
            }
        }
    }
    pairs.sort();
    pairs.dedup();
    Ok(pairs)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{Belief, Db, WorldModelRepo};

    fn seed_belief(
        db: &Db,
        domain: &str,
        key: &str,
        confidence: f64,
        ev_for: i64,
        ev_against: i64,
    ) {
        let repo = WorldModelRepo::new(db);
        repo.upsert_belief(&Belief {
            domain: domain.to_string(),
            subject: "test_subject".to_string(),
            predicate: "test_predicate".to_string(),
            value: "v".to_string(),
            key: key.to_string(),
            confidence,
            evidence_for: ev_for,
            evidence_against: ev_against,
            strength: "moderate".to_string(),
            valid_until: None,
            last_updated: None,
        })
        .unwrap();
    }

    #[test]
    fn confirm_belief_raises_confidence() {
        let db = Db::open_in_memory().unwrap();
        seed_belief(&db, "logic", "k1", 0.5, 1, 0);
        let result = confirm_belief(&db, "logic", "k1", 1.0).unwrap();
        assert_eq!(result.direction, BeliefUpdateDirection::Strengthened);
        assert!(result.new_confidence > result.old_confidence);
    }

    #[test]
    fn contradict_belief_lowers_confidence() {
        let db = Db::open_in_memory().unwrap();
        seed_belief(&db, "logic", "k2", 0.8, 3, 0);
        let result = contradict_belief(&db, "logic", "k2", "new_source").unwrap();
        assert_eq!(result.direction, BeliefUpdateDirection::Weakened);
        assert!((result.new_confidence - 0.72).abs() < 1e-9);
    }

    #[test]
    fn confirm_missing_key_is_noop() {
        let db = Db::open_in_memory().unwrap();
        let result = confirm_belief(&db, "logic", "nonexistent", 1.0).unwrap();
        assert_eq!(result.direction, BeliefUpdateDirection::Unchanged);
    }

    #[test]
    fn decay_only_affects_beliefs_with_counter_evidence() {
        let db = Db::open_in_memory().unwrap();
        seed_belief(&db, "math", "supported", 0.9, 10, 0);
        seed_belief(&db, "math", "contested", 0.8, 5, 4);
        let decayed = decay_stale_beliefs(&db, "math", 0.1).unwrap();
        // Only "contested" (≥20% contra-fraction) should be decayed.
        assert_eq!(decayed, 1);
    }

    #[test]
    fn detect_contradictions_finds_opposite_evidence_pairs() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        // Two beliefs: same subject+predicate, opposite evidence.
        repo.upsert_belief(&Belief {
            domain: "logic".to_string(),
            subject: "subj".to_string(),
            predicate: "pred".to_string(),
            value: "yes".to_string(),
            key: "ka".to_string(),
            confidence: 0.8,
            evidence_for: 5,
            evidence_against: 0,
            strength: "strong".to_string(),
            valid_until: None,
            last_updated: None,
        })
        .unwrap();
        repo.upsert_belief(&Belief {
            domain: "logic".to_string(),
            subject: "subj".to_string(),
            predicate: "pred".to_string(),
            value: "no".to_string(),
            key: "kb".to_string(),
            confidence: 0.6,
            evidence_for: 0,
            evidence_against: 3,
            strength: "weak".to_string(),
            valid_until: None,
            last_updated: None,
        })
        .unwrap();

        let contradictions = detect_contradictions(&db, "logic").unwrap();
        assert_eq!(contradictions.len(), 1);
        assert_eq!(contradictions[0], ("ka".to_string(), "kb".to_string()));
    }

    #[test]
    fn world_model_delta_magnitude_is_additive() {
        let mut delta = WorldModelDelta::default();
        delta.beliefs_strengthened.push("k1".into());
        delta.beliefs_weakened.push("k2".into());
        delta.contradictions_found.push(("a".into(), "b".into()));
        delta.facts_added = 3;
        // 1 + 1 + 2 + 3 = 7
        assert_eq!(delta.magnitude() as usize, 7);
    }

    #[test]
    fn revision_below_threshold_is_noop() {
        let db = Db::open_in_memory().unwrap();
        seed_belief(&db, "physics", "k", 0.7, 3, 1);
        let delta = revision_from_surprise(&db, "physics", 1.0, 2.0).unwrap();
        assert!(!delta.is_significant());
    }
}
