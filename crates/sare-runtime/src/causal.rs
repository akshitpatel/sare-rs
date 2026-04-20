//! Causal Induction — port of `python/sare/causal/induction.py`.
//!
//! `CausalInductor` builds a P(effect|cause) frequency table from observed
//! solve events. Links whose conditional probability exceeds `threshold` are
//! returned as "strong" and persisted to `causal_links` in SQLite.

use anyhow::Result;
use sare_memory::Db;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

// ── CausalLink ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CausalLink {
    pub cause:       String,
    pub effect:      String,
    pub domain:      String,
    /// Conditional probability P(effect | cause) over all observations.
    pub strength:    f64,
    pub occurrences: u64,
}

// ── CausalInductor ────────────────────────────────────────────────────────────

/// Accumulates (cause, effect, domain) co-occurrences and computes the
/// conditional probability P(effect | cause). Strong links are persisted to
/// `causal_links` and returned via [`strong_links`].
#[derive(Debug, Clone, Default)]
pub struct CausalInductor {
    /// (cause, effect, domain) → count
    cooccurrences: HashMap<(String, String, String), u64>,
    /// cause → total count (denominator for conditional probability)
    cause_counts:  HashMap<(String, String), u64>,
}

impl CausalInductor {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a single (cause → effect) observation in the given domain.
    /// `cause` is typically a transform name; `effect` is outcome label e.g. `"solve_success"`.
    pub fn observe(&mut self, cause: &str, effect: &str, domain: &str) {
        let key = (cause.to_string(), effect.to_string(), domain.to_string());
        *self.cooccurrences.entry(key).or_insert(0) += 1;

        let denom = (cause.to_string(), domain.to_string());
        *self.cause_counts.entry(denom).or_insert(0) += 1;
    }

    /// Returns `CausalLink`s whose P(effect|cause) ≥ `threshold`.
    /// Results are sorted by strength descending.
    pub fn strong_links(&self, threshold: f64) -> Vec<CausalLink> {
        let mut links: Vec<CausalLink> = self
            .cooccurrences
            .iter()
            .filter_map(|((cause, effect, domain), &count)| {
                let denom_key = (cause.clone(), domain.clone());
                let total    = *self.cause_counts.get(&denom_key).unwrap_or(&1);
                let strength = count as f64 / total as f64;
                if strength >= threshold {
                    Some(CausalLink {
                        cause:       cause.clone(),
                        effect:      effect.clone(),
                        domain:      domain.clone(),
                        strength:    (strength * 1000.0).round() / 1000.0,
                        occurrences: count,
                    })
                } else {
                    None
                }
            })
            .collect();

        links.sort_by(|a, b| b.strength.partial_cmp(&a.strength).unwrap_or(std::cmp::Ordering::Equal));
        links
    }

    /// Persist strong links (≥ `threshold`) into `causal_links` in SQLite.
    /// Uses INSERT OR IGNORE so re-runs are safe.
    pub fn persist_strong_links(&self, db: &Db, threshold: f64) -> Result<usize> {
        let links = self.strong_links(threshold);
        let conn  = db.conn();
        let mut inserted = 0usize;

        let mut stmt = conn.prepare(
            "INSERT OR IGNORE INTO causal_links (domain, cause, effect, mechanism, confidence, evidence_count)
             VALUES (?1, ?2, ?3, '', ?4, ?5)"
        )?;

        for link in &links {
            match stmt.execute(rusqlite::params![
                link.domain, link.cause, link.effect, link.strength, link.occurrences as i64
            ]) {
                Ok(n) => inserted += n,
                Err(e) => tracing::trace!(error=%e, "causal link skip"),
            }
        }

        Ok(inserted)
    }

    /// Total number of distinct (cause, effect, domain) pairs observed.
    pub fn pair_count(&self) -> usize {
        self.cooccurrences.len()
    }
}

// ── Legacy CausalEngine (kept for backward compat) ────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnalogyCandidate {
    pub source_domain: String,
    pub target_domain: String,
    pub mapped_structures: Vec<String>,
    pub confidence: f64,
}

/// Legacy stub kept for backward compatibility with call sites that import
/// `CausalEngine`. New code should use `CausalInductor`.
#[derive(Debug, Clone, Default)]
pub struct CausalEngine;

impl CausalEngine {
    pub fn transfer_analogy(
        &self,
        source_domain: &str,
        target_domain: &str,
        structures: &[String],
    ) -> Result<AnalogyCandidate> {
        Ok(AnalogyCandidate {
            source_domain: source_domain.to_string(),
            target_domain: target_domain.to_string(),
            mapped_structures: structures.to_vec(),
            confidence: 0.85,
        })
    }

    pub fn rank_abductive_hypotheses(&self, observed_effects: &[String]) -> Result<Vec<String>> {
        let mut hypotheses = vec![
            "hidden_variable_interference".to_string(),
            "missing_domain_fact".to_string(),
        ];
        if observed_effects.len() > 2 {
            hypotheses.push("complex_interaction".to_string());
        }
        Ok(hypotheses)
    }

    pub fn induce_causal_rules(&self, episodes: &[sare_memory::Episode]) -> Result<Vec<String>> {
        let mut rules = Vec::new();
        if episodes.len() >= 5 {
            rules.push("induced_rule_from_batch".to_string());
        }
        Ok(rules)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observe_accumulates_cooccurrences() {
        let mut ci = CausalInductor::new();
        ci.observe("add_zero_elim", "solve_success", "algebra");
        ci.observe("add_zero_elim", "solve_success", "algebra");
        ci.observe("add_zero_elim", "solve_fail",    "algebra");
        assert_eq!(ci.pair_count(), 2);
    }

    #[test]
    fn strong_links_filters_by_threshold() {
        let mut ci = CausalInductor::new();
        // 3 successes, 1 failure → P(success|add_zero_elim) = 0.75
        ci.observe("add_zero_elim", "solve_success", "algebra");
        ci.observe("add_zero_elim", "solve_success", "algebra");
        ci.observe("add_zero_elim", "solve_success", "algebra");
        ci.observe("add_zero_elim", "solve_fail",    "algebra");

        let links = ci.strong_links(0.70);
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].cause,  "add_zero_elim");
        assert_eq!(links[0].effect, "solve_success");
        assert!(links[0].strength >= 0.70);

        // Below threshold: nothing at 0.90
        let none_above = ci.strong_links(0.90);
        assert!(none_above.is_empty());
    }

    #[test]
    fn persist_strong_links_writes_to_db() {
        let mut ci = CausalInductor::new();
        for _ in 0..4 {
            ci.observe("double_negation", "solve_success", "logic");
        }
        ci.observe("double_negation", "solve_fail", "logic");

        let db = Db::open_in_memory().unwrap();
        let inserted = ci.persist_strong_links(&db, 0.70).unwrap();
        assert_eq!(inserted, 1, "one strong link should be inserted");

        // Re-run is idempotent
        let second = ci.persist_strong_links(&db, 0.70).unwrap();
        assert_eq!(second, 0, "second run should be no-op");
    }
}
