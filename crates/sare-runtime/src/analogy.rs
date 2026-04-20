//! Analogy Transfer Engine — CASCADE Phase 2 (Cross-Domain Structural Generalisation)
//!
//! Ports `python/sare/causal/analogy_transfer.py` and `python/sare/transfer/engine.py`.
//!
//! ## Core insight
//! A rule that reduces energy in arithmetic (`a + 0 = a`) has a structurally
//! identical counterpart in logic (`p ∧ ⊤ = p`) and algebra (`a + 0 = a`).
//! When SARE learns the arithmetic rule it should **transfer** that rule to other
//! domains without relearning from scratch — just as human mathematicians do.
//!
//! ## Algorithm
//! 1. **Observe** each successful solve: record `(domain, transforms_applied)`.
//! 2. **Classify** each transform into a structural role (`identity`, `annihilation`,
//!    `involution`, …) using a pattern table.
//! 3. **Generate hypotheses**: if domain A has role R but domain B doesn't, propose
//!    a `TransferHypothesis` that B probably has an R-type rule too.
//! 4. **Test & promote**: hypotheses that succeed in ≥50% of test tries become
//!    **verified transfers**; failures are marked rejected + confidence decayed.
//! 5. Persist everything to SQLite via `LearningRepo::save_snapshot("analogy")`.
//!
//! ## Usage in the daemon loop
//! ```no_run
//! # use sare_runtime::{AnalogyEngine};
//! # use sare_memory::Db;
//! # let db = Db::open_in_memory().unwrap();
//! let mut engine = AnalogyEngine::load_or_default(&db).unwrap();
//! engine.observe("algebra", &["add_zero_elim".to_string()], true);
//! engine.maybe_generate_hypotheses();
//! engine.persist(&db).unwrap();
//! ```

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

// ── Structural Role Patterns ───────────────────────────────────────────────────

/// Maps indicator substrings to a structural role name.
static ROLE_INDICATORS: &[(&str, &str)] = &[
    ("identity", "identity"),
    ("zero_elim", "identity"),
    ("one_elim", "identity"),
    ("and_true", "identity"),
    ("or_false", "identity"),
    ("additive_identity", "identity"),
    ("multiplicative_identity", "identity"),
    ("mul_zero", "annihilation"),
    ("and_false", "annihilation"),
    ("or_true", "annihilation"),
    ("intersect_empty", "annihilation"),
    ("annihilat", "annihilation"),
    ("double_neg", "involution"),
    ("double_not", "involution"),
    ("not_not", "involution"),
    ("invol", "involution"),
    ("self_subtraction", "self_inverse"),
    ("x_minus_x", "self_inverse"),
    ("self_cancel", "self_inverse"),
    ("const_fold", "evaluation"),
    ("constant_fold", "evaluation"),
    ("fold", "evaluation"),
    ("distribut", "distribution"),
    ("expand", "distribution"),
    ("commut", "commutativity"),
    ("swap", "commutativity"),
    ("cancel", "cancellation"),
    ("elim", "cancellation"),
    ("factor", "factoring"),
    ("quadratic", "factoring"),
    ("associat", "associativity"),
];

/// Classify a transform name into its structural role. Returns `None` for unknown.
pub fn classify_role(transform_name: &str) -> Option<&'static str> {
    let lower = transform_name.to_lowercase();
    let mut best: Option<(&'static str, usize)> = None;
    for &(indicator, role) in ROLE_INDICATORS {
        if lower.contains(indicator) {
            let score = indicator.len();
            if best.map(|(_, s)| score > s).unwrap_or(true) {
                best = Some((role, score));
            }
        }
    }
    best.map(|(r, _)| r)
}

// ── TransferHypothesis ────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HypothesisStatus {
    Untested,
    Verified,
    Rejected,
}

/// A concrete proposal: apply a structural role from `source_domain` to
/// `target_domain` where the role is currently missing.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransferHypothesis {
    pub source_domain: String,
    pub source_transform: String,
    pub source_role: String,
    pub target_domain: String,
    /// Proposed transform name in the target domain.
    pub proposed_transform: String,
    pub proposed_pattern: String,
    pub confidence: f64,
    pub status: HypothesisStatus,
    /// Solved(true) / failed(false) test outcomes recorded against this hypothesis.
    pub test_results: Vec<bool>,
}

impl TransferHypothesis {
    /// Stable dedup key.
    pub fn key(&self) -> String {
        format!(
            "{}:{}→{}:{}",
            self.source_domain, self.source_transform, self.target_domain, self.proposed_transform
        )
    }

    /// Record a solve outcome; returns true when status changed.
    pub fn record_outcome(&mut self, success: bool) -> bool {
        self.test_results.push(success);
        let total = self.test_results.len();
        if total < 3 {
            return false; // not enough evidence yet
        }
        let successes = self.test_results.iter().filter(|&&s| s).count();
        let rate = successes as f64 / total as f64;
        let prev = self.status.clone();
        if rate >= 0.5 {
            self.status = HypothesisStatus::Verified;
            self.confidence = (self.confidence + 0.2).min(0.95);
        } else if rate < 0.3 {
            self.status = HypothesisStatus::Rejected;
            self.confidence *= 0.3;
        }
        self.status != prev
    }

    pub fn is_pending(&self) -> bool {
        matches!(self.status, HypothesisStatus::Untested)
    }
}

// ── Serialisable snapshot ─────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AnalogyState {
    /// domain → set of transform names seen solving in that domain.
    pub domain_transforms: HashMap<String, HashSet<String>>,
    /// domain → set of structural roles inferred.
    pub domain_roles: HashMap<String, HashSet<String>>,
    /// hypothesis key → hypothesis.
    pub hypotheses: HashMap<String, TransferHypothesis>,
    pub observations: u64,
    pub hypotheses_generated: u64,
    pub hypotheses_verified: u64,
    pub hypotheses_rejected: u64,
}

// ── AnalogyEngine ─────────────────────────────────────────────────────────────

/// Cross-domain structural analogy transfer engine for SARE-HX.
///
/// Call [`observe`] after each solve batch, [`maybe_generate_hypotheses`] every N
/// observations, and [`persist`] at the end of each daemon cycle.
pub struct AnalogyEngine {
    pub state: AnalogyState,
}

impl Default for AnalogyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl AnalogyEngine {
    pub fn new() -> Self {
        Self {
            state: AnalogyState::default(),
        }
    }

    pub fn from_state(state: AnalogyState) -> Self {
        Self { state }
    }

    // ── Observe ───────────────────────────────────────────────────────────────

    /// Record one successful solve: `transforms` is the list of transforms applied.
    ///
    /// Only records when `solved == true`; no-ops otherwise.
    pub fn observe(&mut self, domain: &str, transforms: &[String], solved: bool) {
        if !solved || transforms.is_empty() {
            return;
        }
        self.state.observations += 1;

        // Classify roles first (no &mut borrow on self.state yet).
        let new_roles: Vec<&'static str> =
            transforms.iter().filter_map(|t| classify_role(t)).collect();

        // Insert transforms.
        let dt = self
            .state
            .domain_transforms
            .entry(domain.to_string())
            .or_default();
        for t in transforms {
            dt.insert(t.clone());
        }

        // Insert roles separately — avoids simultaneous &mut borrows.
        if !new_roles.is_empty() {
            let dr = self
                .state
                .domain_roles
                .entry(domain.to_string())
                .or_default();
            for role in new_roles {
                dr.insert(role.to_string());
            }
        }

        // Auto-generate hypotheses every 50 observations.
        if self.state.observations % 50 == 0 {
            self.generate_hypotheses();
        }
    }

    // ── Generate hypotheses ───────────────────────────────────────────────────

    /// Scan all (domain, role) pairs and propose hypotheses for missing roles in
    /// other known domains. Returns newly created hypotheses.
    pub fn generate_hypotheses(&mut self) -> Vec<String> {
        // Snapshot both maps upfront — no `self` reference allowed inside any closure.
        let domain_roles: Vec<(String, Vec<String>)> = self
            .state
            .domain_roles
            .iter()
            .map(|(d, rs)| (d.clone(), rs.iter().cloned().collect()))
            .collect();

        let domain_transforms_snap: HashMap<String, HashSet<String>> =
            self.state.domain_transforms.clone();

        let all_domains: Vec<String> = self.state.domain_transforms.keys().cloned().collect();

        // Build (source_domain, role, exemplar_transform) triples.
        let mut role_exemplars: Vec<(String, String, String)> = Vec::new();
        for (domain, roles) in &domain_roles {
            let dt = domain_transforms_snap
                .get(domain.as_str())
                .cloned()
                .unwrap_or_default();
            for role in roles {
                if let Some(t) = dt.iter().find(|t| {
                    classify_role(t)
                        .map(|r| r == role.as_str())
                        .unwrap_or(false)
                }) {
                    role_exemplars.push((domain.clone(), role.clone(), t.clone()));
                }
            }
        }

        // Snapshot domain_roles for dedup lookup — same data, avoids re-borrowing self.
        let domain_roles_map: HashMap<String, Vec<String>> = domain_roles.into_iter().collect();

        let mut new_keys = Vec::new();

        for (source_domain, role, source_transform) in role_exemplars {
            for target_domain in &all_domains {
                if *target_domain == source_domain {
                    continue;
                }
                // Skip if target already has this role.
                let target_has_role = domain_roles_map
                    .get(target_domain.as_str())
                    .map(|rs| rs.iter().any(|r| r == &role))
                    .unwrap_or(false);
                if target_has_role {
                    continue;
                }
                let proposed_transform = format!("{target_domain}_{role}");
                let proposed_pattern = format!(
                    "{role} rule in {target_domain} \
                     (analogous to {source_transform} in {source_domain})"
                );
                let hyp = TransferHypothesis {
                    source_domain: source_domain.clone(),
                    source_transform: source_transform.clone(),
                    source_role: role.clone(),
                    target_domain: target_domain.clone(),
                    proposed_transform,
                    proposed_pattern,
                    confidence: 0.45,
                    status: HypothesisStatus::Untested,
                    test_results: Vec::new(),
                };
                let key = hyp.key();
                if !self.state.hypotheses.contains_key(&key) {
                    self.state.hypotheses.insert(key.clone(), hyp);
                    self.state.hypotheses_generated += 1;
                    new_keys.push(key);
                }
            }
        }
        new_keys
    }

    /// Alias for generate_hypotheses — called conditionally every 50 observations.
    pub fn maybe_generate_hypotheses(&mut self) {
        if self.state.observations % 50 == 0 && self.state.observations > 0 {
            self.generate_hypotheses();
        }
    }

    // ── Test & promote ────────────────────────────────────────────────────────

    /// Record results for a hypothesis by key. Updates status + confidence.
    ///
    /// Returns `Some(true)` if newly verified, `Some(false)` if newly rejected.
    pub fn record_hypothesis_outcome(&mut self, key: &str, success: bool) -> Option<bool> {
        let hyp = self.state.hypotheses.get_mut(key)?;
        let changed = hyp.record_outcome(success);
        if !changed {
            return None;
        }
        match hyp.status {
            HypothesisStatus::Verified => {
                self.state.hypotheses_verified += 1;
                Some(true)
            }
            HypothesisStatus::Rejected => {
                self.state.hypotheses_rejected += 1;
                Some(false)
            }
            _ => None,
        }
    }

    // ── Query ─────────────────────────────────────────────────────────────────

    /// Return pending hypotheses targeting `domain`, sorted by confidence.
    pub fn suggestions_for_domain(&self, domain: &str) -> Vec<&TransferHypothesis> {
        let mut hyps: Vec<&TransferHypothesis> = self
            .state
            .hypotheses
            .values()
            .filter(|h| h.target_domain == domain && h.is_pending())
            .collect();
        hyps.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hyps
    }

    /// Return verified hypotheses.
    pub fn verified_transfers(&self) -> Vec<&TransferHypothesis> {
        self.state
            .hypotheses
            .values()
            .filter(|h| h.status == HypothesisStatus::Verified)
            .collect()
    }

    /// Summary JSON suitable for API responses.
    pub fn summary_json(&self) -> serde_json::Value {
        let total = self.state.hypotheses.len();
        let verified = self.state.hypotheses_verified;
        let rejected = self.state.hypotheses_rejected;
        let untested = total.saturating_sub(verified as usize + rejected as usize);
        serde_json::json!({
            "observations": self.state.observations,
            "domains_tracked": self.state.domain_transforms.len(),
            "hypotheses": {
                "total": total,
                "verified": verified,
                "untested": untested,
                "rejected": rejected,
            },
            "roles_per_domain": self.state.domain_roles.iter().map(|(d, rs)| {
                (d.clone(), rs.len())
            }).collect::<HashMap<_, _>>(),
        })
    }

    // ── Persistence ───────────────────────────────────────────────────────────

    pub fn persist(&self, db: &sare_memory::Db) -> Result<()> {
        let repo = sare_memory::LearningRepo::new(db);
        let json = serde_json::to_value(&self.state)?;
        repo.save_snapshot("analogy", &json)?;
        Ok(())
    }

    pub fn load(db: &sare_memory::Db) -> Result<Option<Self>> {
        let repo = sare_memory::LearningRepo::new(db);
        if let Some(snap) = repo.latest_snapshot("analogy")? {
            let state: AnalogyState = serde_json::from_value(snap.payload)?;
            Ok(Some(Self::from_state(state)))
        } else {
            Ok(None)
        }
    }

    pub fn load_or_default(db: &sare_memory::Db) -> Result<Self> {
        Ok(Self::load(db)?.unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classify_role_identifies_identity_transforms() {
        assert_eq!(classify_role("add_zero_elim"), Some("identity"));
        assert_eq!(classify_role("and_true_collapse"), Some("identity"));
        assert_eq!(
            classify_role("multiplicative_identity_fold"),
            Some("identity")
        );
    }

    #[test]
    fn classify_role_identifies_annihilation() {
        assert_eq!(classify_role("mul_zero_collapse"), Some("annihilation"));
        assert_eq!(
            classify_role("and_false_shortcircuit"),
            Some("annihilation")
        );
    }

    #[test]
    fn classify_role_identifies_involution() {
        assert_eq!(classify_role("double_negation_elim"), Some("involution"));
        assert_eq!(classify_role("not_not_reduce"), Some("involution"));
    }

    #[test]
    fn classify_role_returns_none_for_unknown() {
        assert_eq!(classify_role("totally_custom_transform"), None);
    }

    #[test]
    fn observe_records_domain_transforms_and_roles() {
        let mut eng = AnalogyEngine::new();
        eng.observe(
            "algebra",
            &["add_zero_elim".to_string(), "mul_zero_collapse".to_string()],
            true,
        );
        assert!(eng.state.domain_transforms["algebra"].contains("add_zero_elim"));
        assert!(eng.state.domain_roles["algebra"].contains("identity"));
        assert!(eng.state.domain_roles["algebra"].contains("annihilation"));
        assert_eq!(eng.state.observations, 1);
    }

    #[test]
    fn observe_ignores_failed_solves() {
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], false);
        assert_eq!(eng.state.observations, 0);
        assert!(eng.state.domain_transforms.is_empty());
    }

    #[test]
    fn generate_hypotheses_creates_cross_domain_proposals() {
        let mut eng = AnalogyEngine::new();
        // algebra has identity role
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        // logic is observed but identity role not yet seen there
        eng.observe("logic", &["de_morgan_and".to_string()], true);
        let new_keys = eng.generate_hypotheses();
        // Should propose identity for logic (since it's missing in logic)
        assert!(
            new_keys
                .iter()
                .any(|k| k.contains("identity") && k.contains("logic")),
            "expected an identity→logic hypothesis; got: {new_keys:?}"
        );
    }

    #[test]
    fn suggestions_for_domain_returns_pending_only() {
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.observe("logic", &["de_morgan_and".to_string()], true);
        eng.generate_hypotheses();
        let suggestions = eng.suggestions_for_domain("logic");
        assert!(suggestions.iter().all(|h| h.is_pending()));
    }

    #[test]
    fn record_hypothesis_outcome_verifies_after_majority_success() {
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.observe("logic", &["de_morgan_and".to_string()], true);
        let new_keys = eng.generate_hypotheses();
        assert!(
            !new_keys.is_empty(),
            "must generate at least one hypothesis"
        );
        let key = new_keys[0].clone();
        // Three successful outcomes → should verify
        eng.record_hypothesis_outcome(&key, true);
        eng.record_hypothesis_outcome(&key, true);
        let result = eng.record_hypothesis_outcome(&key, true);
        assert_eq!(
            result,
            Some(true),
            "three successes should verify the hypothesis"
        );
        assert_eq!(eng.state.hypotheses_verified, 1);
    }

    #[test]
    fn record_hypothesis_outcome_rejects_on_low_success_rate() {
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.observe("logic", &["de_morgan_and".to_string()], true);
        let new_keys = eng.generate_hypotheses();
        let key = new_keys[0].clone();
        // Rejection triggers when total >= 3 and rate < 0.3.
        // 3 failures → rate = 0% < 30% → should reject on the 3rd call.
        eng.record_hypothesis_outcome(&key, false);
        eng.record_hypothesis_outcome(&key, false);
        let result = eng.record_hypothesis_outcome(&key, false);
        assert_eq!(
            result,
            Some(false),
            "three failures should reject the hypothesis"
        );
        assert_eq!(eng.state.hypotheses_rejected, 1);
    }

    #[test]
    fn persist_and_load_roundtrip() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.generate_hypotheses();
        eng.persist(&db).unwrap();
        let loaded = AnalogyEngine::load(&db).unwrap().unwrap();
        assert_eq!(loaded.state.observations, 1);
        assert!(loaded.state.domain_transforms["algebra"].contains("add_zero_elim"));
    }
}
