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
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use crate::embeddings::EmbeddingsIndex;
use crate::generalization::{
    AbstractionKind, AbstractionRecord, TransferDistance, TransferOpportunity,
};
use crate::latent_memory::LatentMemory;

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

    pub fn project_from_abstraction(
        &self,
        abstraction: &AbstractionRecord,
        embeddings: &EmbeddingsIndex,
        latent_memory: &LatentMemory,
    ) -> Vec<TransferOpportunity> {
        let Some(role) = abstraction_role(abstraction) else {
            return Vec::new();
        };
        let query = abstraction_projection_query(abstraction, &role);
        let semantic_hits = embeddings.query_cross_representation(&query, &abstraction.domain, 12);
        let latent_hits = latent_memory.query(&abstraction.domain, &query, 12);
        let mut candidate_domains: HashSet<String> = self
            .state
            .domain_transforms
            .keys()
            .cloned()
            .filter(|domain| domain != &abstraction.domain)
            .collect();
        for hit in &semantic_hits {
            if hit.domain != abstraction.domain {
                candidate_domains.insert(hit.domain.clone());
            }
        }
        for proto in &latent_hits {
            if proto.domain != abstraction.domain {
                candidate_domains.insert(proto.domain.clone());
            }
        }

        let mut opportunities = Vec::new();
        for target_domain in candidate_domains {
            let distance = transfer_distance(&abstraction.domain, &target_domain);
            let structural =
                structural_projection_score(self, &abstraction.domain, &target_domain, &role);
            let embedding = semantic_hits
                .iter()
                .filter(|hit| hit.domain == target_domain)
                .map(|hit| (hit.score * 0.6) + (hit.transfer_value.min(1.0) * 0.4))
                .fold(0.0, f64::max)
                .min(1.0);
            let latent = latent_hits
                .iter()
                .filter(|proto| proto.domain == target_domain)
                .map(|proto| proto.transfer_value.min(1.0))
                .fold(0.0, f64::max);
            let distance_bonus = match distance {
                TransferDistance::Near => 0.10,
                TransferDistance::Mid => 0.07,
                TransferDistance::Far => 0.04,
            };
            let target_representation = best_target_representation(
                abstraction,
                &target_domain,
                &semantic_hits,
                &latent_hits,
            );
            let grounded_bonus = if abstraction.representation_family != "symbolic"
                || target_representation != "symbolic"
            {
                0.10
            } else {
                0.0
            };
            let confidence = ((structural * 0.35)
                + (embedding * 0.25)
                + (latent * 0.20)
                + distance_bonus
                + grounded_bonus)
                .min(1.0);
            if confidence < 0.24 {
                continue;
            }

            let generated_from = generated_from_label(structural, embedding, latent);
            let opportunity_id = format!(
                "transfer_opportunity::{}::{}::{:?}",
                abstraction.id, target_domain, distance
            )
            .replace("TransferDistance::", "")
            .to_ascii_lowercase();
            opportunities.push(TransferOpportunity {
                id: opportunity_id,
                abstraction_id: abstraction.id.clone(),
                source_domain: abstraction.domain.clone(),
                target_domain: target_domain.clone(),
                target_representation_family: target_representation,
                mapping: serde_json::json!({
                    "source_role": role,
                    "structural_score": structural,
                    "embedding_score": embedding,
                    "latent_score": latent,
                    "source_representation_family": abstraction.representation_family,
                }),
                expected_invariants: abstraction.invariants.clone(),
                distance,
                confidence,
                status: "pending".into(),
                generated_from,
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: None,
            });
        }

        opportunities.sort_by(|a, b| {
            b.confidence
                .partial_cmp(&a.confidence)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.target_domain.cmp(&b.target_domain))
        });
        opportunities.truncate(6);
        opportunities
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

fn abstraction_role(abstraction: &AbstractionRecord) -> Option<String> {
    abstraction
        .structural_role
        .clone()
        .or_else(|| {
            abstraction
                .payload
                .get("transform_id")
                .and_then(serde_json::Value::as_str)
                .and_then(classify_role)
                .map(str::to_string)
        })
        .or_else(|| {
            abstraction
                .payload
                .get("predicate")
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            abstraction
                .payload
                .get("answer")
                .and_then(|value| value.get("kind"))
                .and_then(serde_json::Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            Some(
                match abstraction.kind {
                    AbstractionKind::RewriteRule => "rewrite_rule",
                    AbstractionKind::ProcedureSchema => "procedure",
                    AbstractionKind::CausalSchema => "causal",
                    AbstractionKind::RelationFrame => "relation",
                    AbstractionKind::ConceptSchema => "concept",
                }
                .to_string(),
            )
        })
}

fn abstraction_projection_query(abstraction: &AbstractionRecord, role: &str) -> String {
    let mut parts = vec![
        abstraction.domain.clone(),
        abstraction.description.clone(),
        role.to_string(),
        format!("{:?}", abstraction.kind).to_ascii_lowercase(),
    ];
    if let Some(answer_kind) = abstraction
        .payload
        .get("answer")
        .and_then(|value| value.get("kind"))
        .and_then(serde_json::Value::as_str)
    {
        parts.push(answer_kind.to_string());
    }
    if let Some(predicate) = abstraction
        .payload
        .get("predicate")
        .and_then(serde_json::Value::as_str)
    {
        parts.push(predicate.to_string());
    }
    if let Some(terms) = abstraction
        .payload
        .get("answer")
        .and_then(|value| value.get("evidence_terms"))
        .and_then(serde_json::Value::as_array)
    {
        for term in terms.iter().take(4).filter_map(serde_json::Value::as_str) {
            parts.push(term.to_string());
        }
    }
    let canonical = abstraction
        .canonical_form
        .chars()
        .take(180)
        .collect::<String>();
    if !canonical.is_empty() {
        parts.push(canonical);
    }
    parts.join(" ")
}

fn structural_projection_score(
    engine: &AnalogyEngine,
    source_domain: &str,
    target_domain: &str,
    role: &str,
) -> f64 {
    let hypothesis_score = engine
        .state
        .hypotheses
        .values()
        .filter(|hyp| {
            hyp.source_domain == source_domain
                && hyp.target_domain == target_domain
                && hyp.source_role == role
        })
        .map(|hyp| hyp.confidence)
        .fold(0.0, f64::max);
    if hypothesis_score > 0.0 {
        return hypothesis_score.min(1.0);
    }
    let target_has_role = engine
        .state
        .domain_roles
        .get(target_domain)
        .map(|roles| roles.contains(role))
        .unwrap_or(false);
    if target_has_role {
        0.15
    } else {
        0.55
    }
}

fn best_target_representation(
    abstraction: &AbstractionRecord,
    target_domain: &str,
    semantic_hits: &[crate::embeddings::SemanticMatch],
    latent_hits: &[crate::latent_memory::LatentPrototype],
) -> String {
    semantic_hits
        .iter()
        .filter(|hit| hit.domain == target_domain)
        .max_by(|a, b| {
            a.score
                .partial_cmp(&b.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .map(|hit| hit.representation_family.clone())
        .or_else(|| {
            latent_hits
                .iter()
                .filter(|proto| proto.domain == target_domain)
                .max_by(|a, b| {
                    a.transfer_value
                        .partial_cmp(&b.transfer_value)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .map(|proto| proto.representation_family.clone())
        })
        .unwrap_or_else(|| {
            if transfer_distance(&abstraction.domain, target_domain) == TransferDistance::Near {
                abstraction.representation_family.clone()
            } else if domain_family(target_domain) == "symbolic" {
                "symbolic".into()
            } else {
                "grounded".into()
            }
        })
}

fn generated_from_label(structural: f64, embedding: f64, latent: f64) -> String {
    let contributors =
        usize::from(structural > 0.0) + usize::from(embedding > 0.0) + usize::from(latent > 0.0);
    match contributors {
        0 | 1 => {
            if structural > 0.0 {
                "analogy".into()
            } else if embedding > 0.0 {
                "semantic_family".into()
            } else {
                "latent_memory".into()
            }
        }
        _ => "mixed".into(),
    }
}

fn transfer_distance(source_domain: &str, target_domain: &str) -> TransferDistance {
    if domain_family(source_domain) == domain_family(target_domain) {
        TransferDistance::Near
    } else if matches!(
        (domain_family(source_domain), domain_family(target_domain)),
        ("scientific", "grounded")
            | ("grounded", "scientific")
            | ("technical", "grounded")
            | ("grounded", "technical")
            | ("scientific", "technical")
            | ("technical", "scientific")
    ) {
        TransferDistance::Mid
    } else {
        TransferDistance::Far
    }
}

fn domain_family(domain: &str) -> &'static str {
    match domain {
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory" => {
            "symbolic"
        }
        "physics" | "chemistry" | "biology" => "scientific",
        "code" | "technology" => "technical",
        "knowledge" | "encyclopedia" | "word_problems" => "grounded",
        _ => "general",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{
        AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionStatus, ArtifactRecord,
        Db, LearningRepo,
    };
    use serde_json::json;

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
        let db = Db::open_in_memory().unwrap();
        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.generate_hypotheses();
        eng.persist(&db).unwrap();
        let loaded = AnalogyEngine::load(&db).unwrap().unwrap();
        assert_eq!(loaded.state.observations, 1);
        assert!(loaded.state.domain_transforms["algebra"].contains("add_zero_elim"));
    }

    #[test]
    fn project_from_abstraction_emits_transfer_opportunity() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::technology::pipeline".into(),
                domain: "technology".into(),
                source_kind: "book".into(),
                source_locator: "memory".into(),
                title: "Throughput pipeline".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 2,
                heldout_target_wins: 1,
                heldout_target_tests: 2,
                free_solve_gain: 0.4,
                payload: json!({
                    "expression": "A request pipeline trades latency for throughput when batching is enabled"
                }),
            })
            .unwrap();

        let mut eng = AnalogyEngine::new();
        eng.observe("algebra", &["add_zero_elim".to_string()], true);
        eng.observe("technology", &["queue_backpressure".to_string()], true);
        eng.generate_hypotheses();

        let mut embeddings = EmbeddingsIndex::load(&db).unwrap();
        let _ = embeddings.rebuild_from_memory(&db, 128).unwrap();
        let latent = LatentMemory::rebuild_from_memory(&db, 128).unwrap();
        let abstraction = AbstractionRecord {
            id: "abstraction::algebra::identity".into(),
            kind: AbstractionKind::RewriteRule,
            status: AbstractionStatus::EvalVerified,
            origin: AbstractionOrigin::RuleInduction,
            canonical_form: "x + 0 => x".into(),
            description: "additive identity".into(),
            domain: "algebra".into(),
            source_domains: vec!["algebra".into()],
            representation_family: "symbolic".into(),
            structural_role: Some("identity".into()),
            prerequisites: vec![],
            invariants: vec!["value_preserved".into()],
            support_count: 3,
            eval_pass_rate: 1.0,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.8,
            novelty: 0.5,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: None,
            last_transfer_at: None,
            last_used_at: None,
            payload: json!({"transform_id": "add_zero_elim"}),
        };

        let projected = eng.project_from_abstraction(&abstraction, &embeddings, &latent);
        assert!(
            projected.iter().any(|op| op.target_domain == "technology"),
            "expected technology transfer opportunity, got {projected:#?}"
        );
        assert!(projected.iter().all(|op| op.confidence > 0.0));
    }

    #[test]
    fn grounded_abstraction_without_explicit_structural_role_still_projects() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&ArtifactRecord {
                artifact_key: "artifact::technology::cache".into(),
                domain: "technology".into(),
                source_kind: "book".into(),
                source_locator: "memory".into(),
                title: "Cache warmup".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 2,
                heldout_target_wins: 1,
                heldout_target_tests: 2,
                free_solve_gain: 0.4,
                payload: json!({
                    "expression": "A cache warms slowly after deploy and misses stay high until hot keys are reloaded"
                }),
            })
            .unwrap();

        let eng = AnalogyEngine::new();
        let mut embeddings = EmbeddingsIndex::load(&db).unwrap();
        let _ = embeddings.rebuild_from_memory(&db, 128).unwrap();
        let latent = LatentMemory::rebuild_from_memory(&db, 128).unwrap();
        let abstraction = AbstractionRecord {
            id: "abstraction::chemistry::causal".into(),
            kind: AbstractionKind::CausalSchema,
            status: AbstractionStatus::EvalVerified,
            origin: AbstractionOrigin::GroundedSolver,
            canonical_form: "causal::pressure change leads to concentration change".into(),
            description: "verified grounded causal schema".into(),
            domain: "chemistry".into(),
            source_domains: vec!["chemistry".into()],
            representation_family: "causal".into(),
            structural_role: None,
            prerequisites: vec![],
            invariants: vec!["cause_effect".into()],
            support_count: 3,
            eval_pass_rate: 0.85,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.8,
            novelty: 0.5,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: None,
            last_transfer_at: None,
            last_used_at: None,
            payload: json!({
                "answer": {
                    "verified": true,
                    "kind": "causal",
                    "evidence_terms": ["pressure", "change", "effect"]
                }
            }),
        };

        let projected = eng.project_from_abstraction(&abstraction, &embeddings, &latent);
        assert!(
            !projected.is_empty(),
            "expected projected opportunities for grounded abstraction without explicit role"
        );
        assert!(projected.iter().any(|op| op.target_domain == "technology"));
    }
}
