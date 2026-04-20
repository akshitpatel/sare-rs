//! World Simulator — CASCADE §1.1
//!
//! Ports the causal-observation and hypothesis-generation subsystem of
//! `python/sare/memory/world_model.py`.
//!
//! Key additions over the original stub:
//! - `observe_solve(db, domain, transform, delta)` — upserts a causal link in SQLite
//! - `observe_rule_promotion(db, rule, domain)` — boosts link confidence
//! - `hypothesis_if_surprised(db, llm, domain, avg_surprise)` — fires an async LLM
//!   hypothesis call when surprise > 2.0, with a 60-second cooldown per Python parity

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WorldState {
    pub domain: String,
    pub entities: Vec<String>,
    pub predicted_effects: Vec<String>,
}

// ── Hypothesis cooldown tracker (singleton per process) ───────────────────────

/// Per-domain timestamp of last LLM hypothesis call.
/// Used to enforce the 60-second cooldown from brain.py / world_model.py.
static HYPOTHESIS_COOLDOWN: std::sync::OnceLock<Arc<Mutex<HashMap<String, Instant>>>> =
    std::sync::OnceLock::new();

fn cooldown_map() -> Arc<Mutex<HashMap<String, Instant>>> {
    HYPOTHESIS_COOLDOWN
        .get_or_init(|| Arc::new(Mutex::new(HashMap::new())))
        .clone()
}

/// Returns `true` if enough time has passed since the last hypothesis for `domain`.
fn cooldown_ok(domain: &str, secs: u64) -> bool {
    let map = cooldown_map();
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    let now = Instant::now();
    if let Some(last) = guard.get(domain) {
        if now.duration_since(*last).as_secs() < secs {
            return false;
        }
    }
    guard.insert(domain.to_string(), now);
    true
}

// ── WorldSimulator ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct WorldSimulator;

impl WorldSimulator {
    /// Symbolic rollout — tokenise expression and infer predicted effects by domain.
    pub fn rollout(&self, domain: &str, expression: &str) -> WorldState {
        let tokens: Vec<String> = expression
            .split(|c: char| !c.is_alphanumeric() && c != '_')
            .filter(|tok| !tok.is_empty())
            .map(ToString::to_string)
            .collect();
        let predicted_effects = match domain {
            "physics" => vec!["causal_rollout".into(), "state_prediction".into()],
            "technology" => vec!["system_interaction".into(), "component_update".into()],
            "chemistry" => vec!["reaction_projection".into()],
            _ => vec!["symbolic_projection".into()],
        };
        WorldState {
            domain: domain.to_string(),
            entities: tokens,
            predicted_effects,
        }
    }

    /// Summary JSON for orchestrator/intelligence payloads.
    pub fn summary(&self, domain: &str, expression: &str) -> serde_json::Value {
        let state = self.rollout(domain, expression);
        json!(state)
    }

    // ── CASCADE §1.1 ──────────────────────────────────────────────────────────

    /// Record that `transform` was used to solve in `domain` and led to an
    /// energy reduction of `delta_energy`.
    ///
    /// Upserts a causal link `(transform → domain_solve)` in the SQLite
    /// `causal_links` table via `WorldModelRepo`.
    ///
    /// Also wires surprise back into belief revision via `revision_from_surprise`.
    pub fn observe_solve(
        &self,
        db: &sare_memory::Db,
        domain: &str,
        transform_used: &str,
        delta_energy: f64,
        surprise: f64,
    ) -> Result<sare_ingest::WorldModelDelta> {
        use sare_ingest::{confirm_belief, revision_from_surprise};
        use sare_memory::{CausalLink, WorldModelRepo};

        let repo = WorldModelRepo::new(db);
        let confidence = if delta_energy > 0.0 { 0.6 } else { 0.3 };
        repo.upsert_causal(&CausalLink {
            domain: domain.to_string(),
            cause: transform_used.to_string(),
            effect: format!("{domain}_solve"),
            mechanism: "symbolic_transform".to_string(),
            confidence,
            evidence_count: 1,
            last_observed: Some(chrono::Utc::now()),
        })?;
        let _ = repo.promote_schema_from_cluster(domain)?;

        // Active World Model: reinforce belief and then run revision based on surprise.
        let _ = confirm_belief(db, domain, transform_used, confidence)?;
        let delta = revision_from_surprise(db, domain, surprise, 2.0)?;
        for (left, right) in &delta.contradictions_found {
            let _ = repo.rewrite_belief_from_contradiction(domain, left, Some(right))?;
        }

        Ok(delta)
    }

    /// Boost the confidence of a causal link when a rule is promoted from
    /// candidate to permanent (i.e. it passed verification).
    ///
    /// Maps to `world_model.py::observe_rule_promotion`.
    pub fn observe_rule_promotion(
        &self,
        db: &sare_memory::Db,
        rule: &str,
        domain: &str,
    ) -> Result<()> {
        use sare_memory::{CausalLink, WorldModelRepo};
        let repo = WorldModelRepo::new(db);
        repo.upsert_causal(&CausalLink {
            domain: domain.to_string(),
            cause: rule.to_string(),
            effect: format!("{domain}_rule"),
            mechanism: "rule_promotion".to_string(),
            confidence: 0.85,
            evidence_count: 1,
            last_observed: Some(chrono::Utc::now()),
        })?;
        let _ = repo.promote_schema_from_cluster(domain)?;
        Ok(())
    }

    pub fn observe_counterexample(
        &self,
        db: &sare_memory::Db,
        domain: &str,
        key: &str,
        counterpart: Option<&str>,
        reason: &str,
    ) -> Result<bool> {
        use sare_ingest::contradict_belief;
        use sare_memory::{LearningRepo, WorldModelRepo};

        let repo = WorldModelRepo::new(db);
        let rewritten = repo.rewrite_belief_from_contradiction(domain, key, counterpart)?;
        let _ = contradict_belief(db, domain, key, reason)?;
        let _ = repo.promote_schema_from_cluster(domain)?;

        LearningRepo::new(db).save_snapshot(
            "world_counterexamples",
            &json!({
                "domain": domain,
                "key": key,
                "counterpart": counterpart,
                "reason": reason,
                "rewritten": rewritten,
            }),
        )?;

        Ok(rewritten)
    }

    /// If the rolling-average surprise for `domain` exceeds 2.0 **and** 60 seconds
    /// have elapsed since the last hypothesis call for that domain, send a
    /// background hypothesis prompt to the LLM oracle.
    ///
    /// The response is stored in the `world_hypotheses` kv_state key via a snapshot.
    /// Maps to `world_model.py::_async_generate_hypothesis`.
    pub fn hypothesis_if_surprised(
        &self,
        db: &sare_memory::Db,
        llm: &crate::llm_bridge::LlmClient,
        domain: &str,
        avg_surprise: f64,
    ) -> Result<bool> {
        const SURPRISE_THRESHOLD: f64 = 2.0;
        const COOLDOWN_SECS: u64 = 60;

        if avg_surprise <= SURPRISE_THRESHOLD || !cooldown_ok(domain, COOLDOWN_SECS) {
            return Ok(false);
        }

        // Fire a background LLM call via the oracle queue (non-blocking).
        let world_repo = sare_memory::WorldModelRepo::new(db);
        let causal_gap = world_repo.causal_gap_report(domain).ok();
        let mirrored_belief_ratio = world_repo.belief_mirroring_score(domain).ok();
        let prompt = format!(
            "High surprise detected in domain '{domain}' (avg={avg_surprise:.2}). \
             Current causal gap is {gap:.2} and mirrored belief ratio is {mirror:.2}. \
             Generate a concise hypothesis explaining unexpected patterns in this \
             domain. Return a single sentence.",
            gap = causal_gap
                .as_ref()
                .map(|report| report.gap_score)
                .unwrap_or(0.0),
            mirror = mirrored_belief_ratio.unwrap_or(0.0),
        );
        llm.enqueue_oracle(prompt.clone())?;

        // Persist the pending hypothesis to the snapshot table immediately.
        use sare_memory::LearningRepo;
        let repo = LearningRepo::new(db);
        repo.save_snapshot(
            "world_hypotheses",
            &json!({
                "domain": domain,
                "avg_surprise": avg_surprise,
                "prompt": prompt,
                "causal_gap": causal_gap,
                "mirrored_belief_ratio": mirrored_belief_ratio,
                "status": "pending",
            }),
        )?;

        tracing::debug!(
            domain,
            avg_surprise,
            "WorldSimulator: surprise > {SURPRISE_THRESHOLD} — hypothesis queued"
        );

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;

    #[test]
    fn rollout_infers_effects_by_domain() {
        let state = WorldSimulator.rollout("physics", "force + motion");
        assert_eq!(state.domain, "physics");
        assert!(state
            .predicted_effects
            .contains(&"causal_rollout".to_string()));
    }

    #[test]
    fn rollout_tokenises_expression() {
        let state = WorldSimulator.rollout("algebra", "x + 0 * y");
        assert!(state.entities.contains(&"x".to_string()));
        assert!(state.entities.contains(&"y".to_string()));
    }

    #[test]
    fn observe_solve_persists_causal_link() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let sim = WorldSimulator;
        sim.observe_solve(&db, "mathematics", "add_zero", 1.5, 0.1)
            .unwrap();
        // If no error was returned, the upsert succeeded.
    }

    #[test]
    fn observe_rule_promotion_persists_link() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let sim = WorldSimulator;
        sim.observe_rule_promotion(&db, "commutativity", "algebra")
            .unwrap();
    }

    #[test]
    fn observe_solve_promotes_schema_clusters_after_repeated_mechanisms() {
        use sare_memory::{Db, WorldModelRepo};
        let db = Db::open_in_memory().unwrap();
        let sim = WorldSimulator;
        sim.observe_solve(&db, "technology", "borrow_check", 1.0, 0.1)
            .unwrap();
        sim.observe_solve(&db, "technology", "ownership_flow", 1.0, 0.1)
            .unwrap();

        let repo = WorldModelRepo::new(&db);
        assert_eq!(repo.schema_count().unwrap(), 1);
    }

    #[test]
    fn observe_counterexample_rewrites_beliefs_and_saves_snapshot() {
        use sare_memory::{Belief, Db, LearningRepo, WorldModelRepo};

        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "light".into(),
            predicate: "state".into(),
            value: "wave".into(),
            key: "light_wave".into(),
            confidence: 0.78,
            evidence_for: 3,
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
            confidence: 0.74,
            evidence_for: 2,
            evidence_against: 0,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();

        let rewritten = WorldSimulator
            .observe_counterexample(
                &db,
                "physics",
                "light_wave",
                Some("light_particle"),
                "counterexample_observed",
            )
            .unwrap();

        assert!(rewritten);
        assert_eq!(repo.schema_count().unwrap(), 1);
        let snapshot = LearningRepo::new(&db)
            .latest_snapshot("world_counterexamples")
            .unwrap()
            .unwrap();
        assert_eq!(snapshot.payload["key"], "light_wave");
        assert_eq!(snapshot.payload["counterpart"], "light_particle");
    }

    #[test]
    fn cooldown_prevents_rapid_rehypothesis() {
        // First call — no cooldown yet.
        assert!(cooldown_ok("test_domain_cooldown", 600));
        // Second call immediately — should be blocked.
        assert!(!cooldown_ok("test_domain_cooldown", 600));
    }

    #[test]
    fn hypothesis_skipped_below_surprise_threshold() {
        use crate::llm_bridge::{LlmClient, LlmConfig};
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let cfg = LlmConfig::lm_studio_local();
        let llm = LlmClient::new(cfg).unwrap();
        let sim = WorldSimulator;
        // avg_surprise = 1.0 < 2.0 → should return Ok(false)
        let queued = sim
            .hypothesis_if_surprised(&db, &llm, "algebra", 1.0)
            .unwrap();
        assert!(!queued);
    }
}
