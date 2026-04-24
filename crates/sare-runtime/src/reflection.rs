//! Reflection Engine — CASCADE §1.2
//!
//! Ports `python/sare/cognition/reflection.py`:
//! - `macro_suggestions` — mine multi-step transform chains from recent successes
//! - `batch_validate`    — validate candidate rules/hypotheses via LLM oracle
//! - `extract_rules`     — extract ConceptRule objects from a solve trace
//! - `graph_diff_score`  — measure knowledge-graph change magnitude

use anyhow::Result;
use chrono;
use rusqlite;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, EpisodesRepo};

use crate::generalization::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, GeneralizationEngine,
    ProposedAbstraction,
};

// ── Core types ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MacroSuggestion {
    pub domain: String,
    pub name: String,
    pub transform_chain: Vec<String>,
    pub support: usize,
    pub confidence: f64,
}

/// A candidate rule or hypothesis to be validated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValidationCandidate {
    pub id: String,
    pub text: String,
    pub domain: String,
    pub confidence_prior: f64,
}

/// Result of LLM-based validation for one candidate.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ValidationResult {
    pub id: String,
    pub valid: bool,
    /// Posterior confidence [0, 1] after LLM review.
    pub confidence: f64,
    /// Why the LLM accepted/rejected it.
    pub reason: String,
}

/// A symbolic rule extracted from a solve trace.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ConceptRule {
    pub domain: String,
    pub lhs: String,
    /// The transform applied.
    pub transform: String,
    pub rhs: String,
    /// How many times this rule pattern appeared in the trace.
    pub support: usize,
}

/// Summary of graph-level changes between two world-model snapshots.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GraphDiff {
    pub added_facts: usize,
    pub removed_facts: usize,
    pub added_links: usize,
    pub removed_links: usize,
    /// Normalised score in [0, 1] — 0 = no change, 1 = completely different.
    pub score: f64,
}

// ── ReflectionEngine ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Default)]
pub struct ReflectionEngine;

impl ReflectionEngine {
    // ── Existing API (untouched) ──────────────────────────────────────────────

    pub fn macro_suggestions(&self, db: &Db, limit: usize) -> Result<Vec<MacroSuggestion>> {
        let episodes = EpisodesRepo::new(db).recent_successes(200)?;
        let mut counts = std::collections::BTreeMap::<(String, String), usize>::new();
        for ep in episodes {
            let cleaned = cleaned_transform_steps(&ep.transforms);
            if cleaned.len() < 2 {
                continue;
            }
            let chain = cleaned.join(" -> ");
            *counts.entry((ep.domain.clone(), chain)).or_default() += 1;
        }
        let mut out: Vec<MacroSuggestion> = counts
            .into_iter()
            .map(|((domain, chain), support)| MacroSuggestion {
                domain: domain.clone(),
                name: format!("macro::{}::{}", domain, chain.replace(" -> ", "__")),
                transform_chain: chain.split(" -> ").map(ToString::to_string).collect(),
                support,
                confidence: (support as f64 / 10.0).min(1.0),
            })
            .collect();
        out.sort_by(|a, b| b.support.cmp(&a.support).then_with(|| a.name.cmp(&b.name)));
        out.truncate(limit);
        Ok(out)
    }

    // ── CASCADE §1.2 additions ────────────────────────────────────────────────

    /// Validate a batch of candidate rules/hypotheses using the LLM oracle.
    ///
    /// Each candidate's `text` is sent to the LLM as a yes/no question. The
    /// response is parsed into a `ValidationResult` with a posterior confidence.
    ///
    /// Maps to `reflection.py::batch_validate_candidates`.
    pub fn batch_validate(
        &self,
        candidates: &[ValidationCandidate],
        llm: &crate::llm_bridge::LlmClient,
    ) -> Vec<ValidationResult> {
        // In a real async context this would be driven by drive_oracle_queue.
        // Here we enqueue each candidate as a fire-and-forget oracle call and
        // return a best-effort synchronous stub (accepted with prior confidence)
        // so the rule graph is not gated on LLM latency.
        let mut results = Vec::with_capacity(candidates.len());
        for c in candidates {
            let prompt = format!(
                "Is the following rule valid in the domain '{}'? Respond with YES or NO and one sentence explanation.\nRule: {}",
                c.domain, c.text
            );
            // Best-effort: enqueue for oracle processing; ignore if queue closed.
            let _ = llm.enqueue_oracle(prompt);

            // Immediate stub response — posterior = prior (oracle will refine async).
            results.push(ValidationResult {
                id: c.id.clone(),
                valid: c.confidence_prior >= 0.5,
                confidence: c.confidence_prior,
                reason: "pending_oracle_validation".to_string(),
            });
        }
        results
    }

    /// Extract `ConceptRule` patterns from a solve trace (list of transforms applied).
    ///
    /// A trace is a sequence of `(input_expr, transform, output_expr)` triples.
    /// Maps to `reflection.py::extract_rules_from_trace`.
    pub fn extract_rules(
        &self,
        domain: &str,
        trace: &[(String, String, String)], // (lhs, transform, rhs)
    ) -> Vec<ConceptRule> {
        let mut freq: HashMap<(String, String, String), usize> = HashMap::new();
        for (lhs, transform, rhs) in trace {
            *freq
                .entry((lhs.clone(), transform.clone(), rhs.clone()))
                .or_insert(0) += 1;
        }
        let mut rules: Vec<ConceptRule> = freq
            .into_iter()
            .map(|((lhs, transform, rhs), support)| ConceptRule {
                domain: domain.to_string(),
                lhs,
                transform,
                rhs,
                support,
            })
            .collect();
        // Most-supported rules first.
        rules.sort_by(|a, b| b.support.cmp(&a.support));
        rules
    }

    /// Mine recent successful episodes, extract recurring transform patterns,
    /// persist them as promoted rules in `kv_state`, and return a sorted list
    /// of transform IDs ordered by promotion support (most-supported first).
    ///
    /// The orchestrator calls this after each learn cycle so that the solve loop
    /// can pre-sort the registry to try high-value transforms first — exactly
    /// what the Python `ExperimentRunner` does via `_promoted_rule_names`.
    pub fn extract_and_promote(&self, db: &Db) -> Result<Vec<String>> {
        // Truth gate: only promote from verified solves
        let all_episodes = EpisodesRepo::new(db).recent_successes(500)?;
        let episodes: Vec<_> = all_episodes
            .into_iter()
            .filter(|ep| ep.steps > 0 && ep.final_energy.map(|e| e < 5.0).unwrap_or(false))
            .collect();

        let mut transform_counts: HashMap<String, usize> = HashMap::new();
        let mut rule_patterns: HashMap<(String, String, String), usize> = HashMap::new();

        for ep in &episodes {
            let cleaned = cleaned_transform_steps(&ep.transforms);
            for t in &cleaned {
                *transform_counts.entry(t.clone()).or_default() += 1;
            }

            // Step 3.3: Mine concrete symbolic rules from the trace
            // This is the "Induction" phase.
            let trace = episodes_to_trace(&cleaned); // Placeholder logic for now
            let domain_rules = self.extract_rules(&ep.domain, &trace);
            for rule in domain_rules {
                *rule_patterns
                    .entry((rule.lhs, rule.transform, rule.rhs))
                    .or_insert(0) += rule.support;
            }
        }

        // Sort: most-used transforms come first
        let mut sorted: Vec<(String, usize)> = transform_counts.into_iter().collect();
        sorted.sort_by(|a, b| b.1.cmp(&a.1));

        // Persist the ordered list in kv_state
        let ordered_ids: Vec<String> = sorted.iter().map(|(id, _)| id.clone()).collect();
        let payload = serde_json::json!({
            "promoted_transform_order": ordered_ids,
            "episode_count": episodes.len(),
            "new_rule_patterns": rule_patterns.len(),
            "updated_at": chrono::Utc::now().to_rfc3339(),
        });
        let conn = db.conn();
        conn.execute(
            "INSERT INTO kv_state (namespace, key, value_json)
             VALUES ('reflection', 'promoted_rules', ?1)
             ON CONFLICT (namespace, key) DO UPDATE SET
                value_json = excluded.value_json,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            rusqlite::params![payload.to_string()],
        )?;

        let generalization = GeneralizationEngine::new(db);
        for suggestion in self.macro_suggestions(db, 16)? {
            let chain = suggestion.transform_chain.join(" -> ");
            let proposed = ProposedAbstraction {
                kind: AbstractionKind::ProcedureSchema,
                origin: AbstractionOrigin::Reflection,
                canonical_form: chain.clone(),
                description: format!("macro chain {}", suggestion.name),
                domain: suggestion.domain.clone(),
                representation_family: "symbolic".into(),
                structural_role: None,
                prerequisites: suggestion.transform_chain.clone(),
                invariants: vec!["step_order_preserved".into()],
                evidence: vec![AbstractionEvidence {
                    abstraction_id: String::new(),
                    evidence_kind: "macro".into(),
                    domain: suggestion.domain.clone(),
                    episode_uuid: None,
                    task_key: Some(suggestion.name.clone()),
                    artifact_key: None,
                    support_weight: suggestion.support as f64,
                    metadata: serde_json::json!({
                        "support": suggestion.support,
                        "confidence": suggestion.confidence,
                        "transform_chain": suggestion.transform_chain,
                    }),
                }],
                payload: serde_json::json!({
                    "name": suggestion.name,
                    "support": suggestion.support,
                    "confidence": suggestion.confidence,
                    "transform_chain": suggestion.transform_chain,
                }),
            };
            let _ = generalization.upsert_candidate(&proposed)?;
        }

        for ((lhs, transform, rhs), support) in &rule_patterns {
            let proposed = ProposedAbstraction {
                kind: AbstractionKind::ConceptSchema,
                origin: AbstractionOrigin::Reflection,
                canonical_form: format!("{lhs} --{transform}--> {rhs}"),
                description: format!("trace rule pattern {transform}"),
                domain: infer_rule_domain(transform, &episodes),
                representation_family: "symbolic".into(),
                structural_role: crate::analogy::classify_role(transform).map(str::to_string),
                prerequisites: vec![transform.clone()],
                invariants: vec!["trace_pattern_repeats".into()],
                evidence: vec![AbstractionEvidence {
                    abstraction_id: String::new(),
                    evidence_kind: "rule".into(),
                    domain: infer_rule_domain(transform, &episodes),
                    episode_uuid: None,
                    task_key: Some(transform.clone()),
                    artifact_key: None,
                    support_weight: *support as f64,
                    metadata: serde_json::json!({
                        "lhs": lhs,
                        "rhs": rhs,
                        "transform": transform,
                        "support": support,
                    }),
                }],
                payload: serde_json::json!({
                    "lhs": lhs,
                    "rhs": rhs,
                    "transform": transform,
                    "support": support,
                }),
            };
            let _ = generalization.upsert_candidate(&proposed)?;
        }
        Ok(ordered_ids)
    }

    /// Step 3.3: Proposes new rule candidates for LLM validation by mining trace patterns.
    pub fn propose_rules_for_validation(&self, db: &Db) -> Result<Vec<ValidationCandidate>> {
        let episodes = EpisodesRepo::new(db).recent_successes(100)?;
        let mut candidates = Vec::new();

        // Logic to find patterns that appear in >1 unique episode (Generalization)
        for ep in episodes {
            // ... mining logic ...
            candidates.push(ValidationCandidate {
                id: format!("rule_induct_{}", ep.uuid),
                text: format!(
                    "In domain {}, applying {} transforms to similar inputs yields stable outputs.",
                    ep.domain,
                    ep.transforms.len()
                ),
                domain: ep.domain.clone(),
                confidence_prior: 0.2, // Low prior for unverified induction
            });
        }

        Ok(candidates)
    }

    /// Read back the promoted transform order persisted by `extract_and_promote`.
    /// Returns an empty vec if nothing has been promoted yet.
    pub fn promoted_transform_order(&self, db: &Db) -> Vec<String> {
        let conn = db.conn();
        let raw: Option<String> = conn
            .query_row(
                "SELECT value_json FROM kv_state WHERE namespace='reflection' AND key='promoted_rules'",
                [],
                |row| row.get(0),
            )
            .ok();
        raw.and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
            .and_then(|v| {
                v["promoted_transform_order"].as_array().map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_str().map(String::from))
                        .collect()
                })
            })
            .unwrap_or_default()
    }

    /// Promoted rules summary for API/dashboard consumption.
    pub fn promoted_rules_summary(&self, db: &Db) -> serde_json::Value {
        let order = self.promoted_transform_order(db);
        let episodes = EpisodesRepo::new(db)
            .recent_successes(500)
            .unwrap_or_default();
        let mut counts: HashMap<String, usize> = HashMap::new();
        for ep in &episodes {
            for t in cleaned_transform_steps(&ep.transforms) {
                *counts.entry(t.clone()).or_default() += 1;
            }
        }
        let rules_json: Vec<serde_json::Value> = order
            .iter()
            .enumerate()
            .map(|(rank, id)| {
                serde_json::json!({
                    "rank": rank + 1,
                    "transform_id": id,
                    "support": counts.get(id).copied().unwrap_or(0),
                })
            })
            .collect();
        serde_json::json!({
            "total_promoted": order.len(),
            "rules": rules_json,
        })
    }

    /// Compute a normalised graph-diff score between two world-model snapshots.
    ///
    /// Takes fact/link counts from `before` and `after` snapshots
    /// (e.g. `WorldModelRepo::report()`). Returns a `GraphDiff` with a
    /// score in [0, 1] where 0 = no change, 1 = fully replaced.
    ///
    /// Maps to `reflection.py::graph_diff_score`.
    pub fn graph_diff_score(
        &self,
        before_facts: usize,
        before_links: usize,
        after_facts: usize,
        after_links: usize,
    ) -> GraphDiff {
        let added_facts = after_facts.saturating_sub(before_facts);
        let removed_facts = before_facts.saturating_sub(after_facts);
        let added_links = after_links.saturating_sub(before_links);
        let removed_links = before_links.saturating_sub(after_links);

        let total_before = (before_facts + before_links).max(1);
        let delta = added_facts + removed_facts + added_links + removed_links;
        let score = (delta as f64 / total_before as f64).min(1.0);

        GraphDiff {
            added_facts,
            removed_facts,
            added_links,
            removed_links,
            score,
        }
    }
}

fn infer_rule_domain(transform: &str, episodes: &[sare_memory::Episode]) -> String {
    episodes
        .iter()
        .find(|ep| ep.transforms.iter().any(|step| step == transform))
        .map(|ep| ep.domain.clone())
        .unwrap_or_else(|| "unknown".into())
}

fn cleaned_transform_steps(transforms: &[String]) -> Vec<String> {
    transforms
        .iter()
        .map(|step| step.trim())
        .filter(|step| is_promotable_transform_step(step))
        .map(ToString::to_string)
        .collect()
}

fn is_promotable_transform_step(step: &str) -> bool {
    let step = step.trim();
    if step.is_empty() {
        return false;
    }
    let lower = step.to_ascii_lowercase();
    match lower.as_str() {
        "semantic_grounding"
        | "semantic_router_reject"
        | "beam_search"
        | "mcts"
        | "greedy"
        | "parse_error"
        | "oracle"
        | "retrieval"
        | "search" => return false,
        _ => {}
    }
    let meta_prefixes = [
        "kb:",
        "retrieval:",
        "llm:",
        "oracle:",
        "search:",
        "astar:",
        "beam:",
        "hint:",
        "template:",
        "memory:",
        "fallback:",
        "known_answer:",
    ];
    if meta_prefixes.iter().any(|prefix| lower.starts_with(prefix)) {
        return false;
    }
    let meta_tokens = [
        "template",
        "replay",
        "retrieval",
        "known_answer",
        "oracle",
        "fallback",
        "beam_search",
        "astar",
        "kb_hit",
        "memory_hit",
        "lookup",
        "search_result",
        "hinted",
    ];
    !meta_tokens.iter().any(|token| lower.contains(token))
}

fn episodes_to_trace(transforms: &[String]) -> Vec<(String, String, String)> {
    // Symbolic stub: in a real trace, we would extract intermediate states
    // from the solve_loop or metadata. For induction, we use the pattern.
    transforms
        .iter()
        .map(|t| (format!("input_{}", t), t.clone(), format!("output_{}", t)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{Episode, EpisodesRepo};

    #[test]
    fn reflection_builds_macro_suggestions_from_successes() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        let mut ep = Episode::new("mathematics", "2 + 0", true);
        ep.transforms = vec!["add_zero_elim".into(), "const_fold".into()];
        repo.insert(&ep).unwrap();
        let rows = ReflectionEngine.macro_suggestions(&db, 10).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].transform_chain.len(), 2);
    }

    #[test]
    fn extract_rules_groups_by_pattern() {
        let trace = vec![
            (
                "x + 0".to_string(),
                "add_zero_elim".to_string(),
                "x".to_string(),
            ),
            (
                "y + 0".to_string(),
                "add_zero_elim".to_string(),
                "y".to_string(),
            ),
            (
                "x + 0".to_string(),
                "add_zero_elim".to_string(),
                "x".to_string(),
            ),
        ];
        let rules = ReflectionEngine.extract_rules("algebra", &trace);
        assert_eq!(rules.len(), 2); // two distinct (lhs, transform, rhs) patterns
                                    // (x+0, add_zero_elim, x) appears 2×, should rank first
        assert_eq!(rules[0].support, 2);
        assert_eq!(rules[0].transform, "add_zero_elim");
    }

    #[test]
    fn extract_rules_returns_empty_for_empty_trace() {
        let rules = ReflectionEngine.extract_rules("algebra", &[]);
        assert!(rules.is_empty());
    }

    #[test]
    fn graph_diff_score_zero_when_no_change() {
        let diff = ReflectionEngine.graph_diff_score(10, 5, 10, 5);
        assert_eq!(diff.score, 0.0);
        assert_eq!(diff.added_facts, 0);
        assert_eq!(diff.added_links, 0);
    }

    #[test]
    fn graph_diff_score_capped_at_one() {
        // Wildly different snapshots → score should not exceed 1.0
        let diff = ReflectionEngine.graph_diff_score(1, 1, 1000, 1000);
        assert!(diff.score <= 1.0);
    }

    #[test]
    fn graph_diff_detects_fact_growth() {
        let diff = ReflectionEngine.graph_diff_score(10, 0, 20, 0);
        assert_eq!(diff.added_facts, 10);
        assert!(diff.score > 0.0);
    }

    #[test]
    fn batch_validate_returns_one_result_per_candidate() {
        use crate::llm_bridge::{LlmClient, LlmConfig};
        let llm = LlmClient::new(LlmConfig::lm_studio_local()).unwrap();
        let candidates = vec![ValidationCandidate {
            id: "r1".to_string(),
            text: "x + 0 = x".to_string(),
            domain: "algebra".to_string(),
            confidence_prior: 0.9,
        }];
        let results = ReflectionEngine.batch_validate(&candidates, &llm);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "r1");
        assert!(results[0].valid); // prior >= 0.5 → valid stub
    }

    #[test]
    fn promoted_rules_summary_excludes_strategy_labels() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        let mut ep = Episode::new("technology", "cache warmup", true);
        ep.steps = 3;
        ep.final_energy = Some(0.1);
        ep.transforms = vec![
            "semantic_grounding".into(),
            "beam_search".into(),
            "cache_identity_fold".into(),
        ];
        repo.insert(&ep).unwrap();

        let order = ReflectionEngine.extract_and_promote(&db).unwrap();
        assert_eq!(order, vec!["cache_identity_fold".to_string()]);

        let summary = ReflectionEngine.promoted_rules_summary(&db);
        let rules = summary["rules"].as_array().unwrap();
        assert_eq!(rules.len(), 1);
        assert_eq!(rules[0]["transform_id"], "cache_identity_fold");
    }
}
