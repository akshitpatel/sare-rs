//! Learning Policy — Phase 3: Autonomous Learning Autonomy.
//!
//! Unifies cognitive steering heuristics into a central explicit policy engine.
//! Takes system state (solve rates, surprise, trends) and outputs quotas and
//! difficulty targets to optimize the global learning objective.

use crate::curriculum::CurriculumLane;
use crate::goal_setter::GoalSetter;
use crate::self_model::SelfModelSnapshot;
use anyhow::Result;
use sare_ingest::WorldModelDelta;
use sare_memory::{
    AbstractionRepo, AbstractionStatus, ConceptFormationRepo, Db, EpisodesRepo, LearningRepo,
    SourceReuseRow, SourceTaskCount,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AutonomousQuotas {
    /// Mapping from domain to proportional compute budget (sum = 1.0).
    pub domain_weights: HashMap<String, f64>,
    /// Mapping from curriculum lane to proportional compute budget (sum = 1.0).
    pub lane_weights: HashMap<CurriculumLane, f64>,
    /// Mapping from source kind to expected information gain (0.0 to 1.0).
    pub source_expected_gain: HashMap<String, f64>,
    /// Mapping from domain to goal-alignment weight (1.0 = neutral).
    pub goal_weights: HashMap<String, f64>,
    /// Mapping from domain to curiosity weight (0.0 = neutral).
    pub curiosity_weights: HashMap<String, f64>,
    /// Mapping from domain to pressure created by eval-verified abstractions awaiting transfer.
    pub abstraction_pressure: HashMap<String, f64>,
    /// Mapping from domain to pressure created by pending transfer opportunities.
    pub transfer_opportunity_pressure: HashMap<String, f64>,
    /// Mapping from mutation family / generator kind to replay penalty.
    pub replay_family_penalty: HashMap<String, f64>,
    /// Global difficulty target for problem mutation (0.0 to 1.0).
    pub global_difficulty: f64,
    /// Percentage of the batch reserved for failed frontier problems.
    pub frontier_quota: f64,
    /// Current workspace focus domain, if any.
    pub workspace_focus_domain: Option<String>,
    /// Current workspace focus source kind, if any.
    pub workspace_focus_source: Option<String>,
    /// Current workspace focus module, if any.
    pub workspace_focus_module: Option<String>,
    /// Current workspace focus score, if any.
    pub workspace_focus_score: f64,
}

pub struct LearningDirector;

#[derive(Debug, Clone, Default)]
struct RevisionPressure {
    contradictions: usize,
    weakened: usize,
    strengthened: usize,
    surprise_peak: f64,
    domains: Vec<String>,
}

#[derive(Debug, Clone, Default)]
struct HypothesisPressure {
    failed: usize,
    succeeded: usize,
    domains: Vec<String>,
}

impl LearningDirector {
    /// Computes the steering quotas for the next cycle based on the system's
    /// current self-model and world state.
    pub fn compute_policy(
        db: &Db,
        self_model: &SelfModelSnapshot,
        wm_delta: &WorldModelDelta,
    ) -> Result<AutonomousQuotas> {
        let mut domain_weights = HashMap::new();
        let mut lane_weights = HashMap::new();
        let repo = LearningRepo::new(db);
        let concept_repo = ConceptFormationRepo::new(db);
        let source_rows = repo.source_reuse_rows()?;
        let source_counts = repo.source_task_counts(32)?;
        let revision_pressure = recent_revision_pressure(&repo)?;
        let hypothesis_pressure = recent_hypothesis_pressure(&repo)?;
        let verified_candidate_pressure: f64 = source_rows
            .iter()
            .filter(|row| row.source_kind == "file_learning")
            .map(|row| row.verified as f64)
            .sum();
        let concept_lifecycle = concept_repo.lifecycle_summary()?;
        let low_value_source_pressure = self_model.low_value_sources.len() as f64 * 0.02;
        let deceptive_concept_pressure = self_model.deceptive_concepts.len() as f64 * 0.015;
        let transfer_failure_pressure = if self_model.transfer_failure_pressure.is_empty() {
            0.0
        } else {
            self_model
                .transfer_failure_pressure
                .values()
                .copied()
                .sum::<f64>()
                / self_model.transfer_failure_pressure.len() as f64
        };
        let semantic_memory_pressure = if self_model.semantic_memory_docs >= 200 {
            0.08
        } else if self_model.semantic_memory_docs >= 50 {
            0.04
        } else {
            0.0
        };
        let semantic_quality_pressure = (self_model.semantic_transfer_support * 0.12)
            + (self_model.semantic_cross_representation_support.min(24) as f64 / 24.0) * 0.08
            + self_model.semantic_learning_value.min(1.0) * 0.06
            + self_model.semantic_transfer_value.min(1.0) * 0.08;

        // 1. ZPD Domain Weighting (Zone of Proximal Development)
        // Target domains in the 65-85% solve-rate "sweet spot".
        for domain_score in &self_model.weak_domains {
            let solve_rate = domain_score.solve_rate;
            let weight = if solve_rate < 0.3 {
                // Frustration zone: high priority for repair, but needs scaffolding.
                1.5
            } else if solve_rate < 0.85 {
                // Growth zone: maximum learning happens here.
                2.0
            } else {
                // Mastery zone: reduce weight for repair, increase for generalization.
                0.5
            };
            let instability_bonus = (domain_score.unstable_concept_count as f64 * 0.05).min(0.5);
            let mut adjusted_weight = weight + instability_bonus;
            if symbolic_bias_domain(&domain_score.domain) && solve_rate > 0.55 {
                adjusted_weight *= 0.18;
            } else if symbolic_bias_domain(&domain_score.domain) {
                adjusted_weight *= 0.38;
            } else if !symbolic_bias_domain(&domain_score.domain) {
                adjusted_weight *= 1.2;
            }
            domain_weights.insert(domain_score.domain.clone(), adjusted_weight);
        }

        // Normalize weights
        let total_weight: f64 = domain_weights.values().sum::<f64>().max(1.0);
        for weight in domain_weights.values_mut() {
            *weight /= total_weight;
        }

        // 2. Adaptive Lane Allocation
        // Shift budget between exploration and exploitation.
        let mut repair_weight: f64 = 0.40;
        let mut generalization_weight: f64 = 0.30;
        let mut uncertainty_weight: f64 = 0.20;
        let retention_weight: f64 = 0.10;

        // If surprise is high, pivot to uncertainty reduction.
        if wm_delta.surprise_score > 2.0 {
            uncertainty_weight += 0.15;
            repair_weight -= 0.15;
        }

        if !wm_delta.contradictions_found.is_empty() || !wm_delta.beliefs_weakened.is_empty() {
            uncertainty_weight += 0.10;
            repair_weight -= 0.05;
        }

        if revision_pressure.contradictions > 0 || revision_pressure.weakened > 0 {
            uncertainty_weight += 0.10;
            repair_weight -= 0.05;
        }

        if revision_pressure.surprise_peak > 1.5 {
            uncertainty_weight += 0.10;
            repair_weight -= 0.05;
        }

        if deceptive_concept_pressure > 0.0 || transfer_failure_pressure > 0.3 {
            uncertainty_weight += 0.10;
            repair_weight += 0.05;
            generalization_weight -= 0.05;
        }

        if hypothesis_pressure.failed > hypothesis_pressure.succeeded {
            uncertainty_weight += 0.12;
            repair_weight += 0.04;
            generalization_weight -= 0.04;
        }

        // If mastery is high across core domains, pivot to generalization.
        let avg_solve_rate: f64 = if self_model.weak_domains.is_empty() {
            1.0
        } else {
            self_model
                .weak_domains
                .iter()
                .map(|d| d.solve_rate)
                .sum::<f64>()
                / self_model.weak_domains.len() as f64
        };

        if avg_solve_rate > 0.8 {
            generalization_weight += 0.20;
            repair_weight -= 0.20;
        }

        if concept_lifecycle.blocked > 0 || !self_model.unstable_concepts.is_empty() {
            repair_weight += 0.10;
            generalization_weight -= 0.05;
        }

        if verified_candidate_pressure > 0.0 || concept_lifecycle.generalizing > 0 {
            generalization_weight += 0.10;
            retention_weight_adjust(&mut repair_weight, &mut uncertainty_weight);
        }

        if semantic_memory_pressure > 0.0 || semantic_quality_pressure > 0.0 {
            let semantic_total = semantic_memory_pressure + semantic_quality_pressure;
            generalization_weight += semantic_total;
            uncertainty_weight += semantic_total * 0.5;
            repair_weight -= semantic_total * 0.5;
        }

        if low_value_source_pressure > 0.0 {
            repair_weight += low_value_source_pressure.min(0.08);
        }

        let source_expected_gain =
            compute_source_expected_gain(&source_rows, &source_counts, self_model);
        let goal_weights = load_goal_weights(db);
        let curiosity_weights = load_curiosity_weights(db);
        let abstraction_pressure = load_abstraction_pressure(db);
        let transfer_opportunity_pressure = load_transfer_opportunity_pressure(db);
        let replay_family_penalty = load_replay_family_penalty(db);
        let (
            workspace_focus_domain,
            workspace_focus_source,
            workspace_focus_module,
            workspace_focus_score,
        ) = load_workspace_focus(db);

        if !revision_pressure.domains.is_empty() {
            for domain in &revision_pressure.domains {
                *domain_weights.entry(domain.clone()).or_insert(0.0) += 0.25;
            }
        }

        if !hypothesis_pressure.domains.is_empty() {
            for domain in &hypothesis_pressure.domains {
                *domain_weights.entry(domain.clone()).or_insert(0.0) += 0.2;
            }
        }

        for (domain, pressure) in &self_model.transfer_failure_pressure {
            *domain_weights.entry(domain.clone()).or_insert(0.0) += pressure.min(0.4);
        }
        for (domain, pressure) in &abstraction_pressure {
            *domain_weights.entry(domain.clone()).or_insert(0.0) += pressure.min(0.35);
        }
        for (domain, pressure) in &transfer_opportunity_pressure {
            *domain_weights.entry(domain.clone()).or_insert(0.0) += pressure.min(0.45);
        }

        let total_weight: f64 = domain_weights.values().sum::<f64>().max(1.0);
        for weight in domain_weights.values_mut() {
            *weight /= total_weight;
        }

        repair_weight = repair_weight.max(0.05);
        generalization_weight = generalization_weight.max(0.10);
        uncertainty_weight = uncertainty_weight.max(0.10);

        lane_weights.insert(CurriculumLane::WeaknessRepair, repair_weight);
        lane_weights.insert(CurriculumLane::ConceptGeneralization, generalization_weight);
        lane_weights.insert(CurriculumLane::WorldModelUncertainty, uncertainty_weight);
        lane_weights.insert(CurriculumLane::Retention, retention_weight);

        // 3. Difficulty & Frontier
        let global_difficulty = if avg_solve_rate > 0.9 { 0.8 } else { 0.5 };
        let frontier_quota = (1.0 - avg_solve_rate).clamp(0.20, 0.70);

        Ok(AutonomousQuotas {
            domain_weights,
            lane_weights,
            source_expected_gain,
            goal_weights,
            curiosity_weights,
            abstraction_pressure,
            transfer_opportunity_pressure,
            replay_family_penalty,
            global_difficulty,
            frontier_quota,
            workspace_focus_domain,
            workspace_focus_source,
            workspace_focus_module,
            workspace_focus_score,
        })
    }
}

fn retention_weight_adjust(repair_weight: &mut f64, uncertainty_weight: &mut f64) {
    *repair_weight -= 0.05;
    *uncertainty_weight -= 0.05;
}

fn load_goal_weights(db: &Db) -> HashMap<String, f64> {
    GoalSetter::load(db)
        .map(|setter| {
            setter
                .active_goals()
                .into_iter()
                .map(|goal| (goal.domain.clone(), goal.curriculum_weight))
                .collect()
        })
        .unwrap_or_default()
}

fn load_curiosity_weights(db: &Db) -> HashMap<String, f64> {
    crate::affective::AffectiveEnergy::load(db)
        .map(|affective| {
            affective
                .curiosity_bias(16)
                .into_iter()
                .map(|(domain, score)| (domain, score))
                .collect()
        })
        .unwrap_or_default()
}

fn load_workspace_focus(db: &Db) -> (Option<String>, Option<String>, Option<String>, f64) {
    let payload = LearningRepo::new(db)
        .latest_snapshot("workspace_focus")
        .ok()
        .flatten()
        .map(|record| record.payload)
        .unwrap_or(Value::Null);
    let domain = payload
        .get("domain")
        .and_then(Value::as_str)
        .map(str::to_string);
    let source = payload
        .get("source_kind")
        .and_then(Value::as_str)
        .map(str::to_string);
    let module = payload
        .get("module")
        .and_then(Value::as_str)
        .map(str::to_string);
    let score = payload.get("score").and_then(Value::as_f64).unwrap_or(0.0);
    (domain, source, module, score)
}

fn load_abstraction_pressure(db: &Db) -> HashMap<String, f64> {
    let repo = AbstractionRepo::new(db);
    repo.by_status(AbstractionStatus::EvalVerified, 128)
        .unwrap_or_default()
        .into_iter()
        .fold(HashMap::new(), |mut acc, abstraction| {
            let pressure = (0.15
                + abstraction.confidence.min(1.0) * 0.35
                + (abstraction.support_count.min(12) as f64 / 12.0) * 0.25)
                .min(1.0);
            *acc.entry(abstraction.domain).or_insert(0.0) += pressure;
            acc
        })
}

fn load_transfer_opportunity_pressure(db: &Db) -> HashMap<String, f64> {
    let repo = AbstractionRepo::new(db);
    repo.pending_transfer(256)
        .unwrap_or_default()
        .into_iter()
        .fold(HashMap::new(), |mut acc, opportunity| {
            *acc.entry(opportunity.target_domain).or_insert(0.0) +=
                (0.2 + opportunity.confidence.min(1.0) * 0.8).min(1.2);
            acc
        })
}

fn load_replay_family_penalty(db: &Db) -> HashMap<String, f64> {
    let repo = LearningRepo::new(db);
    let mut penalties = HashMap::new();
    for task in repo
        .pending_tasks_by_source("transfer_probe", 512)
        .unwrap_or_default()
    {
        let family = task
            .last_result
            .get("mutation_family")
            .and_then(Value::as_str)
            .or_else(|| {
                task.last_result
                    .get("generator_kind")
                    .and_then(Value::as_str)
            })
            .unwrap_or("transfer_probe");
        *penalties
            .entry(format!("family::{}", normalize_replay_label(family)))
            .or_insert(0.0) += 0.12;
    }

    let episodes = EpisodesRepo::new(db)
        .recent_episodes(512)
        .unwrap_or_default();
    if episodes.is_empty() {
        return penalties;
    }

    let mut family_counts = HashMap::new();
    let mut domain_counts = HashMap::new();
    let mut source_counts = HashMap::new();
    for episode in episodes {
        *family_counts
            .entry(expression_replay_penalty_family(
                &episode.domain,
                &episode.problem,
            ))
            .or_insert(0usize) += 1;
        *domain_counts
            .entry(episode.domain.clone())
            .or_insert(0usize) += 1;
        if let Some(source_kind) = episode.metadata.get("source_kind").and_then(Value::as_str) {
            *source_counts
                .entry(source_kind.to_string())
                .or_insert(0usize) += 1;
        }
    }

    for (family, count) in family_counts {
        if count < 3 {
            continue;
        }
        *penalties.entry(format!("family::{family}")).or_insert(0.0) +=
            (((count - 2) as f64) * 0.18).min(1.8);
    }

    let total_events = domain_counts.values().sum::<usize>().max(1) as f64;
    for (domain, count) in domain_counts {
        let share = count as f64 / total_events;
        if count < 24 && share < 0.28 {
            continue;
        }
        *penalties.entry(format!("domain::{domain}")).or_insert(0.0) +=
            (((share - 0.22).max(0.0) * 5.0) + ((count as f64) / 96.0)).min(2.4);
    }

    for (source_kind, count) in source_counts {
        let share = count as f64 / total_events;
        if count < 32 && share < 0.40 {
            continue;
        }
        *penalties
            .entry(format!("source::{source_kind}"))
            .or_insert(0.0) +=
            (((share - 0.35).max(0.0) * 4.0) + ((count as f64) / 128.0)).min(1.6);
    }
    penalties
}

fn expression_replay_penalty_family(domain: &str, expression: &str) -> String {
    let trimmed = expression.trim();
    let label = if let Some((prefix, _)) = trimmed.split_once(':') {
        let words = prefix.split_whitespace().count();
        if (2..=18).contains(&words) {
            prefix.trim().to_string()
        } else {
            trimmed
                .split_whitespace()
                .take(10)
                .collect::<Vec<_>>()
                .join(" ")
        }
    } else {
        trimmed
            .split_whitespace()
            .take(10)
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!("{}::{}", domain, normalize_replay_label(&label))
}

fn normalize_replay_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut last_was_sep = false;
    for ch in value.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_was_sep = false;
        } else if !last_was_sep {
            out.push('_');
            last_was_sep = true;
        }
    }
    out.trim_matches('_').chars().take(72).collect()
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn compute_source_expected_gain(
    source_rows: &[SourceReuseRow],
    source_counts: &[SourceTaskCount],
    self_model: &SelfModelSnapshot,
) -> HashMap<String, f64> {
    let mut names = source_rows
        .iter()
        .map(|row| row.source_kind.clone())
        .chain(source_counts.iter().map(|row| row.source_kind.clone()))
        .collect::<Vec<_>>();
    names.extend([
        "grounded_review".to_string(),
        "uncertainty_reduction".to_string(),
        "contradiction_probe".to_string(),
        "transfer_probe".to_string(),
        "file_learning".to_string(),
        "dataset".to_string(),
        "book".to_string(),
        "wikipedia".to_string(),
        "concept_generalization".to_string(),
        "failure_replay".to_string(),
        "retention_review".to_string(),
        "hard_problem".to_string(),
    ]);
    names.sort();
    names.dedup();

    let row_by_source: HashMap<&str, &SourceReuseRow> = source_rows
        .iter()
        .map(|row| (row.source_kind.as_str(), row))
        .collect();
    let count_by_source: HashMap<&str, &SourceTaskCount> = source_counts
        .iter()
        .map(|row| (row.source_kind.as_str(), row))
        .collect();
    let high_value: HashMap<&str, f64> = self_model
        .high_value_sources
        .iter()
        .map(|row| (row.source_id.as_str(), row.usefulness))
        .collect();
    let low_value: HashMap<&str, f64> = self_model
        .low_value_sources
        .iter()
        .map(|row| (row.source_id.as_str(), row.usefulness))
        .collect();

    let mut out = HashMap::new();
    for source in names {
        let prior = source_prior(&source);
        let row = row_by_source.get(source.as_str()).copied();
        let counts = count_by_source.get(source.as_str()).copied();
        let artifacts = row.map(|row| row.artifacts.max(0) as f64).unwrap_or(0.0);
        let attempts = counts
            .map(|row| (row.done + row.failed).max(0) as f64)
            .unwrap_or(0.0);
        let evidence = clamp01((artifacts + attempts) / 12.0);
        let verified_rate = row
            .map(|row| ratio(row.verified, row.artifacts, prior))
            .unwrap_or(prior);
        let reuse_rate = row
            .map(|row| ratio(row.reused_in_solving, row.artifacts, 0.0))
            .unwrap_or(0.0);
        let transfer_rate = row
            .map(|row| {
                ratio(
                    row.heldout_target_wins,
                    row.heldout_target_tests,
                    verified_rate,
                )
            })
            .unwrap_or(verified_rate);
        let success_rate = counts
            .map(|row| ratio(row.done, row.done + row.failed, verified_rate))
            .unwrap_or(verified_rate);
        let gain_rate = row
            .map(|row| clamp01(row.free_solve_gain / (row.artifacts.max(1) as f64)))
            .unwrap_or(0.0);
        let usefulness = high_value
            .get(source.as_str())
            .copied()
            .or_else(|| low_value.get(source.as_str()).copied())
            .unwrap_or(prior);
        let shallow_success = (success_rate - transfer_rate).max(0.0);
        let expected = success_rate * 0.18
            + verified_rate * 0.22
            + reuse_rate * 0.18
            + transfer_rate * 0.24
            + gain_rate * 0.10
            + usefulness * 0.08
            - shallow_success * 0.18;
        let mut blended = clamp01((expected * evidence) + (prior * (1.0 - evidence)));

        if let Some(score) = high_value.get(source.as_str()) {
            blended = clamp01(blended + ((*score - 0.5) * 0.18));
        }
        if let Some(score) = low_value.get(source.as_str()) {
            blended = clamp01(blended - ((0.5 - *score).max(0.0) * 0.25));
        }

        if matches!(
            source.as_str(),
            "uncertainty_reduction" | "contradiction_probe" | "transfer_probe"
        ) {
            blended = blended.max(0.64);
        } else if source == "grounded_review" {
            blended = blended.max(0.62);
        } else if matches!(
            source.as_str(),
            "dataset" | "book" | "wikipedia" | "file_learning"
        ) {
            blended = blended.max(0.56);
        } else if source == "failure_replay" {
            blended = blended.min(0.40);
        } else if source == "retention_review" {
            blended = blended.min(0.46);
        }

        out.insert(source, round3(blended));
    }

    out
}

fn source_prior(source: &str) -> f64 {
    match source {
        "uncertainty_reduction" | "contradiction_probe" | "transfer_probe" => 0.68,
        "grounded_review" => 0.66,
        "dataset" | "book" | "wikipedia" | "file_learning" => 0.58,
        "concept_generalization" => 0.50,
        "hard_problem" => 0.46,
        "failure_replay" => 0.32,
        "retention_review" => 0.40,
        _ => 0.52,
    }
}

fn ratio(numerator: i64, denominator: i64, default: f64) -> f64 {
    if denominator <= 0 {
        return default;
    }
    clamp01(numerator.max(0) as f64 / denominator as f64)
}

fn clamp01(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

fn round3(value: f64) -> f64 {
    (value * 1000.0).round() / 1000.0
}

fn recent_revision_pressure(repo: &LearningRepo<'_>) -> Result<RevisionPressure> {
    let snapshots = repo.recent_snapshots("world_model_revision", 8)?;
    let mut pressure = RevisionPressure::default();

    for snapshot in snapshots {
        let summary = snapshot.payload.get("revision_summary").or_else(|| {
            snapshot
                .payload
                .get("payload")
                .and_then(|p| p.get("revision_summary"))
        });
        let delta = snapshot
            .payload
            .get("delta")
            .or_else(|| snapshot.payload.get("payload").and_then(|p| p.get("delta")));

        pressure.contradictions += summary_count(summary, "contradictions_found");
        pressure.weakened += summary_count(summary, "beliefs_weakened");
        pressure.strengthened += summary_count(summary, "beliefs_strengthened");
        pressure.surprise_peak = pressure.surprise_peak.max(
            snapshot
                .payload
                .get("surprise_score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        );

        if let Some(domains) = delta
            .and_then(|d| d.get("domains_affected"))
            .and_then(Value::as_array)
        {
            for domain in domains.iter().filter_map(Value::as_str) {
                if !pressure.domains.iter().any(|d| d == domain) {
                    pressure.domains.push(domain.to_string());
                }
            }
        }
    }

    Ok(pressure)
}

fn summary_count(summary: Option<&Value>, key: &str) -> usize {
    summary
        .and_then(|s| s.get(key))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize
}

fn recent_hypothesis_pressure(repo: &LearningRepo<'_>) -> Result<HypothesisPressure> {
    let snapshots = repo.recent_snapshots("hypothesis_feedback", 8)?;
    let mut pressure = HypothesisPressure::default();

    for snapshot in snapshots {
        let events = snapshot
            .payload
            .get("events")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        for event in events {
            let solved = event
                .get("solved")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            if solved {
                pressure.succeeded += 1;
            } else {
                pressure.failed += 1;
            }
            if let Some(domain) = event.get("domain").and_then(Value::as_str) {
                if !pressure.domains.iter().any(|d| d == domain) {
                    pressure.domains.push(domain.to_string());
                }
            }
        }
    }

    Ok(pressure)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{ArtifactRecord, Episode, EpisodesRepo, LearningTask};
    use serde_json::Value;

    #[test]
    fn compute_policy_exposes_source_priors_on_empty_db() {
        let db = Db::open_in_memory().unwrap();
        let policy = LearningDirector::compute_policy(
            &db,
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
        )
        .unwrap();

        assert!(
            policy
                .source_expected_gain
                .get("grounded_review")
                .copied()
                .unwrap_or_default()
                > policy
                    .source_expected_gain
                    .get("failure_replay")
                    .copied()
                    .unwrap_or_default()
        );
        assert!(
            policy
                .source_expected_gain
                .get("uncertainty_reduction")
                .copied()
                .unwrap_or_default()
                >= 0.64
        );
    }

    #[test]
    fn compute_policy_prefers_grounded_evidence_over_failure_replay() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);

        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "grounded::bio".into(),
            domain: "biology".into(),
            source_kind: "grounded_review".into(),
            source_locator: "test://grounded".into(),
            title: "grounded".into(),
            verified: true,
            priority_boost: 1.0,
            reused_in_solving: 5,
            heldout_target_wins: 4,
            heldout_target_tests: 5,
            free_solve_gain: 2.0,
            payload: Value::Null,
        })
        .unwrap();
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "replay::math".into(),
            domain: "mathematics".into(),
            source_kind: "failure_replay".into(),
            source_locator: "test://replay".into(),
            title: "replay".into(),
            verified: false,
            priority_boost: 0.1,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 3,
            free_solve_gain: 0.0,
            payload: Value::Null,
        })
        .unwrap();

        repo.upsert_learning_task(&LearningTask {
            task_key: "grounded::done".into(),
            domain: "biology".into(),
            expression: "Describe membrane transport".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "grounded::bio".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "done".into(),
            attempts: 1,
            successes: 1,
            last_result: Value::Null,
        })
        .unwrap();
        repo.upsert_learning_task(&LearningTask {
            task_key: "replay::failed".into(),
            domain: "mathematics".into(),
            expression: "2 + 3".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "replay::math".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "failed".into(),
            attempts: 1,
            successes: 0,
            last_result: Value::Null,
        })
        .unwrap();

        let policy = LearningDirector::compute_policy(
            &db,
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
        )
        .unwrap();

        assert!(
            policy
                .source_expected_gain
                .get("grounded_review")
                .copied()
                .unwrap_or_default()
                > policy
                    .source_expected_gain
                    .get("failure_replay")
                    .copied()
                    .unwrap_or_default()
        );
    }

    #[test]
    fn compute_policy_penalizes_recent_domain_and_family_replay() {
        let db = Db::open_in_memory().unwrap();
        let episodes = EpisodesRepo::new(&db);
        for _ in 0..12 {
            let mut episode = Episode::new(
                "knowledge",
                "Grounded causal check: In knowledge, identify one concrete cause -> effect link and cite the supporting evidence",
                true,
            );
            episode.metadata = serde_json::json!({"source_kind": "dataset"});
            episodes.insert(&episode).unwrap();
        }

        let policy = LearningDirector::compute_policy(
            &db,
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
        )
        .unwrap();

        assert!(
            policy
                .replay_family_penalty
                .get("domain::knowledge")
                .copied()
                .unwrap_or_default()
                > 0.0
        );
        assert!(
            policy
                .replay_family_penalty
                .get("source::dataset")
                .copied()
                .unwrap_or_default()
                > 0.0
        );
        assert!(
            policy
                .replay_family_penalty
                .get("family::knowledge::grounded_causal_check")
                .copied()
                .unwrap_or_default()
                > 0.0
        );
    }
}
