//! MetaEngine + MetaPlanner — ports `python/sare/meta/planner.py` and the
//! meta-controller layer.
//!
//! - [`MetaEngine`]  — weakness signals, strategy diagnostics (unchanged)
//! - [`MetaPlanner`] — full phase state machine per domain: bootstrap →
//!   exploration → exploitation → mastery → generalisation.  Mirrors the
//!   `PlannerStateMachine` in Python's phase-3 planner.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;

use sare_memory::{Db, EpisodesRepo, LearningRepo};

// ── MetaPolicyScore ───────────────────────────────────────────────────────────

/// Richer per-domain priority score that incorporates self-model signals.
///
/// Replaces the previous ad-hoc `priority = failures + pending*0.5 + (1-rescue_rate)`.
/// Used by `CurriculumBroker` and `MultiTaskScheduler` when a self-model is available.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetaPolicyScore {
    pub domain: String,
    /// Expected gain from domain-specific learning (from trainer_stats).
    pub domain_expected_gain: f64,
    /// Expected gain per source type available for this domain.
    pub source_expected_gain: HashMap<String, f64>,
    /// How useful concepts from this domain have been in transfer/solving.
    pub concept_usefulness: f64,
    /// Reliability of the best known strategy/transform for this domain.
    pub transfer_reliability: f64,
    /// Scaled from self-model exploration pressure (0.0 → exploit, 1.0 → explore).
    pub exploration_pressure: f64,
    /// ROI of corpora that feed this domain (from corpus_progress).
    pub corpus_roi: HashMap<String, f64>,
    /// Final composite priority (higher = schedule more tasks here).
    pub final_priority: f64,
}

// ── WeaknessSignal / MetaEngine (unchanged foundation) ───────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WeaknessSignal {
    pub domain: String,
    pub failures: i64,
    pub pending_tasks: i64,
    pub rescue_rate: f64,
    pub priority: f64,
}

#[derive(Debug, Clone, Default)]
pub struct MetaEngine;

impl MetaEngine {
    pub fn weakness_report(&self, db: &Db, limit: usize) -> Result<Vec<WeaknessSignal>> {
        let failures = EpisodesRepo::new(db).failure_counts_by_domain(limit as i64 * 2)?;
        let queue = LearningRepo::new(db).pending_learning_tasks(200)?;
        let rescue_rows = LearningRepo::new(db).rescue_rows()?;
        let mut rescue_by_domain = HashMap::<String, f64>::new();
        for row in rescue_rows {
            rescue_by_domain
                .entry(row.domain)
                .and_modify(|rate| *rate = (*rate).max(row.rescue_rate))
                .or_insert(row.rescue_rate);
        }
        let mut pending_by_domain = HashMap::<String, i64>::new();
        for task in queue {
            *pending_by_domain.entry(task.domain).or_default() += 1;
        }
        let mut out: Vec<WeaknessSignal> = failures
            .into_iter()
            .map(|(domain, failures)| {
                let pending_tasks = pending_by_domain.get(&domain).copied().unwrap_or(0);
                let rescue_rate = rescue_by_domain.get(&domain).copied().unwrap_or(0.0);
                let priority =
                    failures as f64 + pending_tasks as f64 * 0.5 + (1.0 - rescue_rate).max(0.0);
                WeaknessSignal {
                    domain,
                    failures,
                    pending_tasks,
                    rescue_rate,
                    priority,
                }
            })
            .collect();
        out.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.domain.cmp(&b.domain))
        });
        out.truncate(limit);
        Ok(out)
    }

    /// Compute richer `MetaPolicyScore` per domain by incorporating self-model signals.
    ///
    /// Falls back to the weakness-signal formula if no self-model is provided.
    pub fn policy_scores(
        &self,
        db: &Db,
        self_model: Option<&crate::self_model::SelfModelSnapshot>,
    ) -> Result<Vec<MetaPolicyScore>> {
        let learning_repo = LearningRepo::new(db);
        let live_rates = learning_repo.live_domain_rates(64)?;
        let rescue_rows = learning_repo.rescue_rows()?;

        let rescue_by_domain: HashMap<String, f64> = rescue_rows
            .into_iter()
            .map(|r| (r.domain, r.rescue_rate))
            .collect();

        // Concept usefulness from trainer_stats
        let concept_usefulness_by_domain: HashMap<String, f64> = {
            let reuse = learning_repo.source_reuse_rows()?;
            reuse
                .into_iter()
                .map(|r| {
                    let usefulness = if r.heldout_target_tests > 0 {
                        r.heldout_target_wins as f64 / r.heldout_target_tests as f64
                    } else {
                        0.5
                    };
                    (r.source_kind, usefulness)
                })
                .collect()
        };

        let exploration_pressure = self_model.map(|sm| sm.exploration_pressure).unwrap_or(0.5);

        let corpus_roi_map: HashMap<String, f64> = self_model
            .map(|sm| sm.corpus_roi.clone())
            .unwrap_or_default();

        let scores: Vec<MetaPolicyScore> = live_rates
            .into_iter()
            .map(|row| {
                let transfer_reliability =
                    rescue_by_domain.get(&row.domain).copied().unwrap_or(0.0);
                let concept_usefulness = concept_usefulness_by_domain
                    .get(&row.domain)
                    .copied()
                    .unwrap_or(0.5);

                // Domain expected gain from trainer_stat
                let domain_key = format!("domain_expected_gain::{}", row.domain);
                let domain_expected_gain = learning_repo
                    .trainer_stat_scalar(&domain_key)
                    .unwrap_or(Some(0.5))
                    .unwrap_or(0.5);

                // Final composite priority:
                //   gap = (target - current)
                //   exploration bonus when system is in exploration mode
                //   transfer reliability bonus
                let gap = (0.80 - row.solve_rate).max(0.0);
                let final_priority = gap * 2.0
                    + exploration_pressure * 0.5
                    + transfer_reliability * 0.3
                    + domain_expected_gain * 0.2
                    + concept_usefulness * 0.1;

                MetaPolicyScore {
                    domain: row.domain.clone(),
                    domain_expected_gain,
                    source_expected_gain: HashMap::new(), // populated when known
                    concept_usefulness,
                    transfer_reliability,
                    exploration_pressure,
                    corpus_roi: corpus_roi_map
                        .iter()
                        .filter(|(k, _)| k.contains(&row.domain))
                        .map(|(k, v)| (k.clone(), *v))
                        .collect(),
                    final_priority,
                }
            })
            .collect();

        let mut scores = scores;
        scores.sort_by(|a, b| {
            b.final_priority
                .partial_cmp(&a.final_priority)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.domain.cmp(&b.domain))
        });
        Ok(scores)
    }
}

// ── MetaPlanner — phase state machine ────────────────────────────────────────

/// Learning phase for one domain.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum LearningPhase {
    /// Domain just introduced; we need at least N attempts before judging.
    Bootstrap,
    /// Actively trying many strategies; solve rate < 40%.
    Exploration,
    /// Solve rate 40–75%; refining known strategies.
    Exploitation,
    /// Solve rate > 75%; consolidating & generalising.
    Mastery,
    /// High mastery + evidence of cross-domain transfer.
    Generalisation,
}

impl LearningPhase {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bootstrap => "bootstrap",
            Self::Exploration => "exploration",
            Self::Exploitation => "exploitation",
            Self::Mastery => "mastery",
            Self::Generalisation => "generalisation",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainPhaseState {
    pub domain: String,
    pub phase: LearningPhase,
    pub attempts: usize,
    pub solves: usize,
    pub solve_rate: f64,
    pub transfer_count: usize,
    pub last_transition: Option<String>,
}

impl DomainPhaseState {
    pub fn new(domain: &str) -> Self {
        Self {
            domain: domain.to_string(),
            phase: LearningPhase::Bootstrap,
            attempts: 0,
            solves: 0,
            solve_rate: 0.0,
            transfer_count: 0,
            last_transition: None,
        }
    }

    /// Recompute solve_rate and advance the phase if thresholds are met.
    pub fn tick(&mut self, new_attempts: usize, new_solves: usize, new_transfers: usize) {
        self.attempts += new_attempts;
        self.solves += new_solves;
        self.transfer_count += new_transfers;
        self.solve_rate = self.solves as f64 / self.attempts.max(1) as f64;

        let prev = self.phase.as_str();
        self.phase = compute_phase(self.attempts, self.solve_rate, self.transfer_count);
        if self.phase.as_str() != prev {
            self.last_transition = Some(chrono::Utc::now().to_rfc3339());
        }
    }
}

fn compute_phase(attempts: usize, solve_rate: f64, transfers: usize) -> LearningPhase {
    if attempts < 5 {
        return LearningPhase::Bootstrap;
    }
    if solve_rate >= 0.75 && transfers >= 2 {
        return LearningPhase::Generalisation;
    }
    if solve_rate >= 0.75 {
        return LearningPhase::Mastery;
    }
    if solve_rate >= 0.40 {
        return LearningPhase::Exploitation;
    }
    LearningPhase::Exploration
}

/// Planner action: what the system should do next for a given domain + phase.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum PlannerAction {
    /// Run more diverse problems to establish a baseline.
    RunDiverseProblems,
    /// Try alternative strategies / transforms.
    ExploreNewStrategies,
    /// Focus on the best-known strategy and refine it.
    ExploitBestStrategy,
    /// Generate harder variants; seek transfer opportunities.
    PushBoundary,
    /// Reduce effort on this domain; transfer knowledge to weaker domains.
    DiversifyTransfer,
}

impl PlannerAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RunDiverseProblems => "run_diverse_problems",
            Self::ExploreNewStrategies => "explore_new_strategies",
            Self::ExploitBestStrategy => "exploit_best_strategy",
            Self::PushBoundary => "push_boundary",
            Self::DiversifyTransfer => "diversify_transfer",
        }
    }
}

/// Full MetaPlanner — owns phase states for all known domains.
#[derive(Debug, Clone, Default)]
pub struct MetaPlanner {
    pub domain_states: HashMap<String, DomainPhaseState>,
}

impl MetaPlanner {
    pub fn new() -> Self {
        Self::default()
    }

    /// Load or compute phase states from DB episode history.
    pub fn load_from_db(&mut self, db: &Db) -> Result<()> {
        let episodes = EpisodesRepo::new(db).recent_successes(1000)?;
        let all_eps = EpisodesRepo::new(db).all_recent_failures(1000)?;

        let mut by_domain: HashMap<String, (usize, usize)> = HashMap::new();
        for ep in &all_eps {
            let e = by_domain.entry(ep.domain.clone()).or_default();
            e.0 += 1; // attempts
        }
        for ep in &episodes {
            if let Some(e) = by_domain.get_mut(&ep.domain) {
                e.1 += 1; // solves
            }
        }

        for (domain, (attempts, solves)) in &by_domain {
            let state = self
                .domain_states
                .entry(domain.clone())
                .or_insert_with(|| DomainPhaseState::new(domain));
            state.attempts = *attempts;
            state.solves = *solves;
            state.solve_rate = *solves as f64 / (*attempts).max(1) as f64;
            state.phase = compute_phase(state.attempts, state.solve_rate, state.transfer_count);
        }

        Ok(())
    }

    /// Persist planner state snapshot.
    pub fn save(&self, db: &Db) -> Result<()> {
        LearningRepo::new(db).save_snapshot("meta_planner_state", &json!(self.summary()))
    }

    /// Recommend the next action for a domain.
    pub fn recommend_action(&self, domain: &str) -> PlannerAction {
        let phase = self
            .domain_states
            .get(domain)
            .map(|s| &s.phase)
            .unwrap_or(&LearningPhase::Bootstrap);
        match phase {
            LearningPhase::Bootstrap => PlannerAction::RunDiverseProblems,
            LearningPhase::Exploration => PlannerAction::ExploreNewStrategies,
            LearningPhase::Exploitation => PlannerAction::ExploitBestStrategy,
            LearningPhase::Mastery => PlannerAction::PushBoundary,
            LearningPhase::Generalisation => PlannerAction::DiversifyTransfer,
        }
    }

    /// Overall system phase: the phase of the majority of active domains.
    pub fn system_phase(&self) -> LearningPhase {
        if self.domain_states.is_empty() {
            return LearningPhase::Bootstrap;
        }
        let mut phase_counts: HashMap<&str, usize> = HashMap::new();
        for s in self.domain_states.values() {
            *phase_counts.entry(s.phase.as_str()).or_default() += 1;
        }
        let most = phase_counts
            .into_iter()
            .max_by_key(|&(_, c)| c)
            .map(|(p, _)| p)
            .unwrap_or("bootstrap");
        match most {
            "exploration" => LearningPhase::Exploration,
            "exploitation" => LearningPhase::Exploitation,
            "mastery" => LearningPhase::Mastery,
            "generalisation" => LearningPhase::Generalisation,
            _ => LearningPhase::Bootstrap,
        }
    }

    pub fn summary(&self) -> serde_json::Value {
        let domains: Vec<serde_json::Value> = self
            .domain_states
            .values()
            .map(|s| {
                json!({
                    "domain": s.domain,
                    "phase": s.phase.as_str(),
                    "attempts": s.attempts,
                    "solves": s.solves,
                    "solve_rate": (s.solve_rate * 1000.0).round() / 1000.0,
                    "transfer_count": s.transfer_count,
                    "action": self.recommend_action(&s.domain).as_str(),
                    "last_transition": s.last_transition,
                })
            })
            .collect();
        json!({
            "system_phase": self.system_phase().as_str(),
            "domain_count": self.domain_states.len(),
            "domains": domains,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_transitions() {
        assert_eq!(compute_phase(0, 0.0, 0), LearningPhase::Bootstrap);
        assert_eq!(compute_phase(10, 0.2, 0), LearningPhase::Exploration);
        assert_eq!(compute_phase(10, 0.6, 0), LearningPhase::Exploitation);
        assert_eq!(compute_phase(10, 0.8, 0), LearningPhase::Mastery);
        assert_eq!(compute_phase(10, 0.8, 3), LearningPhase::Generalisation);
    }

    #[test]
    fn planner_recommends_correct_action() {
        let mut planner = MetaPlanner::new();
        planner.domain_states.insert(
            "algebra".to_string(),
            DomainPhaseState {
                domain: "algebra".to_string(),
                phase: LearningPhase::Exploitation,
                attempts: 20,
                solves: 14,
                solve_rate: 0.7,
                transfer_count: 0,
                last_transition: None,
            },
        );
        assert_eq!(
            planner.recommend_action("algebra"),
            PlannerAction::ExploitBestStrategy
        );
    }
}
