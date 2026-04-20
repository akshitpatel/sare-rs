//! GoalSetter — persistent multi-domain goal stack.
//!
//! Maintains active learning goals with TTL, priority, and progress tracking.
//! Goals are generated from weak domains (low solve rate) and persist across
//! daemon restarts. Port of Python `meta/goal_setter.py`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, LearningRepo};

const DEFAULT_TTL_SECS: f64 = 7.0 * 24.0 * 3600.0; // 7 days
const MAX_ACTIVE_GOALS: usize = 5;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub enum GoalStatus {
    Active,
    Achieved,
    Expired,
    Paused,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Goal {
    pub id: String,
    pub domain: String,
    pub description: String,
    pub target_solve_rate: f64,
    pub current_solve_rate: f64,
    pub status: GoalStatus,
    pub created_at: f64,
    pub expires_at: f64,
    pub priority: f64,
    pub curriculum_weight: f64,
}

impl Goal {
    pub fn new(domain: &str, description: &str, target_rate: f64) -> Self {
        let now = unix_secs();
        Self {
            id: format!("goal_{}_{}", domain, now as u64),
            domain: domain.to_string(),
            description: description.to_string(),
            target_solve_rate: target_rate,
            current_solve_rate: 0.0,
            status: GoalStatus::Active,
            created_at: now,
            expires_at: now + DEFAULT_TTL_SECS,
            priority: 1.0,
            curriculum_weight: 1.5,
        }
    }

    pub fn is_expired(&self) -> bool {
        unix_secs() > self.expires_at
    }

    pub fn update_progress(&mut self, solve_rate: f64) {
        self.current_solve_rate = solve_rate;
        if solve_rate >= self.target_solve_rate {
            self.status = GoalStatus::Achieved;
            tracing::info!(
                "goal-setter: goal '{}' achieved (rate={:.2})",
                self.description,
                solve_rate
            );
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct GoalSetterState {
    goals: Vec<Goal>,
    achieved_count: u64,
    generated_count: u64,
}

pub struct GoalSetter {
    state: GoalSetterState,
}

impl GoalSetter {
    pub fn new() -> Self {
        Self {
            state: GoalSetterState::default(),
        }
    }

    pub fn load(db: &Db) -> Result<Self> {
        let lr = LearningRepo::new(db);
        let mut gs = Self::new();
        if let Ok(Some(rec)) = lr.latest_snapshot("goal_setter") {
            if let Ok(state) = serde_json::from_value::<GoalSetterState>(rec.payload) {
                gs.state = state;
            }
        }
        Ok(gs)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        lr.save_snapshot("goal_setter", &serde_json::to_value(&self.state)?)?;
        Ok(())
    }

    /// Generate goals from domain solve-rate map. Called periodically.
    pub fn generate_from_domain_rates(&mut self, domain_rates: &HashMap<String, f64>) {
        // Prune expired / achieved
        for goal in self.state.goals.iter_mut() {
            if goal.is_expired() && goal.status == GoalStatus::Active {
                goal.status = GoalStatus::Expired;
            }
        }

        let active_domains: std::collections::HashSet<String> = self
            .state
            .goals
            .iter()
            .filter(|g| g.status == GoalStatus::Active)
            .map(|g| g.domain.clone())
            .collect();

        // Generate goals for weak domains not already targeted
        let mut weak: Vec<_> = domain_rates
            .iter()
            .filter(|(d, &r)| r < 0.6 && !active_domains.contains(*d))
            .collect();
        weak.sort_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal));

        for (domain, &rate) in weak
            .iter()
            .take(MAX_ACTIVE_GOALS.saturating_sub(active_domains.len()))
        {
            let target = (rate + 0.2).min(0.85);
            let desc = format!(
                "Improve {} solve rate from {:.0}% to {:.0}%",
                domain,
                rate * 100.0,
                target * 100.0
            );
            let mut goal = Goal::new(domain, &desc, target);
            goal.priority = 1.0 - rate; // weakest domain = highest priority
            self.state.goals.push(goal);
            self.state.generated_count += 1;
            tracing::info!("goal-setter: generated goal for domain '{}'", domain);
        }
    }

    /// Update progress for all active goals given fresh domain rates.
    pub fn update_progress(&mut self, domain_rates: &HashMap<String, f64>) {
        let mut achieved = 0u64;
        for goal in self.state.goals.iter_mut() {
            if goal.status != GoalStatus::Active {
                continue;
            }
            if let Some(&rate) = domain_rates.get(&goal.domain) {
                goal.update_progress(rate);
                if goal.status == GoalStatus::Achieved {
                    achieved += 1;
                }
            }
        }
        self.state.achieved_count += achieved;
    }

    /// Return active goals sorted by priority (highest first).
    pub fn active_goals(&self) -> Vec<&Goal> {
        let mut goals: Vec<_> = self
            .state
            .goals
            .iter()
            .filter(|g| g.status == GoalStatus::Active)
            .collect();
        goals.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        goals
    }

    /// Returns the extra curriculum weight for a domain if an active goal targets it.
    pub fn curriculum_weight(&self, domain: &str) -> f64 {
        self.state
            .goals
            .iter()
            .filter(|g| g.status == GoalStatus::Active && g.domain == domain)
            .map(|g| g.curriculum_weight)
            .fold(1.0_f64, |acc, w| acc.max(w))
    }

    pub fn status_json(&self) -> serde_json::Value {
        serde_json::json!({
            "active_goals": self.active_goals().iter().map(|g| serde_json::json!({
                "id": g.id,
                "domain": g.domain,
                "description": g.description,
                "target": g.target_solve_rate,
                "current": g.current_solve_rate,
                "priority": g.priority,
            })).collect::<Vec<_>>(),
            "total_generated": self.state.generated_count,
            "total_achieved": self.state.achieved_count,
        })
    }
}

impl Default for GoalSetter {
    fn default() -> Self {
        Self::new()
    }
}

fn unix_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
