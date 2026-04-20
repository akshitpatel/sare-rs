//! EWC-lite: Elastic Weight Consolidation for symbolic rule systems.
//!
//! Tracks rule "importance" (observations × confidence EMA) and prevents
//! high-importance rules from being overwritten by low-confidence newcomers.
//! Port of Python `learning/forgetting_prevention.py`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, LearningRepo};

const CONSOLIDATION_THRESHOLD: f64 = 10.0;
const EMA_ALPHA: f64 = 0.1;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ForgettingPreventionState {
    pub importance: HashMap<String, f64>,
    pub lock_count: usize,
}

pub struct ForgettingPrevention {
    state: ForgettingPreventionState,
}

impl ForgettingPrevention {
    pub fn new() -> Self {
        Self {
            state: ForgettingPreventionState::default(),
        }
    }

    pub fn load(db: &Db) -> Result<Self> {
        let lr = LearningRepo::new(db);
        let mut fp = Self::new();
        if let Ok(Some(rec)) = lr.latest_snapshot("forgetting_prevention") {
            if let Ok(state) = serde_json::from_value::<ForgettingPreventionState>(rec.payload) {
                fp.state = state;
            }
        }
        Ok(fp)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        lr.save_snapshot("forgetting_prevention", &serde_json::to_value(&self.state)?)?;
        Ok(())
    }

    /// Call when a rule is successfully used.
    pub fn record_usage(&mut self, rule_name: &str, confidence: f64, observations: usize) {
        if rule_name.is_empty() {
            return;
        }
        let new_importance = observations as f64 * confidence;
        let current = self.state.importance.get(rule_name).copied().unwrap_or(0.0);
        let updated = (1.0 - EMA_ALPHA) * current + EMA_ALPHA * new_importance;
        self.state.importance.insert(rule_name.to_string(), updated);
    }

    /// Returns true if a new rule is allowed to overwrite the existing one.
    pub fn should_overwrite(&self, rule_name: &str, _new_confidence: f64) -> bool {
        match self.state.importance.get(rule_name) {
            None => true,
            Some(&imp) if imp >= CONSOLIDATION_THRESHOLD => {
                tracing::debug!(
                    rule = rule_name,
                    importance = imp,
                    "forgetting-prevention: consolidated rule protected"
                );
                false
            }
            _ => true,
        }
    }

    pub fn consolidate(&mut self) -> usize {
        let locked = self
            .state
            .importance
            .values()
            .filter(|&&v| v >= CONSOLIDATION_THRESHOLD)
            .count();
        self.state.lock_count = locked;
        if locked > 0 {
            tracing::info!("forgetting-prevention: {} rules consolidated", locked);
        }
        locked
    }

    pub fn top_rules(&self, n: usize) -> Vec<(String, f64)> {
        let mut v: Vec<_> = self.state.importance.iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(n);
        v.into_iter().map(|(k, &v)| (k.clone(), v)).collect()
    }

    pub fn stats(&self) -> serde_json::Value {
        let total = self.state.importance.len();
        let avg = if total > 0 {
            self.state.importance.values().sum::<f64>() / total as f64
        } else {
            0.0
        };
        let top: Vec<_> = self
            .top_rules(5)
            .into_iter()
            .map(|(name, imp)| serde_json::json!({"name": name, "importance": imp}))
            .collect();
        serde_json::json!({
            "tracked_rules": total,
            "consolidated": self.state.lock_count,
            "avg_importance": (avg * 100.0).round() / 100.0,
            "top_rules": top,
        })
    }
}

impl Default for ForgettingPrevention {
    fn default() -> Self {
        Self::new()
    }
}
