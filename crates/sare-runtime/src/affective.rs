//! AffectiveEnergy — multi-component curiosity scoring.
//!
//! Gives the system intrinsic curiosity: it actively seeks surprising,
//! novel, and structurally elegant problems.
//! Port of Python `energy/affective_energy.py`.
//!
//! Components:
//!   E_syntax   — expression complexity / richness
//!   E_surprise — prediction error EMA for this expression type
//!   E_novelty  — Jaccard distance from domain centroid
//!   E_beauty   — delimiter balance + symmetry + repetition + compactness

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, LearningRepo};

const INTEREST_THRESHOLD: f64 = 0.55;
const SURPRISE_DECAY: f64 = 0.85;
const MAX_CURIOSITY_EVENTS: usize = 500;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffectiveScore {
    pub expression: String,
    pub e_syntax: f64,
    pub e_surprise: f64,
    pub e_novelty: f64,
    pub e_beauty: f64,
    pub total: f64,
    pub interest_flag: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuriosityEvent {
    pub expression: String,
    pub domain: String,
    pub score: f64,
    pub timestamp_secs: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AffectiveEnergy {
    surprise_history: HashMap<String, f64>,
    concept_centroids: HashMap<String, Vec<String>>,
    curiosity_events: Vec<CuriosityEvent>,
    domain_curiosity: HashMap<String, f64>,
    total_computed: u64,
    total_interesting: u64,
}

impl AffectiveEnergy {
    pub fn new() -> Self {
        Self {
            surprise_history: HashMap::new(),
            concept_centroids: HashMap::new(),
            curiosity_events: Vec::new(),
            domain_curiosity: HashMap::new(),
            total_computed: 0,
            total_interesting: 0,
        }
    }

    pub fn load(db: &Db) -> Result<Self> {
        let repo = LearningRepo::new(db);
        Ok(repo
            .latest_snapshot("affective_energy")?
            .and_then(|record| serde_json::from_value(record.payload).ok())
            .unwrap_or_default())
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        LearningRepo::new(db).save_snapshot("affective_energy", &serde_json::to_value(self)?)?;
        Ok(())
    }

    /// Seed domain centroids from known concept names/rules.
    pub fn calibrate_domain(&mut self, domain: &str, tokens: Vec<String>) {
        self.concept_centroids.insert(domain.to_string(), tokens);
    }

    /// Compute affective score for an expression.
    pub fn compute(
        &mut self,
        expression: &str,
        domain: &str,
        prediction_error: f64,
    ) -> AffectiveScore {
        self.total_computed += 1;
        let tokens = tokenize(expression);

        let e_syntax = syntax_energy(expression);
        let e_surprise = self.surprise_energy(expression, prediction_error);
        let e_novelty = self.novelty_energy(&tokens, domain);
        let e_beauty = beauty_energy(expression, &tokens);

        let total = 0.3 * e_syntax + 0.3 * e_surprise + 0.2 * e_novelty + 0.2 * e_beauty;
        let interest_flag = total >= INTEREST_THRESHOLD;

        if interest_flag {
            self.total_interesting += 1;
            let ev = CuriosityEvent {
                expression: expression.chars().take(80).collect(),
                domain: domain.to_string(),
                score: total,
                timestamp_secs: unix_secs(),
            };
            self.curiosity_events.push(ev);
            if self.curiosity_events.len() > MAX_CURIOSITY_EVENTS {
                self.curiosity_events.drain(0..100);
            }
            let prev = self.domain_curiosity.get(domain).copied().unwrap_or(0.0);
            self.domain_curiosity
                .insert(domain.to_string(), 0.8 * prev + 0.2 * total);
        }

        AffectiveScore {
            expression: expression.chars().take(80).collect(),
            e_syntax,
            e_surprise,
            e_novelty,
            e_beauty,
            total,
            interest_flag,
        }
    }

    /// Update surprise EMA after a solve.
    pub fn register_solve(&mut self, expression: &str, prediction_error: f64) {
        let key = expr_key(expression);
        let prev = self
            .surprise_history
            .get(&key)
            .copied()
            .unwrap_or(prediction_error);
        let updated = SURPRISE_DECAY * prev + (1.0 - SURPRISE_DECAY) * prediction_error;
        self.surprise_history.insert(key, updated);
    }

    /// Return top domains by average curiosity score.
    pub fn curiosity_bias(&self, top_n: usize) -> Vec<(String, f64)> {
        let mut v: Vec<_> = self.domain_curiosity.iter().collect();
        v.sort_by(|a, b| b.1.partial_cmp(a.1).unwrap_or(std::cmp::Ordering::Equal));
        v.truncate(top_n);
        v.into_iter()
            .map(|(d, &s)| (d.clone(), (s * 1000.0).round() / 1000.0))
            .collect()
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "total_computed": self.total_computed,
            "total_interesting": self.total_interesting,
            "interest_rate": if self.total_computed > 0 {
                (self.total_interesting as f64 / self.total_computed as f64 * 1000.0).round() / 1000.0
            } else { 0.0 },
            "top_curious_domains": self.curiosity_bias(5),
            "recent_events": self.curiosity_events.iter().rev().take(5).cloned().collect::<Vec<_>>(),
        })
    }

    fn surprise_energy(&self, expression: &str, prediction_error: f64) -> f64 {
        let key = expr_key(expression);
        let hist = self
            .surprise_history
            .get(&key)
            .copied()
            .unwrap_or(prediction_error);
        (hist * 1.5_f64).min(1.0)
    }

    fn novelty_energy(&self, tokens: &[String], domain: &str) -> f64 {
        let token_set: std::collections::HashSet<&str> =
            tokens.iter().map(|s| s.as_str()).collect();
        if token_set.is_empty() {
            return 0.0;
        }
        match self.concept_centroids.get(domain) {
            None => 1.0,
            Some(centroid) => {
                let centroid_set: std::collections::HashSet<&str> =
                    centroid.iter().map(|s| s.as_str()).collect();
                let union_len = token_set.union(&centroid_set).count();
                if union_len == 0 {
                    return 0.0;
                }
                let inter_len = token_set.intersection(&centroid_set).count();
                1.0 - (inter_len as f64 / union_len as f64)
            }
        }
    }
}

impl Default for AffectiveEnergy {
    fn default() -> Self {
        Self::new()
    }
}

// ── Pure functions ─────────────────────────────────────────────────────────────

fn tokenize(expr: &str) -> Vec<String> {
    expr.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase())
        .collect()
}

fn expr_key(expr: &str) -> String {
    let lower: String = expr.chars().take(200).collect::<String>().to_lowercase();
    let no_ws: String = lower.split_whitespace().collect();
    // collapse numbers and simple vars
    let mut result = String::with_capacity(no_ws.len());
    let mut i = 0;
    let chars: Vec<char> = no_ws.chars().collect();
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            result.push_str("NUM");
            while i < chars.len() && (chars[i].is_ascii_digit() || chars[i] == '.') {
                i += 1;
            }
        } else if chars[i].is_ascii_lowercase() {
            result.push_str("VAR");
            while i < chars.len() && (chars[i].is_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
        } else {
            result.push(chars[i]);
            i += 1;
        }
    }
    result
}

fn syntax_energy(expr: &str) -> f64 {
    let n = expr.len();
    let ops = expr.chars().filter(|&c| "+-*/^=".contains(c)).count();
    let depth = expr.chars().filter(|&c| c == '(').count();
    let raw = (n as f64 / 80.0) + (ops as f64 / 10.0) + (depth as f64 / 5.0);
    (raw / 3.0).min(1.0)
}

fn beauty_energy(expr: &str, tokens: &[String]) -> f64 {
    if expr.is_empty() {
        return 0.0;
    }
    // delimiter balance
    let pairs = [('(', ')'), ('[', ']'), ('{', '}')];
    let mut balanced = true;
    for (open, close) in &pairs {
        let opens = expr.chars().filter(|c| c == open).count();
        let closes = expr.chars().filter(|c| c == close).count();
        if opens != closes {
            balanced = false;
            break;
        }
    }
    let open_total: usize = pairs
        .iter()
        .map(|(o, _)| expr.chars().filter(|c| c == o).count())
        .sum();
    let close_total: usize = pairs
        .iter()
        .map(|(_, c)| expr.chars().filter(|c2| c2 == c).count())
        .sum();
    let delimiter_score = if !balanced {
        0.0
    } else if open_total == 0 && close_total == 0 {
        0.3
    } else {
        let ratio =
            (open_total.min(close_total) as f64) / (open_total.max(close_total).max(1) as f64);
        0.2 + 0.8 * ratio
    };

    // compactness
    let compactness = 1.0 - (expr.len() as f64 / 120.0).min(1.0);
    let compactness_score = 0.2 + 0.8 * compactness;

    // token repetition
    let repetition_score = if tokens.is_empty() {
        0.0
    } else {
        let total = tokens.len();
        let unique: std::collections::HashSet<&str> = tokens.iter().map(|s| s.as_str()).collect();
        if total <= 1 {
            0.0
        } else {
            (total - unique.len()) as f64 / total as f64
        }
    };

    (0.35 * delimiter_score + 0.3 * repetition_score + 0.35 * compactness_score).min(1.0)
}

fn unix_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}
