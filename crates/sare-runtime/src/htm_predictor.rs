//! HTM-inspired transform sequence predictor.
//!
//! Lightweight n-gram co-occurrence predictor: given the last N transforms
//! applied, predict which transform is most likely to succeed next.
//!
//! Bigram (context=1) + trigram (context=2) blended with domain unigram prior.
//! No ML dependencies — pure frequency counting, persisted via DB snapshot.
//!
//! Port of Python `neuro/htm_predictor.py`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, LearningRepo};

const MIN_EVIDENCE: u64 = 2;
const CONTEXT_LEN: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TransformPrediction {
    pub transform_name: String,
    /// 0.0–1.0 confidence
    pub score: f64,
    /// "bigram" | "trigram" | "domain_prior"
    pub source: String,
    pub context: Vec<String>,
}

/// Sparse n-gram co-occurrence predictor.
///
/// Layout (all `HashMap`s are keyed by domain):
///   bigrams:       domain → prev → next → count
///   trigrams:      domain → (t1,t2) → next → count  (key = "t1|||t2")
///   domain_counts: domain → transform → count
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct HtmState {
    bigrams: HashMap<String, HashMap<String, HashMap<String, u64>>>,
    trigrams: HashMap<String, HashMap<String, HashMap<String, u64>>>,
    domain_counts: HashMap<String, HashMap<String, u64>>,
    total_sequences: u64,
    total_predictions: u64,
    correct_predictions: u64,
}

pub struct HtmPredictor {
    state: HtmState,
    update_count: u64,
}

impl HtmPredictor {
    pub fn new() -> Self {
        Self {
            state: HtmState::default(),
            update_count: 0,
        }
    }

    pub fn load(db: &Db) -> Result<Self> {
        let lr = LearningRepo::new(db);
        let mut predictor = Self::new();
        if let Ok(Some(rec)) = lr.latest_snapshot("htm_predictor") {
            if let Ok(state) = serde_json::from_value::<HtmState>(rec.payload) {
                predictor.state = state;
            }
        }
        Ok(predictor)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        lr.save_snapshot("htm_predictor", &serde_json::to_value(&self.state)?)?;
        Ok(())
    }

    /// Record a completed transform sequence. Successful sequences count double.
    pub fn observe_sequence(&mut self, transforms: &[String], domain: &str, success: bool) {
        if transforms.is_empty() {
            return;
        }
        let weight: u64 = if success { 2 } else { 1 };

        // Domain counts
        for t in transforms {
            *self
                .state
                .domain_counts
                .entry(domain.to_string())
                .or_default()
                .entry(t.clone())
                .or_default() += weight;
        }

        // Bigrams
        for w in transforms.windows(2) {
            *self
                .state
                .bigrams
                .entry(domain.to_string())
                .or_default()
                .entry(w[0].clone())
                .or_default()
                .entry(w[1].clone())
                .or_default() += weight;
        }

        // Trigrams
        for w in transforms.windows(3) {
            let key = format!("{}|||{}", w[0], w[1]);
            *self
                .state
                .trigrams
                .entry(domain.to_string())
                .or_default()
                .entry(key)
                .or_default()
                .entry(w[2].clone())
                .or_default() += weight;
        }

        self.state.total_sequences += 1;
        self.update_count += 1;
    }

    /// Predict the top-K next transforms given recent context.
    pub fn predict_next(
        &mut self,
        recent: &[String],
        domain: &str,
        available: Option<&[String]>,
        top_k: usize,
    ) -> Vec<TransformPrediction> {
        self.state.total_predictions += 1;
        let mut candidates: HashMap<String, f64> = HashMap::new();

        let empty_domain: HashMap<String, HashMap<String, u64>> = HashMap::new();
        let empty_bigram: HashMap<String, u64> = HashMap::new();
        let empty_tri: HashMap<String, u64> = HashMap::new();

        // Trigram (0.6 weight)
        if recent.len() >= 2 {
            let key = format!(
                "{}|||{}",
                recent[recent.len() - 2],
                recent[recent.len() - 1]
            );
            let tri_map = self
                .state
                .trigrams
                .get(domain)
                .unwrap_or(&empty_domain)
                .get(&key)
                .unwrap_or(&empty_tri);
            let total: u64 = tri_map.values().sum();
            if total >= MIN_EVIDENCE {
                for (t, &c) in tri_map {
                    *candidates.entry(t.clone()).or_default() += (c as f64 / total as f64) * 0.6;
                }
            }
        }

        // Bigram (0.3 weight)
        if !recent.is_empty() {
            let prev = &recent[recent.len() - 1];
            let bi_map = self
                .state
                .bigrams
                .get(domain)
                .unwrap_or(&empty_domain)
                .get(prev)
                .unwrap_or(&empty_bigram);
            let total: u64 = bi_map.values().sum();
            if total >= MIN_EVIDENCE {
                for (t, &c) in bi_map {
                    *candidates.entry(t.clone()).or_default() += (c as f64 / total as f64) * 0.3;
                }
            }
        }

        // Domain prior (0.1 weight)
        let dom_counts = self
            .state
            .domain_counts
            .get(domain)
            .cloned()
            .unwrap_or_default();
        let dom_total: u64 = dom_counts.values().sum();
        if dom_total > 0 {
            for (t, &c) in &dom_counts {
                *candidates.entry(t.clone()).or_default() += (c as f64 / dom_total as f64) * 0.1;
            }
        }

        // Filter to available transforms
        if let Some(avail) = available {
            let avail_set: std::collections::HashSet<&str> =
                avail.iter().map(|s| s.as_str()).collect();
            candidates.retain(|t, _| avail_set.contains(t.as_str()));
        }

        // Remove immediately-recent transforms (avoid simple repeat)
        let recent_set: std::collections::HashSet<&str> =
            recent.iter().rev().take(2).map(|s| s.as_str()).collect();
        let filtered: HashMap<_, _> = candidates
            .iter()
            .filter(|(t, _)| !recent_set.contains(t.as_str()))
            .map(|(k, v)| (k.clone(), *v))
            .collect();
        let final_candidates = if filtered.is_empty() {
            candidates
        } else {
            filtered
        };

        let mut ranked: Vec<_> = final_candidates.into_iter().collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k.max(1));

        let tri_key = if recent.len() >= 2 {
            Some(format!(
                "{}|||{}",
                recent[recent.len() - 2],
                recent[recent.len() - 1]
            ))
        } else {
            None
        };

        ranked
            .into_iter()
            .filter(|(_, score)| *score >= 0.01)
            .map(|(t, score)| {
                let source = if tri_key
                    .as_deref()
                    .and_then(|k| self.state.trigrams.get(domain)?.get(k))
                    .is_some()
                {
                    "trigram"
                } else if !recent.is_empty()
                    && self
                        .state
                        .bigrams
                        .get(domain)
                        .and_then(|m| m.get(&recent[recent.len() - 1]))
                        .is_some()
                {
                    "bigram"
                } else {
                    "domain_prior"
                };

                let ctx_start = recent.len().saturating_sub(CONTEXT_LEN);
                TransformPrediction {
                    transform_name: t,
                    score: score.min(1.0),
                    source: source.to_string(),
                    context: recent[ctx_start..].to_vec(),
                }
            })
            .collect()
    }

    /// Re-rank a list of transform names using HTM predictions (best first).
    pub fn rerank(
        &mut self,
        transforms: &[String],
        recent: &[String],
        domain: &str,
    ) -> Vec<String> {
        let preds = self.predict_next(recent, domain, Some(transforms), transforms.len());
        let pred_score: HashMap<&str, f64> = preds
            .iter()
            .map(|p| (p.transform_name.as_str(), p.score))
            .collect();
        let mut indexed: Vec<_> = transforms.iter().enumerate().collect();
        indexed.sort_by(|a, b| {
            let sa = pred_score.get(a.1.as_str()).copied().unwrap_or(0.0);
            let sb = pred_score.get(b.1.as_str()).copied().unwrap_or(0.0);
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        indexed.into_iter().map(|(_, t)| t.clone()).collect()
    }

    pub fn record_outcome(&mut self, predicted: &str, actual: &str) {
        if predicted == actual {
            self.state.correct_predictions += 1;
        }
    }

    pub fn stats(&self) -> serde_json::Value {
        let total_bigrams: u64 = self
            .state
            .bigrams
            .values()
            .flat_map(|m| m.values())
            .flat_map(|m| m.values())
            .sum();
        let total_trigrams: u64 = self
            .state
            .trigrams
            .values()
            .flat_map(|m| m.values())
            .flat_map(|m| m.values())
            .sum();
        let accuracy = if self.state.total_predictions > 0 {
            self.state.correct_predictions as f64 / self.state.total_predictions as f64
        } else {
            0.0
        };
        serde_json::json!({
            "total_sequences": self.state.total_sequences,
            "total_bigrams": total_bigrams,
            "total_trigrams": total_trigrams,
            "domains": self.state.domain_counts.keys().cloned().collect::<Vec<_>>(),
            "prediction_accuracy": (accuracy * 10000.0).round() / 10000.0,
            "total_predictions": self.state.total_predictions,
        })
    }
}

impl Default for HtmPredictor {
    fn default() -> Self {
        Self::new()
    }
}
