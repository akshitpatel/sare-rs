use std::collections::{HashMap, VecDeque};

/// Surprise threshold at which a `surprise_high` event is published.
pub const SURPRISE_HIGH_THRESHOLD: f64 = 2.0;

#[derive(Debug, Clone, PartialEq)]
pub struct PredictionError {
    pub predicted_transform: String,
    pub actual_transform: String,
    pub predicted_delta: f64,
    pub actual_delta: f64,
    pub surprise: f64,
    pub domain: String,
    pub timestamp: f64,
}

impl PredictionError {
    pub fn was_correct(&self) -> bool {
        self.predicted_transform == self.actual_transform
    }
}

#[derive(Default)]
pub struct PredictiveEngine {
    pub try_counts: HashMap<String, HashMap<String, usize>>,
    pub history: VecDeque<PredictionError>,
    pub domain_surprise: HashMap<String, VecDeque<f64>>,
    pub total_predictions: usize,
    pub correct_predictions: usize,
    /// EMA weights per (domain, transform) for `update_model`.
    domain_weights: HashMap<String, HashMap<String, f64>>,
}

impl PredictiveEngine {
    pub fn new() -> Self {
        Self {
            try_counts: HashMap::new(),
            history: VecDeque::with_capacity(500),
            domain_surprise: HashMap::new(),
            total_predictions: 0,
            correct_predictions: 0,
            domain_weights: HashMap::new(),
        }
    }

    pub fn get_stage_weights(stage_level: usize) -> (f64, f64) {
        match stage_level {
            0 => (0.90, 0.10),
            1 => (0.80, 0.20),
            2 => (0.65, 0.35),
            3 => (0.50, 0.50),
            4 => (0.35, 0.65),
            5 => (0.20, 0.80),
            6 => (0.10, 0.90),
            _ => (0.05, 0.95), // Researcher exploits
        }
    }

    pub fn select_action(
        &self,
        transforms: &[String],
        stage_level: usize,
        domain: &str,
    ) -> Vec<(String, f64)> {
        let (e_w, p_w) = Self::get_stage_weights(stage_level);

        let domain_counts = self.try_counts.get(domain);
        let max_count = domain_counts
            .and_then(|dc| dc.values().max())
            .copied()
            .unwrap_or(1)
            .max(1);

        let mut scored: Vec<(String, f64)> = transforms
            .iter()
            .map(|t| {
                let tries = domain_counts.and_then(|dc| dc.get(t)).copied().unwrap_or(0);
                let epistemic = 1.0 / (1.0 + ((tries as f64) / max_count as f64).ln_1p());
                let pragmatic = (tries as f64 / (max_count as f64 * 2.0).max(1.0)).min(1.0);
                let efe = e_w * epistemic + p_w * pragmatic;
                (t.clone(), efe)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    // ── CASCADE §1.3 additions ────────────────────────────────────────────────

    /// Predict the next best transforms for a domain, ranked by EFE score.
    ///
    /// Returns `(transform_id, confidence)` pairs in descending confidence order.
    /// When no history is available, returns an empty slice (caller should
    /// fall back to default beam-search ordering).
    pub fn predict_next_state(&self, domain: &str) -> Vec<(String, f64)> {
        let domain_counts = match self.try_counts.get(domain) {
            Some(dc) if !dc.is_empty() => dc,
            _ => return Vec::new(),
        };
        let total: usize = domain_counts.values().sum();
        let total_f = total.max(1) as f64;

        // Apply learned EMA weights if available, else use empirical frequency.
        let weights = self.domain_weights.get(domain);
        let mut ranked: Vec<(String, f64)> = domain_counts
            .iter()
            .map(|(t, &count)| {
                let freq = count as f64 / total_f;
                let ema = weights.and_then(|w| w.get(t)).copied().unwrap_or(freq);
                // Blend: 60% EMA, 40% frequency
                let confidence = 0.6 * ema + 0.4 * freq;
                (t.clone(), confidence)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked
    }

    /// Compute the surprise (prediction error) between expected and observed energy delta.
    ///
    /// Maps to `predictive_loop.py::compute_prediction_error`.
    pub fn compute_prediction_error(&self, predicted: f64, actual: f64) -> f64 {
        (predicted - actual).abs()
    }

    /// Update EMA weights for the given `(domain, transform)` pair.
    ///
    /// `error` is the surprise returned by `compute_prediction_error`.
    /// A high error reduces the transform's weight; a low error reinforces it.
    /// Maps to `predictive_loop.py::update_model`.
    pub fn update_model(&mut self, domain: &str, transform: &str, error: f64) {
        const ALPHA: f64 = 0.15; // EMA learning rate
        let weights = self.domain_weights.entry(domain.to_string()).or_default();
        let current = weights.entry(transform.to_string()).or_insert(0.5);
        // Error → negative signal; a perfect prediction (error=0) pushes toward 1.0
        let signal = (1.0 - error.clamp(0.0, 5.0) / 5.0).clamp(0.0, 1.0);
        *current = (1.0 - ALPHA) * (*current) + ALPHA * signal;
    }

    /// Observe a solve outcome, update EMA weights, and optionally publish
    /// a `surprise_high` event when the rolling domain average exceeds 2.0.
    ///
    /// Returns `(avg_surprise, surprised)`.
    pub fn observe_and_maybe_alert(
        &mut self,
        predicted_transform: &str,
        actual_transform: &str,
        actual_delta: f64,
        predicted_delta: f64,
        domain: &str,
    ) -> (f64, bool) {
        let err = self.observe_outcome(
            predicted_transform,
            actual_transform,
            actual_delta,
            predicted_delta,
            domain,
        );
        self.update_model(domain, actual_transform, err.surprise);
        let avg = self.get_avg_surprise(domain);
        let high = avg > SURPRISE_HIGH_THRESHOLD;
        if high {
            // Best-effort publish — ignore errors from uninitialized bus.
            let payload = serde_json::json!({ "domain": domain, "avg_surprise": avg });
            crate::event_bus::publish("surprise_high", payload);
        }
        (avg, high)
    }

    pub fn observe_outcome(
        &mut self,
        predicted_transform: &str,
        actual_transform: &str,
        actual_delta: f64,
        predicted_delta: f64,
        domain: &str,
    ) -> PredictionError {
        let counts = self.try_counts.entry(domain.to_string()).or_default();
        *counts.entry(actual_transform.to_string()).or_insert(0) += 1;

        let surprise = (predicted_delta - actual_delta).abs();
        let err = PredictionError {
            predicted_transform: predicted_transform.to_string(),
            actual_transform: actual_transform.to_string(),
            predicted_delta,
            actual_delta,
            surprise,
            domain: domain.to_string(),
            timestamp: 0.0,
        };

        if err.was_correct() {
            self.correct_predictions += 1;
        }
        self.total_predictions += 1;

        if self.history.len() >= 500 {
            self.history.pop_front();
        }
        self.history.push_back(err.clone());

        let surprises = self
            .domain_surprise
            .entry(domain.to_string())
            .or_insert_with(|| VecDeque::with_capacity(50));
        if surprises.len() >= 50 {
            surprises.pop_front();
        }
        surprises.push_back(surprise);

        err
    }

    pub fn get_avg_surprise(&self, domain: &str) -> f64 {
        if let Some(surprises) = self.domain_surprise.get(domain) {
            if surprises.is_empty() {
                return 0.0;
            }
            let sum: f64 = surprises.iter().sum();
            return sum / surprises.len() as f64;
        }
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_prediction_error_is_absolute_difference() {
        let eng = PredictiveEngine::new();
        assert!((eng.compute_prediction_error(3.0, 1.0) - 2.0).abs() < 1e-9);
        assert!((eng.compute_prediction_error(1.0, 3.0) - 2.0).abs() < 1e-9);
    }

    #[test]
    fn update_model_drives_weight_toward_signal_on_zero_error() {
        let mut eng = PredictiveEngine::new();
        eng.update_model("algebra", "add_zero", 0.0);
        let w = eng.domain_weights["algebra"]["add_zero"];
        assert!(w > 0.5, "zero-error update should boost weight; got {w}");
    }

    #[test]
    fn update_model_penalises_high_error() {
        let mut eng = PredictiveEngine::new();
        eng.update_model("algebra", "bad_transform", 5.0);
        let w = eng.domain_weights["algebra"]["bad_transform"];
        assert!(w < 0.5, "high-error update should lower weight; got {w}");
    }

    #[test]
    fn predict_next_state_returns_empty_for_unseen_domain() {
        let eng = PredictiveEngine::new();
        assert!(eng.predict_next_state("unknown_domain").is_empty());
    }

    #[test]
    fn predict_next_state_ranks_by_frequency_after_observations() {
        let mut eng = PredictiveEngine::new();
        for _ in 0..5 {
            eng.observe_outcome("add_zero", "add_zero", 1.0, 1.0, "algebra");
        }
        eng.observe_outcome("mul_one", "mul_one", 0.5, 0.5, "algebra");
        let ranked = eng.predict_next_state("algebra");
        assert!(!ranked.is_empty());
        assert_eq!(ranked[0].0, "add_zero", "most frequent should rank first");
    }

    #[test]
    fn observe_and_maybe_alert_returns_false_below_threshold() {
        let mut eng = PredictiveEngine::new();
        let (_avg, fired) =
            eng.observe_and_maybe_alert("add_zero", "add_zero", 0.1, 0.0, "algebra");
        assert!(!fired);
    }

    #[test]
    fn observe_and_maybe_alert_flags_high_surprise() {
        let mut eng = PredictiveEngine::new();
        for _ in 0..10 {
            eng.observe_and_maybe_alert("x", "y", 10.0, 0.0, "physics");
        }
        let (_avg, fired) = eng.observe_and_maybe_alert("x", "y", 10.0, 0.0, "physics");
        assert!(fired, "avg surprise >> 2.0 should have fired surprise_high");
    }
}
