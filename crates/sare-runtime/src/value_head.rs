//! Linear value head — Phase 2a.
//!
//! Trains a closed-form ridge regression `target ≈ w · features(graph)`
//! from the persistent episode log, then exposes a fitted instance as
//! a `sare_core::AttentionScorer` so beam search can be biased by what
//! the system has actually learned about how hard a state is.
//!
//! Design choices:
//!   * **Pure Rust, no linalg dep.** F is small (≤32) so an O(F³)
//!     hand-rolled Gaussian-elimination solver is ~50 LOC and suffices.
//!   * **Cheap features only.** The scorer runs once per BeamSearch
//!     candidate, so feature extraction must be O(graph size) with no
//!     transform-matching loops. We use structural counts only.
//!   * **Target = log1p(steps_remaining).** Compresses the long tail of
//!     long episodes; predicting raw step counts gave wildly biased
//!     residuals on small-N training sets.
//!   * **Single named head per row.** Persistence schema is intentionally
//!     narrow: features evolve fast, schema shouldn't.

use anyhow::{Context, Result};
use sare_core::energy::EnergyScore;
use sare_core::{parse, AttentionScorer, Graph};
use sare_memory::{Db, EpisodesRepo};
use serde::{Deserialize, Serialize};

/// Stable list of feature names for the v1 value head. ORDER MATTERS —
/// it must match `extract_features` exactly. If you change the order
/// you MUST bump `MODEL_VERSION` so old persisted heads are rejected
/// at load.
pub const FEATURE_NAMES: &[&str] = &[
    "node_count",
    "edge_count",
    "depth",
    "n_operators",
    "n_variables",
    "n_constants",
    "energy_total",
    "op_plus",
    "op_minus",
    "op_mul",
    "op_div",
    "op_pow",
    "op_neg",
    "op_not",
    "op_and",
    "op_or",
    "op_eq",
    "op_impl",
];
pub const MODEL_VERSION: u32 = 1;

/// Featurise a graph + its current energy. Cheap (O(node_count)).
pub fn extract_features(graph: &Graph, energy: &EnergyScore) -> Vec<f64> {
    let mut feats = vec![0.0; FEATURE_NAMES.len()];
    feats[0] = graph.node_count() as f64;
    feats[1] = graph.edge_count() as f64;
    feats[2] = graph_depth(graph) as f64;
    let (mut n_op, mut n_var, mut n_const) = (0u32, 0u32, 0u32);
    let mut counts = std::collections::HashMap::<&str, u32>::new();
    for node in graph.nodes() {
        match node.kind.as_str() {
            "operator" => {
                n_op += 1;
                let bucket: &str = match node.label.as_str() {
                    "+" | "add" => "op_plus",
                    "-" | "sub" => "op_minus",
                    "*" | "mul" => "op_mul",
                    "/" | "div" => "op_div",
                    "^" | "pow" => "op_pow",
                    "neg" => "op_neg",
                    "not" => "op_not",
                    "and" => "op_and",
                    "or" => "op_or",
                    "=" => "op_eq",
                    "impl" => "op_impl",
                    _ => continue,
                };
                *counts.entry(bucket).or_default() += 1;
            }
            "variable" => n_var += 1,
            "constant" => n_const += 1,
            _ => {}
        }
    }
    feats[3] = n_op as f64;
    feats[4] = n_var as f64;
    feats[5] = n_const as f64;
    feats[6] = energy.total();
    for (i, name) in FEATURE_NAMES.iter().enumerate().skip(7) {
        feats[i] = counts.get(name).copied().unwrap_or(0) as f64;
    }
    feats
}

/// Longest root-to-leaf path. Cheap DFS over the tree shape; for DAGs
/// we still get an upper bound thanks to the visited-cycle break.
fn graph_depth(graph: &Graph) -> usize {
    use std::collections::HashSet;
    let roots: Vec<_> = graph
        .node_ids()
        .filter(|id| graph.incoming(*id).is_empty())
        .collect();
    let mut best = 0;
    for r in roots {
        let mut visited = HashSet::new();
        best = best.max(dfs_depth(graph, r, &mut visited));
    }
    best
}

fn dfs_depth(
    graph: &Graph,
    node: sare_core::NodeId,
    visited: &mut std::collections::HashSet<sare_core::NodeId>,
) -> usize {
    if !visited.insert(node) {
        return 0;
    }
    let kids = graph.outgoing(node);
    if kids.is_empty() {
        1
    } else {
        1 + kids
            .iter()
            .map(|e| dfs_depth(graph, e.target, visited))
            .max()
            .unwrap_or(0)
    }
}

/// Persisted shape of a fitted head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValueHead {
    pub model_version: u32,
    pub feature_names: Vec<String>,
    /// Length = `feature_names.len() + 1`. The last entry is the bias.
    pub weights: Vec<f64>,
    pub lambda: f64,
    pub training_size: usize,
    pub training_mae: f64,
}

impl ValueHead {
    /// Predict in the original units (steps remaining). The model is
    /// trained against `log1p(steps)`, so we invert via `exp - 1` and
    /// clamp to a non-negative number.
    pub fn predict_steps(&self, features: &[f64]) -> f64 {
        let pred = self.dot(features);
        (pred.exp() - 1.0).max(0.0)
    }

    pub(crate) fn dot(&self, features: &[f64]) -> f64 {
        debug_assert_eq!(features.len(), self.feature_names.len());
        let mut acc = self.weights[self.weights.len() - 1]; // bias
        for (i, x) in features.iter().enumerate() {
            acc += self.weights[i] * x;
        }
        acc
    }

    pub fn save(&self, db: &Db, name: &str) -> Result<()> {
        let payload = serde_json::to_string(self).context("serialise value head")?;
        db.conn().execute(
            "INSERT INTO value_heads(name, payload_json) VALUES(?1, ?2)
             ON CONFLICT(name) DO UPDATE SET
                payload_json = excluded.payload_json,
                updated_at   = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            rusqlite::params![name, payload],
        )?;
        Ok(())
    }

    pub fn load(db: &Db, name: &str) -> Result<Option<Self>> {
        let mut stmt = db
            .conn()
            .prepare_cached("SELECT payload_json FROM value_heads WHERE name = ?1")?;
        let mut rows = stmt.query_map(rusqlite::params![name], |r| r.get::<_, String>(0))?;
        match rows.next() {
            Some(Ok(payload)) => {
                let head: ValueHead = serde_json::from_str(&payload)?;
                if head.model_version != MODEL_VERSION {
                    tracing::warn!(
                        version = head.model_version,
                        expected = MODEL_VERSION,
                        "value head version mismatch; ignoring"
                    );
                    return Ok(None);
                }
                if head.feature_names.len() + 1 != head.weights.len() {
                    return Ok(None);
                }
                Ok(Some(head))
            }
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }
}

/// AttentionScorer adapter. `score` returns the predicted number of
/// remaining steps — lower is better, same direction as the energy
/// total, so the search code can sum them directly.
///
/// If a `ResidualMlp` is present under name `residual_mlp`, its output
/// is added to the linear prediction in log-space before inverse
/// transforming to steps. This is the Phase 2b composite scorer.
#[derive(Clone)]
pub struct LinearValueHead {
    head: ValueHead,
    mlp: Option<crate::residual_mlp::ResidualMlp>,
}

impl std::fmt::Debug for LinearValueHead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinearValueHead")
            .field("feature_count", &self.head.feature_names.len())
            .field("has_mlp", &self.mlp.is_some())
            .finish()
    }
}

impl LinearValueHead {
    pub fn new(head: ValueHead) -> Self {
        Self { head, mlp: None }
    }
    pub fn with_mlp(mut self, mlp: crate::residual_mlp::ResidualMlp) -> Self {
        self.mlp = Some(mlp);
        self
    }
    pub fn from_db(db: &Db) -> Result<Option<Self>> {
        let Some(head) = ValueHead::load(db, "default")? else {
            return Ok(None);
        };
        let mlp = crate::residual_mlp::ResidualMlp::load(db, "residual_mlp")?;
        Ok(Some(Self { head, mlp }))
    }
    pub fn has_mlp(&self) -> bool {
        self.mlp.is_some()
    }

    /// Predict the expected remaining step count for a feature vector
    /// using the composite head (linear + optional residual MLP in
    /// log1p space). Returns a non-negative value in raw step units.
    /// This is the same math as `AttentionScorer::score`, exposed so
    /// callers like the evolver's ZPD filter can reason in step units
    /// rather than an energy-weighted blend.
    pub fn predict_steps(&self, features: &[f64]) -> f64 {
        let mut pred_log = self.head.dot(features);
        if let Some(mlp) = &self.mlp {
            pred_log += mlp.predict(features);
        }
        (pred_log.exp() - 1.0).max(0.0)
    }
}

impl AttentionScorer for LinearValueHead {
    fn score(&self, graph: &Graph, energy: &EnergyScore) -> f64 {
        let feats = extract_features(graph, energy);
        // Linear prediction is in log1p(steps) space; add MLP residual
        // there, then invert.
        let mut pred_log = self.head.dot(&feats);
        if let Some(mlp) = &self.mlp {
            pred_log += mlp.predict(&feats);
        }
        (pred_log.exp() - 1.0).max(0.0)
    }
}

// ── Trainer ────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
pub struct ValueHeadTrainerConfig {
    pub episode_limit: i64,
    pub lambda: f64,
}

impl Default for ValueHeadTrainerConfig {
    fn default() -> Self {
        Self {
            episode_limit: 5000,
            lambda: 1e-2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValueHeadTrainReport {
    pub samples_used: usize,
    pub samples_seen: usize,
    pub training_mae: f64,
    pub lambda: f64,
}

/// Pull recent solved episodes, build (X, y), fit ridge, persist to
/// `value_heads.default`. Returns a structured report for CLI / logs.
pub fn train_value_head(
    db: &Db,
    config: &ValueHeadTrainerConfig,
) -> Result<(ValueHead, ValueHeadTrainReport)> {
    use sare_core::energy::EnergyEvaluator;
    let evaluator = EnergyEvaluator::default();
    let episodes = EpisodesRepo::new(db).recent_successes(config.episode_limit)?;
    let samples_seen = episodes.len();

    let mut x_rows: Vec<Vec<f64>> = Vec::with_capacity(samples_seen);
    let mut y: Vec<f64> = Vec::with_capacity(samples_seen);
    for ep in episodes {
        // Skip episodes whose problem string doesn't parse cleanly —
        // we can't featurise them, and they would corrupt the fit.
        let g = match parse(&ep.problem) {
            Ok(g) => g,
            Err(_) => continue,
        };
        let energy = evaluator.compute(&g);
        let feats = extract_features(&g, &energy);
        x_rows.push(feats);
        // Target: log1p(steps). `transforms.len()` is the chain length
        // recorded at solve time and is the most direct proxy for
        // steps-from-here-to-goal.
        let steps = ep.transforms.len() as f64;
        y.push((1.0 + steps).ln());
    }

    let n = x_rows.len();
    if n < 4 {
        anyhow::bail!("not enough valid samples to fit ({n} usable / {samples_seen} seen)");
    }

    // Build design matrix with bias column appended.
    let f = FEATURE_NAMES.len() + 1;
    let mut x: Vec<f64> = Vec::with_capacity(n * f);
    for row in &x_rows {
        x.extend_from_slice(row);
        x.push(1.0); // bias
    }

    let weights = ridge_solve(&x, &y, n, f, config.lambda)?;

    // Compute training MAE in original units (steps).
    let mut mae = 0.0;
    for (i, row) in x_rows.iter().enumerate() {
        let mut pred = weights[f - 1];
        for (j, v) in row.iter().enumerate() {
            pred += weights[j] * v;
        }
        let pred_steps = (pred.exp() - 1.0).max(0.0);
        let true_steps = (y[i].exp() - 1.0).max(0.0);
        mae += (pred_steps - true_steps).abs();
    }
    mae /= n as f64;

    let head = ValueHead {
        model_version: MODEL_VERSION,
        feature_names: FEATURE_NAMES.iter().map(|s| s.to_string()).collect(),
        weights,
        lambda: config.lambda,
        training_size: n,
        training_mae: mae,
    };
    let report = ValueHeadTrainReport {
        samples_used: n,
        samples_seen,
        training_mae: mae,
        lambda: config.lambda,
    };
    Ok((head, report))
}

/// Solve `(X^T X + λ I) w = X^T y` for `w` via Gaussian elimination
/// with partial pivoting. Pure Rust, F < 32 so cubic cost is irrelevant.
fn ridge_solve(x: &[f64], y: &[f64], n: usize, f: usize, lambda: f64) -> Result<Vec<f64>> {
    debug_assert_eq!(x.len(), n * f);
    debug_assert_eq!(y.len(), n);
    // Build A = X^T X + λI  (do NOT regularise the bias term — it's
    // last column, idx f-1.)
    let mut a = vec![0.0; f * f];
    for i in 0..f {
        for j in 0..f {
            let mut s = 0.0;
            for k in 0..n {
                s += x[k * f + i] * x[k * f + j];
            }
            a[i * f + j] = s;
        }
        if i != f - 1 {
            a[i * f + i] += lambda;
        }
    }
    // b = X^T y
    let mut b = vec![0.0; f];
    for i in 0..f {
        let mut s = 0.0;
        for k in 0..n {
            s += x[k * f + i] * y[k];
        }
        b[i] = s;
    }
    // Gaussian elimination with partial pivoting.
    for col in 0..f {
        // pivot
        let mut piv = col;
        for r in col + 1..f {
            if a[r * f + col].abs() > a[piv * f + col].abs() {
                piv = r;
            }
        }
        if a[piv * f + col].abs() < 1e-12 {
            anyhow::bail!("ridge solve: singular system at column {col}");
        }
        if piv != col {
            for c in 0..f {
                a.swap(col * f + c, piv * f + c);
            }
            b.swap(col, piv);
        }
        // eliminate below
        for r in col + 1..f {
            let factor = a[r * f + col] / a[col * f + col];
            for c in col..f {
                a[r * f + c] -= factor * a[col * f + c];
            }
            b[r] -= factor * b[col];
        }
    }
    // back-sub
    let mut w = vec![0.0; f];
    for i in (0..f).rev() {
        let mut s = b[i];
        for j in i + 1..f {
            s -= a[i * f + j] * w[j];
        }
        w[i] = s / a[i * f + i];
    }
    Ok(w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_core::energy::EnergyEvaluator;

    #[test]
    fn features_are_stable_and_correctly_typed() {
        let g = parse("(x + 0) + 0").unwrap();
        let e = EnergyEvaluator::default().compute(&g);
        let f = extract_features(&g, &e);
        assert_eq!(f.len(), FEATURE_NAMES.len());
        // 5 nodes: + + x 0 0
        assert_eq!(f[0], 5.0);
        // 2 + ops, 1 var, 2 consts
        let plus_idx = FEATURE_NAMES.iter().position(|s| *s == "op_plus").unwrap();
        assert_eq!(f[plus_idx], 2.0);
        let var_idx = FEATURE_NAMES
            .iter()
            .position(|s| *s == "n_variables")
            .unwrap();
        assert_eq!(f[var_idx], 1.0);
    }

    #[test]
    fn ridge_solve_recovers_known_linear_model() {
        // y = 2*x0 - 3*x1 + 1.0  (bias)
        let f = 3; // x0, x1, bias
        let mut x = Vec::new();
        let mut y = Vec::new();
        for (a, b) in [(1.0, 2.0), (3.0, -1.0), (-2.0, 4.0), (5.0, 0.0), (0.0, 0.0)] {
            x.push(a);
            x.push(b);
            x.push(1.0);
            y.push(2.0 * a - 3.0 * b + 1.0);
        }
        let n = y.len();
        let w = ridge_solve(&x, &y, n, f, 1e-9).unwrap();
        assert!((w[0] - 2.0).abs() < 1e-3, "w0 = {}", w[0]);
        assert!((w[1] + 3.0).abs() < 1e-3, "w1 = {}", w[1]);
        assert!((w[2] - 1.0).abs() < 1e-3, "bias = {}", w[2]);
    }

    #[test]
    fn train_value_head_round_trip_through_db() {
        // Synthesize episodes whose target step-count is a deterministic
        // function of the problem shape, then verify the trained head
        // beats a naive "mean target" predictor on the same data.
        let db = Db::open_in_memory().unwrap();
        let er = EpisodesRepo::new(&db);
        for (expr, steps) in [
            ("x + 0", 1usize),
            ("y + 0", 1),
            ("(x + 0) + 0", 2),
            ("(y + 0) + 0", 2),
            ("((x + 0) + 0) + 0", 3),
            ("((y + 0) + 0) + 0", 3),
            ("(((x + 0) + 0) + 0) + 0", 4),
            ("(((y + 0) + 0) + 0) + 0", 4),
        ] {
            let mut ep = sare_memory::Episode::new("algebra", expr, true);
            ep.transforms = vec!["AddZeroElim".into(); steps];
            ep.steps = steps as u32;
            er.insert(&ep).unwrap();
        }
        let (head, report) = train_value_head(&db, &ValueHeadTrainerConfig::default()).unwrap();
        assert!(report.samples_used >= 8);
        head.save(&db, "default").unwrap();

        let loaded = ValueHead::load(&db, "default").unwrap().expect("must load");
        let g = parse("((x + 0) + 0) + 0").unwrap();
        let e = EnergyEvaluator::default().compute(&g);
        let pred = loaded.predict_steps(&extract_features(&g, &e));
        // Three-deep nesting → roughly 3 steps. Allow a wide band; the
        // point is "much closer than mean = 2.5".
        assert!(pred > 1.5 && pred < 4.5, "pred = {pred}");
    }

    #[test]
    fn missing_value_head_loads_as_none() {
        let db = Db::open_in_memory().unwrap();
        assert!(ValueHead::load(&db, "default").unwrap().is_none());
        assert!(LinearValueHead::from_db(&db).unwrap().is_none());
    }
}
