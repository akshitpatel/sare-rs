//! Phase 2b: tiny residual MLP on top of the linear value head.
//!
//! Rationale: the linear head is fast and safe but can't capture
//! interactions between features (e.g. "deep AND lots of `*`"). A
//! 2-hidden-layer MLP trained against the **residual** of the linear
//! head — `y - w·x` — adds the nonlinearity without replacing the
//! linear baseline. If the MLP fails to generalise, we fall back to
//! pure linear at load time.
//!
//! Pure-Rust Adam trainer. No GPU dep: F=18, H=32, N~5k, so one
//! full-batch epoch is ≈3k multiplies — cheap on CPU, and training
//! takes milliseconds. Mac-GPU acceleration (Phase 3+) is overkill
//! at this scale and would just add a Metal/wgpu dep.

use anyhow::{Context, Result};
use sare_memory::Db;
use serde::{Deserialize, Serialize};

use crate::value_head::{extract_features, ValueHead, FEATURE_NAMES};

pub const MLP_VERSION: u32 = 1;
/// Must stay in sync with `FEATURE_NAMES.len()`. Compile-time assert.
const INPUT_DIM: usize = 18;
const _: () = assert!(INPUT_DIM == FEATURE_NAMES.len());

/// Two hidden layers of 32 units each. ReLU. Scalar output.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResidualMlp {
    pub model_version: u32,
    pub input_dim: usize,
    pub hidden1: usize,
    pub hidden2: usize,
    /// Per-feature mean, used to center inputs. Essential because
    /// raw node-count, energy etc. have wildly different scales.
    pub input_mean: Vec<f64>,
    /// Per-feature std-dev (min-clamped to 1.0) for normalisation.
    pub input_std: Vec<f64>,
    /// Residual mean, subtracted before training so the MLP only has
    /// to learn the zero-mean deviation.
    pub target_mean: f64,
    /// Layer 1 weights: `hidden1 × input_dim`, row-major.
    pub w1: Vec<f64>,
    pub b1: Vec<f64>,
    pub w2: Vec<f64>,
    pub b2: Vec<f64>,
    pub w3: Vec<f64>,
    /// Scalar output bias.
    pub b3: f64,
    pub training_size: usize,
    pub training_mae: f64,
    pub training_rmse: f64,
}

impl ResidualMlp {
    pub fn predict(&self, features: &[f64]) -> f64 {
        let x = self.normalise(features);
        let h1 = self.layer(&x, &self.w1, &self.b1, self.hidden1, self.input_dim, true);
        let h2 = self.layer(&h1, &self.w2, &self.b2, self.hidden2, self.hidden1, true);
        // Output layer: single scalar, no activation.
        let mut y = self.b3;
        for i in 0..self.hidden2 {
            y += self.w3[i] * h2[i];
        }
        y + self.target_mean
    }

    fn normalise(&self, features: &[f64]) -> Vec<f64> {
        debug_assert_eq!(features.len(), self.input_dim);
        (0..self.input_dim)
            .map(|i| (features[i] - self.input_mean[i]) / self.input_std[i])
            .collect()
    }

    fn layer(
        &self,
        input: &[f64],
        w: &[f64],
        b: &[f64],
        out_dim: usize,
        in_dim: usize,
        relu: bool,
    ) -> Vec<f64> {
        let mut out = vec![0.0; out_dim];
        for i in 0..out_dim {
            let mut s = b[i];
            for j in 0..in_dim {
                s += w[i * in_dim + j] * input[j];
            }
            out[i] = if relu && s < 0.0 { 0.0 } else { s };
        }
        out
    }

    pub fn save(&self, db: &Db, name: &str) -> Result<()> {
        let payload = serde_json::to_string(self).context("serialise residual mlp")?;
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
                let mlp: ResidualMlp = match serde_json::from_str(&payload) {
                    Ok(m) => m,
                    Err(_) => return Ok(None), // wrong shape (e.g. linear head row)
                };
                if mlp.model_version != MLP_VERSION || mlp.input_dim != INPUT_DIM {
                    return Ok(None);
                }
                Ok(Some(mlp))
            }
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }
}

#[derive(Debug, Clone)]
pub struct MlpTrainerConfig {
    pub episode_limit: i64,
    pub hidden1: usize,
    pub hidden2: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub weight_decay: f64,
    pub seed: u64,
    /// Fraction reserved for validation. We stop training when val
    /// loss rises for two consecutive epochs.
    pub val_fraction: f64,
}

impl Default for MlpTrainerConfig {
    fn default() -> Self {
        Self {
            episode_limit: 5000,
            hidden1: 32,
            hidden2: 32,
            epochs: 40,
            batch_size: 64,
            learning_rate: 1e-3,
            weight_decay: 1e-4,
            seed: 0xC0FFEE,
            val_fraction: 0.15,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct MlpTrainReport {
    pub samples_used: usize,
    pub val_size: usize,
    pub epochs_run: usize,
    pub train_rmse: f64,
    pub val_rmse: f64,
    pub train_mae_steps: f64,
    pub linear_baseline_rmse: f64,
}

/// Train the residual MLP. Requires a linear head to already exist
/// in the DB under name="default" — we learn the residual on top.
pub fn train_residual_mlp(
    db: &Db,
    linear: &ValueHead,
    config: &MlpTrainerConfig,
) -> Result<(ResidualMlp, MlpTrainReport)> {
    use sare_core::energy::EnergyEvaluator;
    use sare_core::parse;
    use sare_memory::EpisodesRepo;

    let evaluator = EnergyEvaluator::default();
    let episodes = EpisodesRepo::new(db).recent_successes(config.episode_limit)?;

    let mut x_rows: Vec<Vec<f64>> = Vec::new();
    let mut y_log: Vec<f64> = Vec::new();
    for ep in episodes {
        let g = match parse(&ep.problem) {
            Ok(g) => g,
            Err(_) => continue,
        };
        let energy = evaluator.compute(&g);
        x_rows.push(extract_features(&g, &energy));
        y_log.push((1.0 + ep.transforms.len() as f64).ln());
    }
    let n = x_rows.len();
    if n < 32 {
        anyhow::bail!("need ≥32 samples to fit an MLP (got {n})");
    }

    // ── Compute per-feature mean/std for normalisation ──
    let mut mean = vec![0.0; INPUT_DIM];
    for row in &x_rows {
        for (j, v) in row.iter().enumerate() {
            mean[j] += v;
        }
    }
    for v in &mut mean {
        *v /= n as f64;
    }
    let mut std = vec![0.0; INPUT_DIM];
    for row in &x_rows {
        for (j, v) in row.iter().enumerate() {
            let d = v - mean[j];
            std[j] += d * d;
        }
    }
    for v in &mut std {
        *v = (*v / n as f64).sqrt().max(1.0); // clamp to avoid div-by-zero
    }

    // ── Compute linear-head residuals = y_log − linear.dot(raw x) ──
    let mut residuals: Vec<f64> = Vec::with_capacity(n);
    let mut baseline_ss = 0.0;
    for (row, &y) in x_rows.iter().zip(y_log.iter()) {
        let pred = linear_dot_raw(linear, row);
        let r = y - pred;
        residuals.push(r);
        baseline_ss += r * r;
    }
    let linear_baseline_rmse = (baseline_ss / n as f64).sqrt();
    let target_mean = residuals.iter().sum::<f64>() / n as f64;

    // Normalise inputs; targets: zero-mean residuals.
    let mut x_norm: Vec<Vec<f64>> = x_rows
        .iter()
        .map(|row| {
            (0..INPUT_DIM)
                .map(|j| (row[j] - mean[j]) / std[j])
                .collect()
        })
        .collect();
    let mut y_target: Vec<f64> = residuals.iter().map(|r| r - target_mean).collect();

    // ── Deterministic shuffle + train/val split ──
    let mut rng = XorShift::new(config.seed);
    shuffle_inplace(&mut x_norm, &mut y_target, &mut rng);
    let val_n = ((n as f64) * config.val_fraction).round() as usize;
    let val_n = val_n.clamp(1, n - 4);
    let train_n = n - val_n;
    let (x_tr, x_val) = x_norm.split_at(train_n);
    let (y_tr, y_val) = y_target.split_at(train_n);

    // ── Initialise weights (He-style for ReLU) ──
    let h1 = config.hidden1;
    let h2 = config.hidden2;
    let mut w1 = he_init(h1, INPUT_DIM, &mut rng);
    let mut b1 = vec![0.0; h1];
    let mut w2 = he_init(h2, h1, &mut rng);
    let mut b2 = vec![0.0; h2];
    let mut w3 = he_init(1, h2, &mut rng);
    let mut b3 = 0.0;

    // Adam state
    let mut adam = AdamState::new(&[w1.len(), b1.len(), w2.len(), b2.len(), w3.len(), 1]);

    let mut best_val = f64::INFINITY;
    let mut best_snapshot = (
        w1.clone(),
        b1.clone(),
        w2.clone(),
        b2.clone(),
        w3.clone(),
        b3,
    );
    let mut epochs_run = 0;
    let mut stagnation = 0;

    for epoch in 0..config.epochs {
        epochs_run = epoch + 1;
        // Shuffle training indices each epoch.
        let mut idx: Vec<usize> = (0..train_n).collect();
        for i in (1..train_n).rev() {
            let j = (rng.next_u64() as usize) % (i + 1);
            idx.swap(i, j);
        }
        for chunk in idx.chunks(config.batch_size) {
            // Accumulate gradients over the mini-batch.
            let mut gw1 = vec![0.0; w1.len()];
            let mut gb1 = vec![0.0; b1.len()];
            let mut gw2 = vec![0.0; w2.len()];
            let mut gb2 = vec![0.0; b2.len()];
            let mut gw3 = vec![0.0; w3.len()];
            let mut gb3 = 0.0;
            let bsz = chunk.len() as f64;
            for &i in chunk {
                let x = &x_tr[i];
                let y = y_tr[i];
                // Forward
                let (z1, a1) = linear_relu(&w1, &b1, x, h1, INPUT_DIM);
                let (z2, a2) = linear_relu(&w2, &b2, &a1, h2, h1);
                let mut y_hat = b3;
                for k in 0..h2 {
                    y_hat += w3[k] * a2[k];
                }
                let err = y_hat - y; // dL/dy_hat  (MSE / 2)
                                     // Backprop
                gb3 += err;
                for k in 0..h2 {
                    gw3[k] += err * a2[k];
                }
                // da2 = err * w3
                let mut da2 = vec![0.0; h2];
                for k in 0..h2 {
                    da2[k] = err * w3[k];
                }
                // dz2 = da2 * relu'(z2)
                let mut dz2 = vec![0.0; h2];
                for k in 0..h2 {
                    dz2[k] = if z2[k] > 0.0 { da2[k] } else { 0.0 };
                }
                for k in 0..h2 {
                    gb2[k] += dz2[k];
                    for j in 0..h1 {
                        gw2[k * h1 + j] += dz2[k] * a1[j];
                    }
                }
                let mut da1 = vec![0.0; h1];
                for j in 0..h1 {
                    let mut s = 0.0;
                    for k in 0..h2 {
                        s += w2[k * h1 + j] * dz2[k];
                    }
                    da1[j] = s;
                }
                let mut dz1 = vec![0.0; h1];
                for j in 0..h1 {
                    dz1[j] = if z1[j] > 0.0 { da1[j] } else { 0.0 };
                }
                for j in 0..h1 {
                    gb1[j] += dz1[j];
                    for k in 0..INPUT_DIM {
                        gw1[j * INPUT_DIM + k] += dz1[j] * x[k];
                    }
                }
            }
            // Mean gradients, plus weight decay on weight matrices.
            for v in &mut gw1 {
                *v /= bsz;
            }
            for v in &mut gb1 {
                *v /= bsz;
            }
            for v in &mut gw2 {
                *v /= bsz;
            }
            for v in &mut gb2 {
                *v /= bsz;
            }
            for v in &mut gw3 {
                *v /= bsz;
            }
            gb3 /= bsz;
            for (g, w) in gw1.iter_mut().zip(w1.iter()) {
                *g += config.weight_decay * w;
            }
            for (g, w) in gw2.iter_mut().zip(w2.iter()) {
                *g += config.weight_decay * w;
            }
            for (g, w) in gw3.iter_mut().zip(w3.iter()) {
                *g += config.weight_decay * w;
            }

            adam.step(0, config.learning_rate, &mut w1, &gw1);
            adam.step(1, config.learning_rate, &mut b1, &gb1);
            adam.step(2, config.learning_rate, &mut w2, &gw2);
            adam.step(3, config.learning_rate, &mut b2, &gb2);
            adam.step(4, config.learning_rate, &mut w3, &gw3);
            adam.step_scalar(5, config.learning_rate, &mut b3, gb3);
        }
        // Evaluate on val set.
        let val_rmse = eval_rmse(&w1, &b1, &w2, &b2, &w3, b3, x_val, y_val, h1, h2, INPUT_DIM);
        if val_rmse < best_val - 1e-6 {
            best_val = val_rmse;
            best_snapshot = (
                w1.clone(),
                b1.clone(),
                w2.clone(),
                b2.clone(),
                w3.clone(),
                b3,
            );
            stagnation = 0;
        } else {
            stagnation += 1;
            if stagnation >= 3 {
                break; // early stop
            }
        }
    }
    // Restore best snapshot.
    let (w1, b1, w2, b2, w3, b3) = best_snapshot;

    // Final metrics on full training split in ORIGINAL log-space,
    // then also convert MAE back to step-count units for display.
    let train_rmse = eval_rmse(&w1, &b1, &w2, &b2, &w3, b3, x_tr, y_tr, h1, h2, INPUT_DIM);

    // MAE in steps: reconstruct full prediction = linear + mlp + target_mean.
    let mut mae = 0.0;
    let mut count = 0usize;
    for (row, &y) in x_rows.iter().zip(y_log.iter()) {
        let x_n: Vec<f64> = (0..INPUT_DIM)
            .map(|j| (row[j] - mean[j]) / std[j])
            .collect();
        let lin = linear_dot_raw(linear, row);
        let (_, a1) = linear_relu(&w1, &b1, &x_n, h1, INPUT_DIM);
        let (_, a2) = linear_relu(&w2, &b2, &a1, h2, h1);
        let mut mlp_out = b3;
        for k in 0..h2 {
            mlp_out += w3[k] * a2[k];
        }
        let pred_log = lin + mlp_out + target_mean;
        let pred_steps = (pred_log.exp() - 1.0).max(0.0);
        let true_steps = (y.exp() - 1.0).max(0.0);
        mae += (pred_steps - true_steps).abs();
        count += 1;
    }
    let mae = mae / count.max(1) as f64;

    let mlp = ResidualMlp {
        model_version: MLP_VERSION,
        input_dim: INPUT_DIM,
        hidden1: h1,
        hidden2: h2,
        input_mean: mean,
        input_std: std,
        target_mean,
        w1,
        b1,
        w2,
        b2,
        w3,
        b3,
        training_size: train_n,
        training_mae: mae,
        training_rmse: train_rmse,
    };
    let report = MlpTrainReport {
        samples_used: train_n,
        val_size: val_n,
        epochs_run,
        train_rmse,
        val_rmse: best_val,
        train_mae_steps: mae,
        linear_baseline_rmse,
    };
    Ok((mlp, report))
}

// ── helpers ────────────────────────────────────────────────────────────

fn linear_dot_raw(head: &ValueHead, row: &[f64]) -> f64 {
    let mut acc = head.weights[head.weights.len() - 1]; // bias
    for (i, x) in row.iter().enumerate() {
        acc += head.weights[i] * x;
    }
    acc
}

/// Returns `(pre_activation, post_activation)`.
fn linear_relu(
    w: &[f64],
    b: &[f64],
    input: &[f64],
    out_dim: usize,
    in_dim: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut z = vec![0.0; out_dim];
    let mut a = vec![0.0; out_dim];
    for i in 0..out_dim {
        let mut s = b[i];
        for j in 0..in_dim {
            s += w[i * in_dim + j] * input[j];
        }
        z[i] = s;
        a[i] = s.max(0.0);
    }
    (z, a)
}

#[allow(clippy::too_many_arguments)]
fn eval_rmse(
    w1: &[f64],
    b1: &[f64],
    w2: &[f64],
    b2: &[f64],
    w3: &[f64],
    b3: f64,
    xs: &[Vec<f64>],
    ys: &[f64],
    h1: usize,
    h2: usize,
    in_dim: usize,
) -> f64 {
    if xs.is_empty() {
        return 0.0;
    }
    let mut ss = 0.0;
    for (x, &y) in xs.iter().zip(ys.iter()) {
        let (_, a1) = linear_relu(w1, b1, x, h1, in_dim);
        let (_, a2) = linear_relu(w2, b2, &a1, h2, h1);
        let mut y_hat = b3;
        for k in 0..h2 {
            y_hat += w3[k] * a2[k];
        }
        let e = y_hat - y;
        ss += e * e;
    }
    (ss / xs.len() as f64).sqrt()
}

fn he_init(out_dim: usize, in_dim: usize, rng: &mut XorShift) -> Vec<f64> {
    let scale = (2.0 / in_dim as f64).sqrt();
    (0..out_dim * in_dim)
        .map(|_| rng.next_gaussian() * scale)
        .collect()
}

fn shuffle_inplace(xs: &mut [Vec<f64>], ys: &mut [f64], rng: &mut XorShift) {
    for i in (1..xs.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        xs.swap(i, j);
        ys.swap(i, j);
    }
}

// Deterministic xorshift64 PRNG (avoid bringing in `rand` for this).
struct XorShift {
    state: u64,
}

impl XorShift {
    fn new(seed: u64) -> Self {
        Self { state: seed.max(1) }
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Box–Muller for a standard normal.
    fn next_gaussian(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ── Adam optimiser, shared across all parameter tensors ──
struct AdamState {
    m: Vec<Vec<f64>>,
    v: Vec<Vec<f64>>,
    /// Per-parameter-group step count so bias correction is correct
    /// even if the caller skips some groups.
    t: Vec<u64>,
    beta1: f64,
    beta2: f64,
    eps: f64,
}

impl AdamState {
    fn new(sizes: &[usize]) -> Self {
        Self {
            m: sizes.iter().map(|&s| vec![0.0; s]).collect(),
            v: sizes.iter().map(|&s| vec![0.0; s]).collect(),
            t: vec![0; sizes.len()],
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
    fn step(&mut self, idx: usize, lr: f64, param: &mut [f64], grad: &[f64]) {
        self.t[idx] += 1;
        let t = self.t[idx] as f64;
        let bc1 = 1.0 - self.beta1.powf(t);
        let bc2 = 1.0 - self.beta2.powf(t);
        for i in 0..param.len() {
            self.m[idx][i] = self.beta1 * self.m[idx][i] + (1.0 - self.beta1) * grad[i];
            self.v[idx][i] = self.beta2 * self.v[idx][i] + (1.0 - self.beta2) * grad[i] * grad[i];
            let m_hat = self.m[idx][i] / bc1;
            let v_hat = self.v[idx][i] / bc2;
            param[i] -= lr * m_hat / (v_hat.sqrt() + self.eps);
        }
    }
    fn step_scalar(&mut self, idx: usize, lr: f64, param: &mut f64, grad: f64) {
        let mut p = [*param];
        self.step(idx, lr, &mut p, &[grad]);
        *param = p[0];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::value_head::{train_value_head, ValueHeadTrainerConfig};
    use sare_memory::Episode;

    fn seed_episodes(db: &Db) {
        let er = sare_memory::EpisodesRepo::new(db);
        // Pattern: each extra nesting adds one step. Also vary operators
        // so the MLP has something non-linear to discover: when the
        // expression has both `*` AND depth ≥ 3, it takes one extra
        // step (a deliberate interaction only the MLP can capture).
        let batch = [
            ("x + 0", 1),
            ("y + 0", 1),
            ("(x + 0) + 0", 2),
            ("(y + 0) + 0", 2),
            ("((x + 0) + 0) + 0", 3),
            ("((y + 0) + 0) + 0", 3),
            ("(x * 1)", 1),
            ("(y * 1)", 1),
            ("((x * 1) * 1) + 0", 3),
            ("((y * 1) * 1) + 0", 3),
            ("((x * 1) * 1) * 1", 4), // interaction: * AND depth≥3 ⇒ +1
            ("((y * 1) * 1) * 1", 4),
            ("(((x * 1) * 1) * 1) + 0", 5),
            ("(((y * 1) * 1) * 1) + 0", 5),
        ];
        for _ in 0..8 {
            for (expr, steps) in batch.iter() {
                let mut ep = Episode::new("algebra", *expr, true);
                ep.transforms = vec!["T".into(); *steps];
                ep.steps = *steps as u32;
                er.insert(&ep).unwrap();
            }
        }
    }

    #[test]
    fn mlp_reduces_training_rmse_vs_linear_baseline() {
        let db = Db::open_in_memory().unwrap();
        seed_episodes(&db);
        let (linear, _) = train_value_head(&db, &ValueHeadTrainerConfig::default()).unwrap();
        let cfg = MlpTrainerConfig {
            epochs: 150,
            batch_size: 16,
            learning_rate: 3e-3,
            ..Default::default()
        };
        let (_mlp, report) = train_residual_mlp(&db, &linear, &cfg).unwrap();
        assert!(
            report.train_rmse < report.linear_baseline_rmse,
            "MLP must beat linear baseline on train: mlp={:.4} baseline={:.4}",
            report.train_rmse,
            report.linear_baseline_rmse
        );
    }

    #[test]
    fn persistence_round_trip() {
        let db = Db::open_in_memory().unwrap();
        seed_episodes(&db);
        let (linear, _) = train_value_head(&db, &ValueHeadTrainerConfig::default()).unwrap();
        let (mlp, _) = train_residual_mlp(&db, &linear, &MlpTrainerConfig::default()).unwrap();
        mlp.save(&db, "residual_mlp").unwrap();
        let loaded = ResidualMlp::load(&db, "residual_mlp").unwrap().unwrap();
        // Predictions must be bit-identical after load.
        let feats = vec![1.0; INPUT_DIM];
        assert!((mlp.predict(&feats) - loaded.predict(&feats)).abs() < 1e-12);
    }

    #[test]
    fn missing_mlp_is_none() {
        let db = Db::open_in_memory().unwrap();
        assert!(ResidualMlp::load(&db, "residual_mlp").unwrap().is_none());
    }

    #[test]
    fn corrupt_row_is_ignored_at_load() {
        let db = Db::open_in_memory().unwrap();
        // Insert a linear-head-shaped row under the MLP name — must
        // deserialise to None, not panic, not be treated as an MLP.
        db.conn()
            .execute(
                "INSERT INTO value_heads(name, payload_json) VALUES(?1, ?2)",
                rusqlite::params!["residual_mlp", r#"{"hello":"world"}"#],
            )
            .unwrap();
        assert!(ResidualMlp::load(&db, "residual_mlp").unwrap().is_none());
    }
}
