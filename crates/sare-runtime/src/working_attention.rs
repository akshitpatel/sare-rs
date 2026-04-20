use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::sync::Arc;

use sare_core::energy::EnergyScore;
use sare_core::{AttentionScorer, Graph};
use sare_memory::{Db, EpisodesRepo, LearningRepo};

use crate::working_memory::{WorkingMemoryKind, WorkingMemorySnapshot};

pub const WORKING_ATTENTION_FEATURE_NAMES: &[&str] = &[
    "graph_token_count",
    "focus_overlap",
    "top_item_overlap",
    "mean_item_overlap",
    "domain_salience",
    "active_beliefs",
    "active_hypotheses",
    "active_contradictions",
    "active_causal_links",
    "semantic_cues",
    "latent_cues",
    "total_salience",
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingAttentionModel {
    pub feature_names: Vec<String>,
    pub weights: Vec<f64>,
    pub lambda: f64,
    pub training_size: usize,
    pub training_mae: f64,
}

impl WorkingAttentionModel {
    pub fn predict_utility(&self, features: &[f64]) -> f64 {
        if self.weights.len() != features.len() + 1 {
            return 0.0;
        }
        let mut acc = self.weights[self.weights.len() - 1];
        for (weight, feature) in self.weights[..features.len()].iter().zip(features.iter()) {
            acc += weight * feature;
        }
        acc.clamp(0.0, 1.0)
    }

    pub fn load(db: &Db) -> Result<Option<Self>> {
        let repo = LearningRepo::new(db);
        Ok(repo
            .latest_snapshot("working_attention_model")?
            .and_then(|record| serde_json::from_value(record.payload).ok()))
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        LearningRepo::new(db)
            .save_snapshot("working_attention_model", &serde_json::to_value(self)?)?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct WorkingAttentionTrainerConfig {
    pub success_limit: i64,
    pub failure_limit: i64,
    pub lambda: f64,
}

impl Default for WorkingAttentionTrainerConfig {
    fn default() -> Self {
        Self {
            success_limit: 4000,
            failure_limit: 2000,
            lambda: 1e-2,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingAttentionTrainReport {
    pub samples_used: usize,
    pub samples_seen: usize,
    pub training_mae: f64,
    pub lambda: f64,
}

#[derive(Clone)]
pub struct WorkingMemoryAttentionScorer {
    base: Option<Arc<dyn AttentionScorer>>,
    model: Option<WorkingAttentionModel>,
    working_memory: WorkingMemorySnapshot,
    focus_tokens: HashSet<String>,
}

impl std::fmt::Debug for WorkingMemoryAttentionScorer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkingMemoryAttentionScorer")
            .field("has_base", &self.base.is_some())
            .field("has_model", &self.model.is_some())
            .field("focus_domain", &self.working_memory.focus_domain)
            .field("item_count", &self.working_memory.items.len())
            .finish()
    }
}

impl WorkingMemoryAttentionScorer {
    pub fn compose(
        base: Option<Arc<dyn AttentionScorer>>,
        model: Option<WorkingAttentionModel>,
        working_memory: WorkingMemorySnapshot,
        focus_expression: Option<&str>,
    ) -> Option<Arc<dyn AttentionScorer>> {
        if base.is_none() && model.is_none() && working_memory.items.is_empty() {
            return None;
        }
        Some(Arc::new(Self {
            base,
            model,
            working_memory,
            focus_tokens: focus_expression
                .map(tokenize)
                .unwrap_or_default()
                .into_iter()
                .collect(),
        }))
    }

    pub fn feature_vector(
        working_memory: &WorkingMemorySnapshot,
        focus_expression: Option<&str>,
        graph: &Graph,
    ) -> Vec<f64> {
        let graph_tokens = graph_tokens(graph);
        let focus_tokens = focus_expression
            .map(tokenize)
            .unwrap_or_default()
            .into_iter()
            .collect::<HashSet<_>>();
        let overlaps = working_memory
            .items
            .iter()
            .take(6)
            .map(|item| overlap_ratio(&graph_tokens, &tokenize(&item.summary)))
            .collect::<Vec<_>>();
        let top_item_overlap = overlaps.iter().copied().fold(0.0, f64::max);
        let mean_item_overlap = if overlaps.is_empty() {
            0.0
        } else {
            overlaps.iter().sum::<f64>() / overlaps.len() as f64
        };
        vec![
            graph_tokens.len() as f64,
            overlap_ratio_set(&graph_tokens, &focus_tokens),
            top_item_overlap,
            mean_item_overlap,
            working_memory.salience_for_domain(&working_memory.focus_domain),
            working_memory.active_beliefs as f64,
            working_memory.active_hypotheses as f64,
            working_memory.active_contradictions as f64,
            working_memory.active_causal_links as f64,
            working_memory
                .kind_count_in_domain(WorkingMemoryKind::SemanticCue, &working_memory.focus_domain)
                as f64,
            working_memory
                .kind_count_in_domain(WorkingMemoryKind::LatentCue, &working_memory.focus_domain)
                as f64,
            working_memory.total_salience,
        ]
    }

    pub fn feature_summary(
        working_memory: &WorkingMemorySnapshot,
        focus_expression: Option<&str>,
        graph: &Graph,
    ) -> Value {
        let features = Self::feature_vector(working_memory, focus_expression, graph);
        serde_json::json!({
            "feature_names": WORKING_ATTENTION_FEATURE_NAMES,
            "features": features,
            "focus_domain": working_memory.focus_domain,
            "focus_expression": focus_expression,
            "active_beliefs": working_memory.active_beliefs,
            "active_hypotheses": working_memory.active_hypotheses,
            "active_contradictions": working_memory.active_contradictions,
            "active_causal_links": working_memory.active_causal_links,
            "total_salience": working_memory.total_salience,
        })
    }

    fn heuristic_bias(&self, graph: &Graph) -> f64 {
        let graph_tokens = graph_tokens(graph);
        if graph_tokens.is_empty() {
            return 0.0;
        }
        let mut support = 0.0;
        for item in self.working_memory.items.iter().take(6) {
            let item_tokens = tokenize(&item.summary);
            let overlap = overlap_ratio(&graph_tokens, &item_tokens);
            if overlap <= 0.0 {
                continue;
            }
            support += overlap * item.salience.min(3.0) * kind_weight(item.kind);
        }
        let focus_overlap = overlap_ratio_set(&graph_tokens, &self.focus_tokens);
        let graph_complexity_bonus = (graph.node_count() as f64 / 12.0).min(0.25);
        -((support * 0.18) + (focus_overlap * 0.30) + graph_complexity_bonus).min(1.6)
    }
}

impl AttentionScorer for WorkingMemoryAttentionScorer {
    fn score(&self, graph: &Graph, energy: &EnergyScore) -> f64 {
        let base_score = self
            .base
            .as_deref()
            .map(|scorer| scorer.score(graph, energy))
            .unwrap_or(0.0);
        let features = Self::feature_vector(
            &self.working_memory,
            self.working_memory.focus_expression.as_deref(),
            graph,
        );
        let learned_bias = self
            .model
            .as_ref()
            .map(|model| -(model.predict_utility(&features) * 1.2))
            .unwrap_or(0.0);
        let heuristic_bias = self.heuristic_bias(graph);
        let wm_bias = if self.model.is_some() {
            learned_bias + heuristic_bias * 0.2
        } else {
            heuristic_bias
        };
        base_score + wm_bias
    }
}

pub fn train_working_attention_model(
    db: &Db,
    config: &WorkingAttentionTrainerConfig,
) -> Result<(WorkingAttentionModel, WorkingAttentionTrainReport)> {
    let successes = EpisodesRepo::new(db).recent_successes(config.success_limit)?;
    let failures = EpisodesRepo::new(db).all_recent_failures(config.failure_limit)?;
    let samples_seen = successes.len() + failures.len();

    let mut x_rows = Vec::new();
    let mut y = Vec::new();
    for episode in successes {
        if let Some(features) = episode_attention_features(&episode.metadata) {
            x_rows.push(features);
            let steps = episode.steps.max(episode.transforms.len() as u32) as f64;
            y.push(1.0 / (1.0 + steps));
        }
    }
    for episode in failures {
        if let Some(features) = episode_attention_features(&episode.metadata) {
            x_rows.push(features);
            y.push(0.0);
        }
    }

    let n = x_rows.len();
    if n < 8 {
        anyhow::bail!(
            "not enough working-attention samples to fit ({n} usable / {samples_seen} seen)"
        );
    }

    let f = WORKING_ATTENTION_FEATURE_NAMES.len() + 1;
    let mut x = Vec::with_capacity(n * f);
    for row in &x_rows {
        x.extend_from_slice(row);
        x.push(1.0);
    }
    let weights = ridge_solve(&x, &y, n, f, config.lambda)?;

    let mut mae = 0.0;
    for (row, target) in x_rows.iter().zip(y.iter()) {
        let pred = predict_linear(&weights, row).clamp(0.0, 1.0);
        mae += (pred - *target).abs();
    }
    mae /= n as f64;

    let model = WorkingAttentionModel {
        feature_names: WORKING_ATTENTION_FEATURE_NAMES
            .iter()
            .map(|name| name.to_string())
            .collect(),
        weights,
        lambda: config.lambda,
        training_size: n,
        training_mae: mae,
    };
    let report = WorkingAttentionTrainReport {
        samples_used: n,
        samples_seen,
        training_mae: mae,
        lambda: config.lambda,
    };
    Ok((model, report))
}

fn episode_attention_features(metadata: &Value) -> Option<Vec<f64>> {
    let features = metadata
        .get("working_attention")
        .and_then(|wm| wm.get("features"))
        .and_then(Value::as_array)?;
    if features.len() != WORKING_ATTENTION_FEATURE_NAMES.len() {
        return None;
    }
    Some(
        features
            .iter()
            .map(|value| value.as_f64().unwrap_or(0.0))
            .collect(),
    )
}

fn kind_weight(kind: WorkingMemoryKind) -> f64 {
    match kind {
        WorkingMemoryKind::Contradiction => 1.25,
        WorkingMemoryKind::Hypothesis => 1.10,
        WorkingMemoryKind::CausalLink => 0.85,
        WorkingMemoryKind::Belief => 0.65,
        WorkingMemoryKind::SemanticCue => 0.45,
        WorkingMemoryKind::LatentCue => 0.40,
    }
}

fn graph_tokens(graph: &Graph) -> HashSet<String> {
    graph
        .nodes()
        .flat_map(|node| tokenize(&node.label))
        .collect::<HashSet<_>>()
}

fn tokenize(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric() && c != '_')
        .filter(|token| !token.is_empty())
        .map(|token| token.to_ascii_lowercase())
        .collect()
}

fn overlap_ratio(graph_tokens: &HashSet<String>, item_tokens: &[String]) -> f64 {
    if item_tokens.is_empty() {
        return 0.0;
    }
    let hits = item_tokens
        .iter()
        .filter(|token| graph_tokens.contains(token.as_str()))
        .count();
    hits as f64 / item_tokens.len() as f64
}

fn overlap_ratio_set(graph_tokens: &HashSet<String>, focus_tokens: &HashSet<String>) -> f64 {
    if focus_tokens.is_empty() {
        return 0.0;
    }
    let hits = focus_tokens
        .iter()
        .filter(|token| graph_tokens.contains(token.as_str()))
        .count();
    hits as f64 / focus_tokens.len() as f64
}

fn predict_linear(weights: &[f64], features: &[f64]) -> f64 {
    let mut acc = weights[weights.len() - 1];
    for (weight, feature) in weights[..features.len()].iter().zip(features.iter()) {
        acc += weight * feature;
    }
    acc
}

fn ridge_solve(x: &[f64], y: &[f64], n: usize, f: usize, lambda: f64) -> Result<Vec<f64>> {
    debug_assert_eq!(x.len(), n * f);
    debug_assert_eq!(y.len(), n);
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
    let mut b = vec![0.0; f];
    for i in 0..f {
        let mut s = 0.0;
        for k in 0..n {
            s += x[k * f + i] * y[k];
        }
        b[i] = s;
    }

    for col in 0..f {
        let mut pivot = col;
        let mut pivot_abs = a[col * f + col].abs();
        for row in (col + 1)..f {
            let v = a[row * f + col].abs();
            if v > pivot_abs {
                pivot = row;
                pivot_abs = v;
            }
        }
        if pivot_abs < 1e-12 {
            anyhow::bail!("singular normal matrix while fitting working-attention model");
        }
        if pivot != col {
            for j in col..f {
                a.swap(col * f + j, pivot * f + j);
            }
            b.swap(col, pivot);
        }
        let diag = a[col * f + col];
        for j in col..f {
            a[col * f + j] /= diag;
        }
        b[col] /= diag;
        for row in 0..f {
            if row == col {
                continue;
            }
            let factor = a[row * f + col];
            if factor.abs() < 1e-15 {
                continue;
            }
            for j in col..f {
                a[row * f + j] -= factor * a[col * f + j];
            }
            b[row] -= factor * b[col];
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use sare_core::parse;
    use sare_memory::{Db, Episode, EpisodesRepo};

    fn snapshot() -> WorkingMemorySnapshot {
        WorkingMemorySnapshot {
            generated_at: Utc::now(),
            focus_domain: "chemistry".into(),
            focus_expression: Some("PV = nRT".into()),
            items: vec![crate::working_memory::WorkingMemoryItem {
                kind: WorkingMemoryKind::Contradiction,
                domain: "chemistry".into(),
                key: "gas_rule".into(),
                summary: "gas pv nrt contradiction".into(),
                salience: 2.0,
                source: "test".into(),
            }],
            active_beliefs: 0,
            active_hypotheses: 0,
            active_contradictions: 1,
            active_causal_links: 0,
            total_salience: 2.0,
        }
    }

    #[test]
    fn working_memory_attention_prefers_overlap_with_active_contradiction() {
        let scorer =
            WorkingMemoryAttentionScorer::compose(None, None, snapshot(), Some("PV = nRT"))
                .unwrap();
        let graph_match = parse("PV = nRT").unwrap();
        let graph_miss = parse("x + 0").unwrap();
        let energy = EnergyScore::default();
        let match_score = scorer.score(&graph_match, &energy);
        let miss_score = scorer.score(&graph_miss, &energy);
        assert!(match_score < miss_score);
    }

    #[test]
    fn train_working_attention_model_from_episode_metadata() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        for i in 0..10 {
            let expression = if i % 2 == 0 { "PV = nRT" } else { "x + 0" };
            let graph = parse(expression).unwrap();
            let mut ep = Episode::new("chemistry", expression, i % 3 != 0);
            ep.steps = if i % 2 == 0 { 1 } else { 4 };
            ep.transforms = vec!["t".into(); ep.steps as usize];
            ep.metadata = serde_json::json!({
                "working_attention": WorkingMemoryAttentionScorer::feature_summary(
                    &snapshot(),
                    Some(expression),
                    &graph
                )
            });
            repo.insert(&ep).unwrap();
        }
        let (model, report) =
            train_working_attention_model(&db, &WorkingAttentionTrainerConfig::default()).unwrap();
        assert!(report.samples_used >= 8);
        assert_eq!(
            model.feature_names.len(),
            WORKING_ATTENTION_FEATURE_NAMES.len()
        );
    }
}
