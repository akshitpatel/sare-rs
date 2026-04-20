//! Lightweight semantic memory via TF-IDF + semantic projection + prototype clustering.
//!
//! No ML dependencies. Suitable for episode/rule retrieval by meaning,
//! cross-domain analogy seeding, and schema matching.
//!
//! Design:
//!   - Build a corpus vocabulary from all ingested text/rules.
//!   - Represent each document as a sparse TF-IDF vector.
//!   - Build reusable prototypes over domain-family / representation-family groups.
//!   - Retrieve top-K documents with document similarity plus prototype support.

use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use sare_memory::{Db, LearningRepo};

const MAX_VOCAB: usize = 10_000;
const MAX_INDEX: usize = 50_000;
const SEMANTIC_DIM: usize = 192;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingDoc {
    pub id: String,
    pub domain: String,
    pub text: String,
    pub source_kind: String,
    pub representation_family: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SemanticMatch {
    pub id: String,
    pub domain: String,
    pub source_kind: String,
    pub representation_family: String,
    #[serde(default)]
    pub snippet: String,
    pub score: f64,
    pub learning_value: f64,
    pub transfer_value: f64,
    pub prototype_key: String,
    pub prototype_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct EmbeddingMeta {
    domain: String,
    source_kind: String,
    representation_family: String,
    #[serde(default)]
    snippet: String,
    learning_value: f64,
    transfer_value: f64,
    prototype_key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct SemanticPrototype {
    key: String,
    domain_family: String,
    representation_family: String,
    support: usize,
    centroid: HashMap<String, f64>,
    learning_value: f64,
    transfer_value: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct EmbeddingsState {
    /// term → document frequency count
    df: HashMap<String, u64>,
    /// doc_id → {term → tf-idf weight}
    index: HashMap<String, HashMap<String, f64>>,
    /// doc_id → dense semantic projection for low-overlap analogy recall
    #[serde(default)]
    semantic_index: HashMap<String, Vec<f64>>,
    /// doc_id → document metadata
    metadata: HashMap<String, EmbeddingMeta>,
    /// clustered memory prototypes used to bias retrieval toward reusable abstractions
    prototypes: Vec<SemanticPrototype>,
    total_docs: u64,
    vocab: Vec<String>,
}

pub struct EmbeddingsIndex {
    state: EmbeddingsState,
    dirty: bool,
}

impl EmbeddingsIndex {
    pub fn new() -> Self {
        Self {
            state: EmbeddingsState::default(),
            dirty: false,
        }
    }

    pub fn load(db: &Db) -> Result<Self> {
        let lr = LearningRepo::new(db);
        let mut idx = Self::new();
        if let Ok(Some(rec)) = lr.latest_snapshot("embeddings_index") {
            if let Ok(state) = serde_json::from_value::<EmbeddingsState>(rec.payload) {
                idx.state = state;
            }
        }
        Ok(idx)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        lr.save_snapshot("embeddings_index", &serde_json::to_value(&self.state)?)?;
        Ok(())
    }

    pub fn is_empty(&self) -> bool {
        self.state.total_docs == 0 || self.state.index.is_empty()
    }

    /// Rebuild a compact semantic index from durable memory.
    pub fn rebuild_from_memory(&mut self, db: &Db, limit: usize) -> Result<usize> {
        self.state = EmbeddingsState::default();
        self.dirty = false;

        let mut added = 0usize;
        let mut stmt = db.conn().prepare_cached(
            "SELECT domain, subject, predicate, value, confidence, evidence_for, evidence_against
             FROM facts
             ORDER BY confidence DESC, updated_at DESC
             LIMIT ?1",
        )?;
        let fact_docs = stmt
            .query_map(params![limit as i64], |row| {
                let domain: String = row.get(0)?;
                let subject: String = row.get(1)?;
                let predicate: String = row.get(2)?;
                let value: String = row.get(3)?;
                let confidence: f64 = row.get(4)?;
                let evidence_for: i64 = row.get(5)?;
                let evidence_against: i64 = row.get(6)?;
                Ok(EmbeddingDoc {
                    id: format!("fact::{domain}::{subject}::{predicate}"),
                    domain,
                    text: format!(
                        "{subject} {predicate} {value} __meta_learning_value={:.3} __meta_transfer_value={:.3}",
                        fact_learning_value(confidence, evidence_for, evidence_against),
                        fact_transfer_value(confidence, evidence_for)
                    ),
                    source_kind: format!(
                        "fact::{:.3}::{:.3}",
                        fact_learning_value(confidence, evidence_for, evidence_against),
                        fact_transfer_value(confidence, evidence_for)
                    ),
                    representation_family: "grounded".into(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for doc in fact_docs {
            self.add(&doc);
            added += 1;
        }

        let mut stmt = db.conn().prepare_cached(
            "SELECT artifact_key, domain, source_kind, title, payload_json,
                    priority_boost, reused_in_solving, heldout_target_wins, heldout_target_tests, free_solve_gain
             FROM acquisition_artifacts
             WHERE verified = 1
             ORDER BY updated_at DESC
             LIMIT ?1",
        )?;
        let artifact_docs = stmt
            .query_map(params![limit as i64], |row| {
                let id: String = row.get(0)?;
                let domain: String = row.get(1)?;
                let source_kind: String = row.get(2)?;
                let title: String = row.get(3)?;
                let payload: String = row.get(4)?;
                let priority_boost: f64 = row.get(5)?;
                let reused_in_solving: i64 = row.get(6)?;
                let heldout_target_wins: i64 = row.get(7)?;
                let heldout_target_tests: i64 = row.get(8)?;
                let free_solve_gain: f64 = row.get(9)?;
                let learning_value = artifact_learning_value(
                    priority_boost,
                    reused_in_solving,
                    heldout_target_wins,
                    heldout_target_tests,
                    free_solve_gain,
                );
                let transfer_value =
                    artifact_transfer_value(heldout_target_wins, heldout_target_tests, reused_in_solving);
                Ok(EmbeddingDoc {
                    id: format!("artifact::{domain}::{id}"),
                    domain,
                    text: format!(
                        "{title} {payload} __meta_learning_value={learning_value:.3} __meta_transfer_value={transfer_value:.3}"
                    ),
                    source_kind: format!("{source_kind}::{learning_value:.3}::{transfer_value:.3}"),
                    representation_family: representation_family_for_source(&source_kind).into(),
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        for doc in artifact_docs {
            self.add(&doc);
            added += 1;
        }
        self.rebuild_prototypes();

        Ok(added)
    }

    /// Add a document to the index.
    pub fn add(&mut self, doc: &EmbeddingDoc) {
        if self.state.index.len() >= MAX_INDEX {
            return; // capacity guard
        }
        let tokens = tokenize_enriched(&doc.text, &doc.representation_family);
        let tf = term_frequency(&tokens);

        // Update DF
        for term in tf.keys() {
            *self.state.df.entry(term.clone()).or_default() += 1;
            if self.state.vocab.len() < MAX_VOCAB && !self.state.vocab.contains(term) {
                self.state.vocab.push(term.clone());
            }
        }
        self.state.total_docs += 1;

        // Compute TF-IDF weights (IDF will be recomputed at query time for accuracy)
        let tfidf: HashMap<String, f64> = tf.into_iter().collect();
        self.state.index.insert(doc.id.clone(), tfidf);
        let (source_kind, learning_value, transfer_value) =
            parse_source_kind_and_outcome(&doc.source_kind);
        self.state.metadata.insert(
            doc.id.clone(),
            EmbeddingMeta {
                domain: doc.domain.clone(),
                source_kind,
                representation_family: doc.representation_family.clone(),
                snippet: compact_snippet(&doc.text),
                learning_value,
                transfer_value,
                prototype_key: prototype_key_for(&doc.domain, &doc.representation_family),
            },
        );
        self.state.semantic_index.insert(
            doc.id.clone(),
            semantic_projection(&doc.text, &doc.representation_family),
        );
        self.dirty = true;
    }

    /// Query for top-K similar document IDs.
    pub fn query(&self, text: &str, top_k: usize) -> Vec<(String, f64)> {
        if self.state.total_docs == 0 {
            return vec![];
        }
        let tokens = tokenize_enriched(text, representation_family_for_text(text));
        let tf = term_frequency(&tokens);
        let query_vec = self.tfidf_vector(&tf);
        let query_norm = l2_norm(&query_vec);
        let query_semantic = semantic_projection(text, representation_family_for_text(text));
        if query_norm < 1e-9 {
            return vec![];
        }

        let mut scores: Vec<(String, f64)> = self
            .state
            .index
            .iter()
            .map(|(id, doc_tf)| {
                let doc_vec = self.tfidf_vector(doc_tf);
                let doc_norm = l2_norm(&doc_vec);
                let lexical_sim = if doc_norm < 1e-9 {
                    0.0
                } else {
                    dot(&query_vec, &doc_vec) / (query_norm * doc_norm)
                };
                let semantic_sim = self
                    .state
                    .semantic_index
                    .get(id)
                    .map(|doc_semantic| dense_cosine(&query_semantic, doc_semantic))
                    .or_else(|| {
                        self.state.metadata.get(id).map(|meta| {
                            let fallback =
                                semantic_projection(&meta.snippet, &meta.representation_family);
                            dense_cosine(&query_semantic, &fallback)
                        })
                    })
                    .unwrap_or(0.0);
                let sim = (lexical_sim * 0.68) + (semantic_sim * 0.32);
                (id.clone(), sim)
            })
            .collect();

        scores.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scores.truncate(top_k);
        scores
    }

    pub fn query_domain(&self, text: &str, domain: &str, top_k: usize) -> Vec<(String, f64)> {
        let prefix_fact = format!("fact::{domain}::");
        let prefix_artifact = format!("artifact::{domain}::");
        self.query(text, top_k.saturating_mul(4).max(top_k))
            .into_iter()
            .filter(|(id, _)| id.starts_with(&prefix_fact) || id.starts_with(&prefix_artifact))
            .take(top_k)
            .collect()
    }

    pub fn query_hybrid(
        &self,
        text: &str,
        domain: &str,
        top_k: usize,
        cross_representation: bool,
    ) -> Vec<SemanticMatch> {
        let query_family = representation_family_for_text(text);
        let query_tokens = tokenize_enriched(text, query_family);
        let query_tf = term_frequency(&query_tokens);
        let query_vec = self.tfidf_vector(&query_tf);
        let prototype_scores = self.prototype_scores(&query_vec, domain, query_family);
        let mut seen = std::collections::HashSet::new();
        let mut matches: Vec<_> = self
            .query(text, top_k.saturating_mul(8).max(16))
            .into_iter()
            .filter_map(|(id, base_score)| {
                let meta = self.state.metadata.get(&id)?;
                let mut score = base_score;
                let prototype_score = prototype_scores
                    .get(&meta.prototype_key)
                    .copied()
                    .unwrap_or(0.0);
                if meta.domain == domain {
                    score += 0.08;
                } else if domain_family(&meta.domain) != domain_family(domain) {
                    score += 0.12;
                }
                if cross_representation && meta.representation_family != query_family {
                    score += 0.14;
                } else if meta.representation_family == query_family {
                    score += 0.03;
                }
                if query_family == "causal" && meta.representation_family == "causal" {
                    score += 0.10;
                }
                if query_family == "procedural" && meta.representation_family == "procedural" {
                    score += 0.10;
                }
                if meta.source_kind == "fact" {
                    score += 0.04;
                }
                score += meta.learning_value.min(1.0) * 0.18;
                score += meta.transfer_value.min(1.0) * 0.22;
                score += prototype_score.min(1.0) * 0.20;
                Some(SemanticMatch {
                    id,
                    domain: meta.domain.clone(),
                    source_kind: meta.source_kind.clone(),
                    representation_family: meta.representation_family.clone(),
                    snippet: meta.snippet.clone(),
                    score,
                    learning_value: meta.learning_value,
                    transfer_value: meta.transfer_value,
                    prototype_key: meta.prototype_key.clone(),
                    prototype_score,
                })
            })
            .filter(|m| seen.insert(m.id.clone()))
            .collect();
        matches.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        matches.truncate(top_k);
        matches
    }

    pub fn query_cross_representation(
        &self,
        text: &str,
        domain: &str,
        top_k: usize,
    ) -> Vec<SemanticMatch> {
        let query_family = representation_family_for_text(text);
        let mut hits: Vec<_> = self
            .query_hybrid(text, domain, top_k.saturating_mul(4).max(8), true)
            .into_iter()
            .collect();
        hits.sort_by(|a, b| {
            let a_cross = (a.representation_family != query_family) as u8;
            let b_cross = (b.representation_family != query_family) as u8;
            b_cross
                .cmp(&a_cross)
                .then_with(|| b.score.total_cmp(&a.score))
        });
        hits.truncate(top_k);
        hits
    }

    fn tfidf_vector(&self, tf: &HashMap<String, f64>) -> HashMap<String, f64> {
        let n = self.state.total_docs as f64;
        tf.iter()
            .filter_map(|(term, &freq)| {
                let df = self.state.df.get(term).copied().unwrap_or(0);
                if df == 0 {
                    return None;
                }
                let idf = ((n + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
                Some((term.clone(), freq * idf))
            })
            .collect()
    }

    pub fn stats(&self) -> serde_json::Value {
        serde_json::json!({
            "total_docs": self.state.total_docs,
            "vocab_size": self.state.vocab.len(),
            "index_size": self.state.index.len(),
            "prototype_count": self.state.prototypes.len(),
            "avg_learning_value": average_meta_value(&self.state.metadata, |m| m.learning_value),
            "avg_transfer_value": average_meta_value(&self.state.metadata, |m| m.transfer_value),
            "avg_prototype_learning_value": average_prototype_value(&self.state.prototypes, |p| p.learning_value),
            "avg_prototype_transfer_value": average_prototype_value(&self.state.prototypes, |p| p.transfer_value),
            "prototype_health": self.prototype_health_report(),
        })
    }

    pub fn prototype_health_report(&self) -> serde_json::Value {
        let mut families: HashMap<String, usize> = HashMap::new();
        let mut domain_families: HashMap<String, usize> = HashMap::new();
        for prototype in &self.state.prototypes {
            *families
                .entry(prototype.representation_family.clone())
                .or_default() += 1;
            *domain_families
                .entry(prototype.domain_family.clone())
                .or_default() += 1;
        }
        serde_json::json!({
            "representation_families": families,
            "domain_families": domain_families,
            "max_support": self.state.prototypes.iter().map(|p| p.support).max().unwrap_or(0),
            "avg_support": if self.state.prototypes.is_empty() {
                0.0
            } else {
                self.state.prototypes.iter().map(|p| p.support as f64).sum::<f64>() / self.state.prototypes.len() as f64
            },
        })
    }

    fn rebuild_prototypes(&mut self) {
        let mut grouped_terms: HashMap<String, HashMap<String, f64>> = HashMap::new();
        let mut grouped_support: HashMap<String, usize> = HashMap::new();
        let mut grouped_learning: HashMap<String, f64> = HashMap::new();
        let mut grouped_transfer: HashMap<String, f64> = HashMap::new();
        let mut grouped_domain_family: HashMap<String, String> = HashMap::new();
        let mut grouped_representation: HashMap<String, String> = HashMap::new();

        for (doc_id, weights) in &self.state.index {
            let Some(meta) = self.state.metadata.get(doc_id) else {
                continue;
            };
            let entry = grouped_terms.entry(meta.prototype_key.clone()).or_default();
            for (term, weight) in weights {
                *entry.entry(term.clone()).or_default() += *weight;
            }
            *grouped_support
                .entry(meta.prototype_key.clone())
                .or_default() += 1;
            *grouped_learning
                .entry(meta.prototype_key.clone())
                .or_default() += meta.learning_value;
            *grouped_transfer
                .entry(meta.prototype_key.clone())
                .or_default() += meta.transfer_value;
            grouped_domain_family
                .entry(meta.prototype_key.clone())
                .or_insert_with(|| domain_family(&meta.domain).to_string());
            grouped_representation
                .entry(meta.prototype_key.clone())
                .or_insert_with(|| meta.representation_family.clone());
        }

        let mut prototypes = Vec::new();
        for (key, mut centroid) in grouped_terms {
            let support = grouped_support.get(&key).copied().unwrap_or(1).max(1);
            for weight in centroid.values_mut() {
                *weight /= support as f64;
            }
            trim_centroid(&mut centroid, 18);
            prototypes.push(SemanticPrototype {
                key: key.clone(),
                domain_family: grouped_domain_family
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| "general".to_string()),
                representation_family: grouped_representation
                    .get(&key)
                    .cloned()
                    .unwrap_or_else(|| "textual".to_string()),
                support,
                centroid,
                learning_value: grouped_learning.get(&key).copied().unwrap_or(0.0) / support as f64,
                transfer_value: grouped_transfer.get(&key).copied().unwrap_or(0.0) / support as f64,
            });
        }
        prototypes.sort_by(|a, b| {
            b.support
                .cmp(&a.support)
                .then_with(|| b.transfer_value.total_cmp(&a.transfer_value))
                .then_with(|| b.learning_value.total_cmp(&a.learning_value))
        });
        self.state.prototypes = prototypes;
    }

    fn prototype_scores(
        &self,
        query_vec: &HashMap<String, f64>,
        domain: &str,
        query_family: &str,
    ) -> HashMap<String, f64> {
        let query_norm = l2_norm(query_vec);
        if query_norm < 1e-9 {
            return HashMap::new();
        }
        let mut scores = HashMap::new();
        for prototype in &self.state.prototypes {
            let proto_norm = l2_norm(&prototype.centroid);
            if proto_norm < 1e-9 {
                continue;
            }
            let mut score = dot(query_vec, &prototype.centroid) / (query_norm * proto_norm);
            if prototype.domain_family == domain_family(domain) {
                score += 0.08;
            }
            if prototype.representation_family != query_family {
                score += 0.06;
            }
            score += prototype.learning_value.min(1.0) * 0.10;
            score += prototype.transfer_value.min(1.0) * 0.14;
            scores.insert(prototype.key.clone(), score.max(0.0));
        }
        scores
    }
}

impl Default for EmbeddingsIndex {
    fn default() -> Self {
        Self::new()
    }
}

// ── Helpers ────────────────────────────────────────────────────────────────────

fn tokenize(text: &str) -> Vec<String> {
    text.to_lowercase()
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| s.len() > 1 && s.len() < 30)
        .map(|s| s.to_string())
        .collect()
}

fn tokenize_enriched(text: &str, representation_family: &str) -> Vec<String> {
    let mut out = tokenize(text);
    out.extend(semantic_alias_tokens(text, representation_family));
    let mut seen = HashSet::new();
    out.into_iter()
        .filter(|token| seen.insert(token.clone()))
        .collect()
}

fn semantic_projection(text: &str, representation_family: &str) -> Vec<f64> {
    let mut out = vec![0.0; SEMANTIC_DIM];
    for (token, weight) in semantic_projection_tokens(text, representation_family) {
        project_semantic_token(&mut out, &token, weight);
    }
    let norm = dense_l2_norm(&out);
    if norm > 1e-9 {
        for value in &mut out {
            *value /= norm;
        }
    }
    out
}

fn semantic_projection_tokens(text: &str, representation_family: &str) -> Vec<(String, f64)> {
    let lower = text.to_ascii_lowercase();
    let mut tokens = Vec::new();
    tokens.push((format!("repr:{representation_family}"), 0.35));
    tokens.extend(
        semantic_alias_tokens(text, representation_family)
            .into_iter()
            .map(|token| (format!("alias:{token}"), 0.7)),
    );
    tokens.extend(
        abstract_frame_tokens(&lower, representation_family)
            .into_iter()
            .map(|token| (token, 1.1)),
    );
    tokens.extend(
        character_trigram_tokens(&lower)
            .into_iter()
            .map(|token| (token, 0.18)),
    );
    let mut seen = HashSet::new();
    tokens
        .into_iter()
        .filter(|(token, _)| seen.insert(token.clone()))
        .collect()
}

fn abstract_frame_tokens(lower: &str, representation_family: &str) -> Vec<String> {
    let mut frames = Vec::new();
    let has_any = |needles: &[&str]| needles.iter().any(|needle| lower.contains(needle));

    if has_any(&[
        "pipeline",
        "queue",
        "throughput",
        "latency",
        "burst",
        "pressure",
        "volume",
        "flow",
        "current",
        "traffic",
        "stream",
        "outlet",
        "nozzle",
        "replica",
        "buffer",
        "backlog",
        "cache",
    ]) {
        frames.push("frame:flow_system".to_string());
    }
    if has_any(&[
        "bottleneck",
        "narrow",
        "throttle",
        "lag",
        "falls behind",
        "queue depth",
        "congest",
        "capacity",
        "limit",
        "constraint",
        "outlet",
    ]) {
        frames.push("frame:capacity_constraint".to_string());
    }
    if has_any(&[
        "pressure",
        "backpressure",
        "burst",
        "backlog",
        "queue",
        "retry",
        "replica",
        "warm",
        "misses",
    ]) {
        frames.push("frame:backpressure".to_string());
    }
    if has_any(&[
        "retry",
        "timeout",
        "transient",
        "recover",
        "failure",
        "backoff",
        "resilient",
        "fallback",
    ]) {
        frames.push("frame:recovery_loop".to_string());
    }
    if has_any(&[
        "cache",
        "database",
        "replica",
        "buffer",
        "reservoir",
        "memory",
        "storage",
        "state",
    ]) {
        frames.push("frame:state_store".to_string());
    }
    if has_any(&[
        "scale",
        "worker",
        "control",
        "feedback",
        "governor",
        "adjust",
        "regulate",
        "controller",
    ]) {
        frames.push("frame:feedback_control".to_string());
    }
    if has_any(&[
        "ownership",
        "borrow",
        "alias",
        "lock",
        "mutex",
        "resource",
        "contention",
        "exclusive",
    ]) {
        frames.push("frame:resource_constraint".to_string());
    }
    if has_any(&[
        "force",
        "energy",
        "pressure",
        "temperature",
        "volume",
        "heat",
        "acceleration",
        "mass",
        "state change",
    ]) {
        frames.push("frame:physical_process".to_string());
    }
    if representation_family == "causal" {
        frames.push("frame:causal_explanation".to_string());
    }
    if representation_family == "procedural" {
        frames.push("frame:ordered_procedure".to_string());
    }
    frames
}

fn character_trigram_tokens(lower: &str) -> Vec<String> {
    let mut out = Vec::new();
    for token in lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 5)
    {
        let chars: Vec<_> = token.chars().collect();
        for window in chars.windows(3).take(6) {
            let trigram: String = window.iter().collect();
            out.push(format!("tri:{trigram}"));
        }
    }
    out
}

fn project_semantic_token(out: &mut [f64], token: &str, weight: f64) {
    let idx = stable_hash(token) % out.len();
    let sign = if stable_hash(&format!("{token}#")) & 1 == 0 {
        1.0
    } else {
        -1.0
    };
    out[idx] += sign * weight;
}

fn stable_hash(token: &str) -> usize {
    let mut hash: usize = 2_166_136_261;
    for byte in token.as_bytes() {
        hash ^= *byte as usize;
        hash = hash.wrapping_mul(16_777_619);
    }
    hash
}

fn dense_cosine(a: &[f64], b: &[f64]) -> f64 {
    if a.is_empty() || b.is_empty() || a.len() != b.len() {
        return 0.0;
    }
    let dot = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum::<f64>();
    let denom = dense_l2_norm(a) * dense_l2_norm(b);
    if denom <= 1e-9 {
        0.0
    } else {
        dot / denom
    }
}

fn dense_l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|value| value * value).sum::<f64>().sqrt()
}

fn semantic_alias_tokens(text: &str, representation_family: &str) -> Vec<String> {
    let lower = text.to_ascii_lowercase();
    let mut aliases = Vec::new();

    if text.contains('=') {
        aliases.extend(["equals", "equivalent", "relationship"].map(str::to_string));
    }
    if text.contains('+') {
        aliases.extend(["plus", "sum", "combine"].map(str::to_string));
    }
    if text.contains('-') {
        aliases.extend(["minus", "difference", "reduce"].map(str::to_string));
    }
    if text.contains('*') {
        aliases.extend(["multiply", "product"].map(str::to_string));
    }
    if text.contains('/') {
        aliases.extend(["divide", "ratio", "per"].map(str::to_string));
    }
    if [
        "because",
        "causes",
        "leads to",
        "results in",
        "produces",
        "prevents",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        aliases.extend(["cause", "effect", "reason", "mechanism"].map(str::to_string));
    }
    if ["first", "then", "next", "finally", "step", "procedure"]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        aliases.extend(["procedure", "steps", "sequence", "process"].map(str::to_string));
    }
    for (needle, expanded) in [
        ("equals", &["equivalent", "same"][..]),
        ("equivalent", &["equals", "same"][..]),
        ("prevents", &["blocks", "stops"][..]),
        ("causes", &["because", "effect"][..]),
        ("increases", &["rises", "grows"][..]),
        ("decreases", &["falls", "drops"][..]),
    ] {
        if lower.contains(needle) {
            aliases.extend(expanded.iter().map(|token| token.to_string()));
        }
    }
    if representation_family == "causal" {
        aliases.extend(["cause", "effect", "mechanism"].map(str::to_string));
    }
    if representation_family == "procedural" {
        aliases.extend(["procedure", "steps", "sequence"].map(str::to_string));
    }

    aliases
}

fn term_frequency(tokens: &[String]) -> HashMap<String, f64> {
    let mut counts: HashMap<String, u64> = HashMap::new();
    for t in tokens {
        *counts.entry(t.clone()).or_default() += 1;
    }
    let total = tokens.len().max(1) as f64;
    counts
        .into_iter()
        .map(|(k, v)| (k, v as f64 / total))
        .collect()
}

fn dot(a: &HashMap<String, f64>, b: &HashMap<String, f64>) -> f64 {
    a.iter()
        .filter_map(|(k, &v)| b.get(k).map(|&w| v * w))
        .sum()
}

fn l2_norm(v: &HashMap<String, f64>) -> f64 {
    v.values().map(|x| x * x).sum::<f64>().sqrt()
}

fn representation_family_for_source(source_kind: &str) -> &'static str {
    match source_kind {
        "code" => "code",
        "fact" | "grounded_review" => "grounded",
        "causal_claim" | "causal_claim_review" | "causal_probe" => "causal",
        "procedure" | "procedure_semantic_generalization" | "procedure_followup" => "procedural",
        "book_chunk" | "text" | "knowledge" | "dataset" | "file_learning" => "textual",
        "logic" | "mathematics" | "symbolic" => "symbolic",
        _ => "textual",
    }
}

fn representation_family_for_text(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if lower.contains("fn ")
        || lower.contains("def ")
        || lower.contains("class ")
        || lower.contains("let ")
    {
        "code"
    } else if [
        "because",
        "causes",
        "leads to",
        "results in",
        "produces",
        "prevents",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "causal"
    } else if ["first", "then", "next", "finally", "step", "procedure"]
        .iter()
        .any(|needle| lower.contains(needle))
    {
        "procedural"
    } else if text
        .chars()
        .any(|c| matches!(c, '+' | '-' | '*' | '/' | '=' | '(' | ')'))
    {
        "symbolic"
    } else {
        "textual"
    }
}

fn domain_family(domain: &str) -> &str {
    match domain {
        "mathematics" | "algebra" | "arithmetic" | "logic" => "symbolic",
        "technology" | "code" => "technical",
        "physics" | "chemistry" | "biology" => "science",
        "social" | "economics" | "geography" | "encyclopedia" | "knowledge" => "world",
        "procedural" | "word_problems" => "applied",
        _ => "general",
    }
}

fn fact_learning_value(confidence: f64, evidence_for: i64, evidence_against: i64) -> f64 {
    let evidence = (evidence_for.max(0) as f64 / 4.0).min(1.0);
    let contradiction_penalty = (evidence_against.max(0) as f64 / 4.0).min(0.5);
    (confidence.clamp(0.0, 1.0) * 0.6 + evidence * 0.4 - contradiction_penalty).max(0.0)
}

fn fact_transfer_value(confidence: f64, evidence_for: i64) -> f64 {
    (confidence.clamp(0.0, 1.0) * 0.5 + (evidence_for.max(0) as f64 / 6.0).min(1.0) * 0.5).min(1.0)
}

fn artifact_learning_value(
    priority_boost: f64,
    reused_in_solving: i64,
    heldout_target_wins: i64,
    heldout_target_tests: i64,
    free_solve_gain: f64,
) -> f64 {
    let reuse = (reused_in_solving.max(0) as f64 / 6.0).min(1.0);
    let heldout_rate = if heldout_target_tests > 0 {
        heldout_target_wins.max(0) as f64 / heldout_target_tests as f64
    } else {
        0.0
    };
    let free_gain = (free_solve_gain / 5.0).clamp(0.0, 1.0);
    let priority = priority_boost.clamp(0.0, 1.5) / 1.5;
    (reuse * 0.35 + heldout_rate * 0.30 + free_gain * 0.20 + priority * 0.15).min(1.0)
}

fn artifact_transfer_value(
    heldout_target_wins: i64,
    heldout_target_tests: i64,
    reused_in_solving: i64,
) -> f64 {
    let heldout_rate = if heldout_target_tests > 0 {
        heldout_target_wins.max(0) as f64 / heldout_target_tests as f64
    } else {
        0.0
    };
    let wins = (heldout_target_wins.max(0) as f64 / 4.0).min(1.0);
    let reuse = (reused_in_solving.max(0) as f64 / 8.0).min(1.0);
    (heldout_rate * 0.5 + wins * 0.35 + reuse * 0.15).min(1.0)
}

fn parse_source_kind_and_outcome(encoded: &str) -> (String, f64, f64) {
    let mut parts = encoded.split("::");
    let source_kind = parts.next().unwrap_or(encoded).to_string();
    let learning_value = parts
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    let transfer_value = parts
        .next()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(0.0);
    (source_kind, learning_value, transfer_value)
}

fn compact_snippet(text: &str) -> String {
    let raw = text.split("__meta_").next().unwrap_or(text).trim();
    let compact = raw.split_whitespace().collect::<Vec<_>>().join(" ");
    if compact.len() <= 220 {
        compact
    } else {
        compact.chars().take(220).collect()
    }
}

fn average_meta_value(
    metadata: &HashMap<String, EmbeddingMeta>,
    field: impl Fn(&EmbeddingMeta) -> f64,
) -> f64 {
    if metadata.is_empty() {
        return 0.0;
    }
    metadata.values().map(field).sum::<f64>() / metadata.len() as f64
}

fn average_prototype_value(
    prototypes: &[SemanticPrototype],
    field: impl Fn(&SemanticPrototype) -> f64,
) -> f64 {
    if prototypes.is_empty() {
        return 0.0;
    }
    prototypes.iter().map(field).sum::<f64>() / prototypes.len() as f64
}

fn prototype_key_for(domain: &str, representation_family: &str) -> String {
    format!("{}::{}", domain_family(domain), representation_family)
}

fn trim_centroid(weights: &mut HashMap<String, f64>, keep: usize) {
    if weights.len() <= keep {
        return;
    }
    let mut ranked: Vec<_> = weights.iter().map(|(k, v)| (k.clone(), *v)).collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let keepers: std::collections::HashSet<String> =
        ranked.into_iter().take(keep).map(|(k, _)| k).collect();
    weights.retain(|term, _| keepers.contains(term));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hybrid_query_prefers_cross_representation_neighbors() {
        let mut index = EmbeddingsIndex::new();
        index.add(&EmbeddingDoc {
            id: "artifact::technology::text".into(),
            domain: "technology".into(),
            text: "ownership prevents multiple mutable borrows".into(),
            source_kind: "text".into(),
            representation_family: "textual".into(),
        });
        index.add(&EmbeddingDoc {
            id: "artifact::technology::code".into(),
            domain: "technology".into(),
            text: "fn borrow_checker prevents mutable aliasing".into(),
            source_kind: "code".into(),
            representation_family: "code".into(),
        });
        let hits = index.query_hybrid("ownership borrow checker aliasing", "technology", 2, true);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].representation_family, "code");
    }

    #[test]
    fn hybrid_query_prefers_outcome_shaped_neighbors_when_similarity_is_close() {
        let mut index = EmbeddingsIndex::new();
        index.add(&EmbeddingDoc {
            id: "artifact::technology::weak".into(),
            domain: "technology".into(),
            text: "ownership borrow checker aliasing".into(),
            source_kind: "text::0.100::0.000".into(),
            representation_family: "textual".into(),
        });
        index.add(&EmbeddingDoc {
            id: "artifact::technology::strong".into(),
            domain: "technology".into(),
            text: "ownership borrow checker aliasing".into(),
            source_kind: "text::0.900::0.800".into(),
            representation_family: "textual".into(),
        });
        let hits = index.query_hybrid("ownership borrow checker aliasing", "technology", 2, false);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "artifact::technology::strong");
    }

    #[test]
    fn hybrid_query_uses_prototype_support() {
        let mut index = EmbeddingsIndex::new();
        index.add(&EmbeddingDoc {
            id: "artifact::physics::grounded".into(),
            domain: "physics".into(),
            text: "force mass acceleration motion inertia".into(),
            source_kind: "fact::0.800::0.700".into(),
            representation_family: "grounded".into(),
        });
        index.add(&EmbeddingDoc {
            id: "artifact::chemistry::grounded".into(),
            domain: "chemistry".into(),
            text: "pressure volume gas moles temperature".into(),
            source_kind: "fact::0.800::0.700".into(),
            representation_family: "grounded".into(),
        });
        index.rebuild_prototypes();
        let hits = index.query_hybrid("force and acceleration relationship", "physics", 2, true);
        assert_eq!(hits.len(), 2);
        assert!(hits[0].prototype_score > 0.0);
        assert_eq!(hits[0].domain, "physics");
    }

    #[test]
    fn representation_family_detects_causal_and_procedural_text() {
        assert_eq!(
            representation_family_for_text("heating causes expansion"),
            "causal"
        );
        assert_eq!(
            representation_family_for_text("first clean the probe then connect power"),
            "procedural"
        );
    }

    #[test]
    fn query_cross_representation_bridges_symbolic_and_textual_aliases() {
        let mut index = EmbeddingsIndex::new();
        index.add(&EmbeddingDoc {
            id: "artifact::mathematics::symbolic".into(),
            domain: "mathematics".into(),
            text: "a = b".into(),
            source_kind: "symbolic".into(),
            representation_family: "symbolic".into(),
        });
        index.add(&EmbeddingDoc {
            id: "artifact::knowledge::textual".into(),
            domain: "knowledge".into(),
            text: "a equals b".into(),
            source_kind: "text".into(),
            representation_family: "textual".into(),
        });
        let hits = index.query_cross_representation("a = b", "mathematics", 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "artifact::knowledge::textual");
    }

    #[test]
    fn hybrid_query_uses_semantic_projection_for_low_overlap_analogies() {
        let mut index = EmbeddingsIndex::new();
        index.add(&EmbeddingDoc {
            id: "artifact::technology::bottleneck".into(),
            domain: "technology".into(),
            text: "database replica falls behind during bursts and queue depth rises".into(),
            source_kind: "book".into(),
            representation_family: "textual".into(),
        });
        index.add(&EmbeddingDoc {
            id: "artifact::knowledge::irrelevant".into(),
            domain: "knowledge".into(),
            text: "photosynthesis stores sunlight in sugar".into(),
            source_kind: "book".into(),
            representation_family: "textual".into(),
        });
        let hits = index.query_hybrid(
            "gas pressure rises when a narrow outlet constrains flow",
            "physics",
            2,
            true,
        );
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id, "artifact::technology::bottleneck");
    }
}
