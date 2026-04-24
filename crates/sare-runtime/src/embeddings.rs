//! Hybrid semantic memory via TF-IDF + dense MiniLM embeddings + prototype clustering.
//!
//! Design:
//!   - Build a corpus vocabulary from all ingested text/rules.
//!   - Represent each document as a sparse TF-IDF vector.
//!   - Attach a dense sentence embedding when the shared MiniLM encoder is available.
//!   - Build reusable prototypes over domain-family / representation-family groups.
//!   - Retrieve top-K documents with document similarity plus prototype support.

use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertModel, Config as BertConfig, DTYPE as BERT_DTYPE};
use hf_hub::api::sync::Api as HfApi;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};
use tokenizers::Tokenizer;

use sare_memory::{Db, LearningRepo};

use crate::text_hygiene::compact_grounded_claim;

const MAX_VOCAB: usize = 10_000;
const MAX_INDEX: usize = 50_000;
const FALLBACK_SEMANTIC_DIM: usize = 192;
const DENSE_SEMANTIC_DIM: usize = 384;
const DENSE_MAX_SEQ_LEN: usize = 256;
const DENSE_MODEL_ID: &str = "sentence-transformers/all-MiniLM-L6-v2";

static DENSE_EMBEDDER: OnceLock<Option<Mutex<DenseEmbedder>>> = OnceLock::new();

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
    /// identifier for the semantic backend that produced semantic_index
    #[serde(default)]
    semantic_backend: String,
    /// vector width for the semantic backend
    #[serde(default)]
    semantic_dim: usize,
    /// doc_id → document metadata
    metadata: HashMap<String, EmbeddingMeta>,
    /// clustered memory prototypes used to bias retrieval toward reusable abstractions
    prototypes: Vec<SemanticPrototype>,
    #[serde(default)]
    source_manifest: HashMap<String, String>,
    total_docs: u64,
    vocab: Vec<String>,
}

struct MemorySourceDoc {
    doc: EmbeddingDoc,
    version: String,
}

pub struct EmbeddingsIndex {
    state: EmbeddingsState,
    dirty: bool,
}

struct DenseEmbedder {
    tokenizer: Tokenizer,
    model: BertModel,
    device: Device,
    model_id: String,
    backend_id: String,
}

pub fn semantic_similarity_for_texts(a: &str, b: &str) -> f64 {
    let a_family = representation_family_for_text(a);
    let b_family = representation_family_for_text(b);
    let a_projection = semantic_projection(a, a_family);
    let b_projection = semantic_projection(b, b_family);
    let dense = if a_projection.len() == b_projection.len() {
        dense_cosine(&a_projection, &b_projection)
    } else {
        0.0
    };
    let a_tokens = tokenize_enriched(a, a_family)
        .into_iter()
        .collect::<HashSet<_>>();
    let b_tokens = tokenize_enriched(b, b_family)
        .into_iter()
        .collect::<HashSet<_>>();
    let overlap = if a_tokens.is_empty() || b_tokens.is_empty() {
        0.0
    } else {
        let intersection = a_tokens.intersection(&b_tokens).count() as f64;
        let union = a_tokens.union(&b_tokens).count().max(1) as f64;
        intersection / union
    };
    dense.max(overlap)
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

    pub fn load_ready(db: &Db, limit: usize) -> Result<Self> {
        let mut idx = Self::load(db)?;
        let changed = idx.refresh_from_memory(db, limit)?;
        if idx.dirty || changed > 0 {
            idx.save(db)?;
        }
        Ok(idx)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        lr.save_snapshot("embeddings_index", &serde_json::to_value(&self.state)?)?;
        Ok(())
    }

    pub fn total_docs(&self) -> usize {
        self.state.total_docs as usize
    }

    pub fn source_doc_count(db: &Db, limit: usize) -> Result<usize> {
        let facts_total: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM facts", [], |row| row.get(0))?;
        let artifacts_total: i64 = db.conn().query_row(
            "SELECT COUNT(*) FROM acquisition_artifacts WHERE verified = 1",
            [],
            |row| row.get(0),
        )?;
        Ok((facts_total.min(limit as i64) + artifacts_total.min(limit as i64)) as usize)
    }

    pub fn is_empty(&self) -> bool {
        self.state.total_docs == 0 || self.state.index.is_empty()
    }

    pub fn needs_rebuild(&self) -> bool {
        if self.is_empty() {
            return true;
        }
        if self.state.semantic_index.len() != self.state.index.len() {
            return true;
        }
        let expected_backend = current_semantic_backend_id();
        let expected_dim = current_semantic_dim();
        self.state.semantic_backend != expected_backend || self.state.semantic_dim != expected_dim
    }

    /// Rebuild a compact semantic index from durable memory.
    pub fn rebuild_from_memory(&mut self, db: &Db, limit: usize) -> Result<usize> {
        self.state = EmbeddingsState::default();
        self.dirty = false;
        self.state.semantic_backend = current_semantic_backend_id();
        self.state.semantic_dim = current_semantic_dim();

        let docs = collect_memory_docs(db, limit)?;
        let mut added = 0usize;
        for source_doc in docs {
            self.add(&source_doc.doc);
            self.state
                .source_manifest
                .insert(source_doc.doc.id.clone(), source_doc.version);
            added += 1;
        }
        self.rebuild_prototypes();

        Ok(added)
    }

    /// Refresh the index without forcing a full rebuild when the source corpus only changed
    /// incrementally.
    pub fn refresh_from_memory(&mut self, db: &Db, limit: usize) -> Result<usize> {
        if self.needs_rebuild()
            || self.state.source_manifest.is_empty()
            || self.state.source_manifest.len() != self.state.index.len()
            || self
                .state
                .source_manifest
                .keys()
                .any(|doc_id| !self.state.index.contains_key(doc_id))
        {
            return self.rebuild_from_memory(db, limit);
        }

        let docs = collect_memory_docs(db, limit)?;
        let latest_manifest: HashMap<String, String> = docs
            .iter()
            .map(|entry| (entry.doc.id.clone(), entry.version.clone()))
            .collect();
        if latest_manifest == self.state.source_manifest {
            return Ok(0);
        }

        let latest_ids: HashSet<_> = latest_manifest.keys().cloned().collect();
        let stale_ids: Vec<_> = self
            .state
            .source_manifest
            .keys()
            .filter(|doc_id| !latest_ids.contains(*doc_id))
            .cloned()
            .collect();

        let mut changed = 0usize;
        for doc_id in stale_ids {
            if self.remove_doc(&doc_id) {
                changed += 1;
            }
        }

        for source_doc in docs {
            let current_version = self
                .state
                .source_manifest
                .get(&source_doc.doc.id)
                .map(String::as_str);
            if current_version == Some(source_doc.version.as_str()) {
                continue;
            }
            self.upsert_doc(&source_doc.doc, &source_doc.version);
            changed += 1;
        }

        if changed > 0 {
            self.rebuild_prototypes();
        }
        Ok(changed)
    }

    fn remove_doc(&mut self, doc_id: &str) -> bool {
        let Some(tf) = self.state.index.remove(doc_id) else {
            self.state.metadata.remove(doc_id);
            self.state.semantic_index.remove(doc_id);
            self.state.source_manifest.remove(doc_id);
            return false;
        };

        for term in tf.keys() {
            let mut remove_term = false;
            if let Some(df) = self.state.df.get_mut(term) {
                *df = df.saturating_sub(1);
                remove_term = *df == 0;
            }
            if remove_term {
                self.state.df.remove(term);
            }
        }

        self.state.metadata.remove(doc_id);
        self.state.semantic_index.remove(doc_id);
        self.state.source_manifest.remove(doc_id);
        self.state.total_docs = self.state.total_docs.saturating_sub(1);
        self.dirty = true;
        true
    }

    fn upsert_doc(&mut self, doc: &EmbeddingDoc, version: &str) {
        let _ = self.remove_doc(&doc.id);
        self.add(doc);
        self.state
            .source_manifest
            .insert(doc.id.clone(), version.to_string());
    }

    /// Add a document to the index.
    pub fn add(&mut self, doc: &EmbeddingDoc) {
        if self.state.index.len() >= MAX_INDEX {
            return; // capacity guard
        }
        if self.state.semantic_backend.is_empty() {
            self.state.semantic_backend = current_semantic_backend_id();
        }
        if self.state.semantic_dim == 0 {
            self.state.semantic_dim = current_semantic_dim();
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
        let query_family = representation_family_for_text(text);
        let tokens = tokenize_enriched(text, query_family);
        let tf = term_frequency(&tokens);
        let query_vec = self.tfidf_vector(&tf);
        let query_norm = l2_norm(&query_vec);
        let query_semantic = semantic_projection(text, query_family);
        let dense_backend = self.state.semantic_backend.starts_with("dense:");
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
                    .filter(|doc_semantic| doc_semantic.len() == query_semantic.len())
                    .map(|doc_semantic| dense_cosine(&query_semantic, doc_semantic))
                    .or_else(|| {
                        self.state.metadata.get(id).map(|meta| {
                            let fallback = fallback_semantic_projection(
                                &meta.snippet,
                                &meta.representation_family,
                            );
                            dense_cosine(&query_semantic, &fallback)
                        })
                    })
                    .unwrap_or(0.0);
                let sim = if dense_backend {
                    (lexical_sim * 0.42) + (semantic_sim * 0.58)
                } else {
                    (lexical_sim * 0.68) + (semantic_sim * 0.32)
                };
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
            "semantic_backend": if self.state.semantic_backend.is_empty() {
                "unknown"
            } else {
                self.state.semantic_backend.as_str()
            },
            "semantic_dim": self.state.semantic_dim,
            "dense_embedder_available": dense_embedder_available(),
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

fn collect_memory_docs(db: &Db, limit: usize) -> Result<Vec<MemorySourceDoc>> {
    let mut docs = Vec::new();

    let mut stmt = db.conn().prepare_cached(
        "SELECT domain, subject, predicate, value, confidence, evidence_for, evidence_against, updated_at
         FROM facts
         ORDER BY confidence DESC, updated_at DESC
         LIMIT ?1",
    )?;
    let fact_docs = stmt
        .query_map(params![limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, f64>(4)?,
                row.get::<_, i64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, String>(7)?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    for (
        domain,
        subject,
        predicate,
        value,
        confidence,
        evidence_for,
        evidence_against,
        updated_at,
    ) in fact_docs
    {
        let learning_value = fact_learning_value(confidence, evidence_for, evidence_against);
        let transfer_value = fact_transfer_value(confidence, evidence_for);
        let raw_text = format!(
            "{subject} {predicate} {value} __meta_learning_value={learning_value:.3} __meta_transfer_value={transfer_value:.3}"
        );
        let Some((text, meta)) = raw_text.split_once(" __meta_learning_value=") else {
            continue;
        };
        let Some(compact) = compact_grounded_claim(text) else {
            continue;
        };
        let text = format!("{compact} __meta_learning_value={meta}");
        let doc = EmbeddingDoc {
            id: format!("fact::{domain}::{subject}::{predicate}"),
            domain,
            text,
            source_kind: format!("fact::{learning_value:.3}::{transfer_value:.3}"),
            representation_family: "grounded".into(),
        };
        docs.push(MemorySourceDoc {
            version: memory_doc_version(&updated_at, &doc),
            doc,
        });
    }

    let mut stmt = db.conn().prepare_cached(
        "SELECT artifact_key, domain, source_kind, title, payload_json,
                priority_boost, reused_in_solving, heldout_target_wins, heldout_target_tests,
                free_solve_gain, updated_at
         FROM acquisition_artifacts
         WHERE verified = 1
         ORDER BY updated_at DESC
         LIMIT ?1",
    )?;
    let artifact_docs = stmt
        .query_map(params![limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, f64>(5)?,
                row.get::<_, i64>(6)?,
                row.get::<_, i64>(7)?,
                row.get::<_, i64>(8)?,
                row.get::<_, f64>(9)?,
                row.get::<_, String>(10)?,
            ))
        })?
        .collect::<std::result::Result<Vec<_>, _>>()?;

    for (
        artifact_key,
        domain,
        source_kind,
        title,
        payload,
        priority_boost,
        reused_in_solving,
        heldout_target_wins,
        heldout_target_tests,
        free_solve_gain,
        updated_at,
    ) in artifact_docs
    {
        let learning_value = artifact_learning_value(
            priority_boost,
            reused_in_solving,
            heldout_target_wins,
            heldout_target_tests,
            free_solve_gain,
        );
        let transfer_value =
            artifact_transfer_value(heldout_target_wins, heldout_target_tests, reused_in_solving);
        let raw_text = format!(
            "{title} {payload} __meta_learning_value={learning_value:.3} __meta_transfer_value={transfer_value:.3}"
        );
        let Some((text, meta)) = raw_text.split_once(" __meta_learning_value=") else {
            continue;
        };
        let Some(compact) = compact_grounded_claim(text) else {
            continue;
        };
        let text = format!("{compact} __meta_learning_value={meta}");
        let doc = EmbeddingDoc {
            id: format!("artifact::{domain}::{artifact_key}"),
            domain,
            text,
            source_kind: format!("{source_kind}::{learning_value:.3}::{transfer_value:.3}"),
            representation_family: representation_family_for_source(&source_kind).into(),
        };
        docs.push(MemorySourceDoc {
            version: memory_doc_version(&updated_at, &doc),
            doc,
        });
    }

    Ok(docs)
}

fn memory_doc_version(updated_at: &str, doc: &EmbeddingDoc) -> String {
    format!(
        "{updated_at}:{}:{}",
        stable_hash(&doc.text),
        stable_hash(&doc.source_kind)
    )
}

impl DenseEmbedder {
    fn load() -> Result<Self> {
        let api = HfApi::new().context("initializing Hugging Face API client")?;
        let repo = api.model(DENSE_MODEL_ID.to_string());
        let config_path = repo
            .get("config.json")
            .with_context(|| format!("downloading {DENSE_MODEL_ID} config.json"))?;
        let tokenizer_path = repo
            .get("tokenizer.json")
            .with_context(|| format!("downloading {DENSE_MODEL_ID} tokenizer.json"))?;
        let weights_path = repo
            .get("model.safetensors")
            .with_context(|| format!("downloading {DENSE_MODEL_ID} model.safetensors"))?;
        let config: BertConfig = serde_json::from_str(
            &std::fs::read_to_string(&config_path)
                .with_context(|| format!("reading {}", config_path.display()))?,
        )
        .context("parsing MiniLM config")?;
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|err| anyhow::anyhow!(err.to_string()))
            .with_context(|| format!("loading tokenizer from {}", tokenizer_path.display()))?;
        let (device, device_label) = select_dense_device();
        let backend_id = format!("dense:all-minilm-l6-v2:{device_label}");
        let vb =
            unsafe { VarBuilder::from_mmaped_safetensors(&[weights_path], BERT_DTYPE, &device) }
                .context("loading MiniLM safetensors")?;
        let model = BertModel::load(vb, &config).context("building MiniLM encoder")?;
        tracing::info!(
            model = DENSE_MODEL_ID,
            dim = DENSE_SEMANTIC_DIM,
            device = device_label,
            backend = %backend_id,
            "dense embedder ready"
        );
        Ok(Self {
            tokenizer,
            model,
            device,
            model_id: DENSE_MODEL_ID.to_string(),
            backend_id,
        })
    }

    fn embed(&self, text: &str, representation_family: &str) -> Result<Vec<f64>> {
        let encoding = self
            .tokenizer
            .encode(dense_embedding_text(text, representation_family), true)
            .map_err(|err| anyhow::anyhow!(err.to_string()))
            .context("tokenizing dense embedding input")?;

        let mut input_ids = encoding.get_ids().to_vec();
        let mut token_type_ids = encoding.get_type_ids().to_vec();
        let mut attention_mask = encoding.get_attention_mask().to_vec();
        if input_ids.is_empty() {
            return Ok(fallback_semantic_projection(text, representation_family));
        }
        let max_len = DENSE_MAX_SEQ_LEN.min(input_ids.len());
        input_ids.truncate(max_len);
        token_type_ids.truncate(max_len);
        attention_mask.truncate(max_len);
        if token_type_ids.len() != input_ids.len() {
            token_type_ids = vec![0; input_ids.len()];
        }
        if attention_mask.len() != input_ids.len() {
            attention_mask = vec![1; input_ids.len()];
        }

        let input_ids = Tensor::new(input_ids.as_slice(), &self.device)?
            .unsqueeze(0)
            .context("building dense input ids tensor")?;
        let token_type_ids = Tensor::new(token_type_ids.as_slice(), &self.device)?
            .unsqueeze(0)
            .context("building dense token types tensor")?;
        let attention_mask_tensor = Tensor::new(attention_mask.as_slice(), &self.device)?
            .unsqueeze(0)
            .context("building dense attention mask tensor")?;
        let hidden_states = self
            .model
            .forward(&input_ids, &token_type_ids, Some(&attention_mask_tensor))
            .with_context(|| format!("running dense embedder {}", self.model_id))?;
        let hidden_states = hidden_states
            .to_vec3::<f32>()
            .context("materializing dense hidden states")?;
        let seq = hidden_states
            .first()
            .context("dense hidden states missing batch item")?;
        let mut pooled = vec![0.0f64; DENSE_SEMANTIC_DIM];
        let mut token_count = 0.0f64;
        for (token_vec, &mask) in seq.iter().zip(attention_mask.iter()) {
            if mask == 0 {
                continue;
            }
            token_count += 1.0;
            for (slot, value) in pooled.iter_mut().zip(token_vec.iter()) {
                *slot += *value as f64;
            }
        }
        if token_count <= 0.0 {
            return Ok(fallback_semantic_projection(text, representation_family));
        }
        for value in &mut pooled {
            *value /= token_count;
        }
        let norm = dense_l2_norm(&pooled);
        if norm > 1e-9 {
            for value in &mut pooled {
                *value /= norm;
            }
        }
        Ok(pooled)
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
    if let Some(embedder) = shared_dense_embedder() {
        if let Ok(guard) = embedder.lock() {
            if let Ok(embedding) = guard.embed(text, representation_family) {
                return embedding;
            }
        }
    }
    fallback_semantic_projection(text, representation_family)
}

fn fallback_semantic_projection(text: &str, representation_family: &str) -> Vec<f64> {
    let mut out = vec![0.0; FALLBACK_SEMANTIC_DIM];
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

fn current_semantic_backend_id() -> String {
    shared_dense_embedder()
        .and_then(|embedder| embedder.lock().ok().map(|guard| guard.backend_id.clone()))
        .unwrap_or_else(|| "fallback:semantic_projection_v3".to_string())
}

fn current_semantic_dim() -> usize {
    if dense_embedder_available() {
        DENSE_SEMANTIC_DIM
    } else {
        FALLBACK_SEMANTIC_DIM
    }
}

fn dense_embedder_available() -> bool {
    shared_dense_embedder().is_some()
}

fn shared_dense_embedder() -> Option<&'static Mutex<DenseEmbedder>> {
    DENSE_EMBEDDER
        .get_or_init(|| {
            if dense_embedder_disabled() {
                return None;
            }
            match DenseEmbedder::load() {
                Ok(embedder) => Some(Mutex::new(embedder)),
                Err(err) => {
                    tracing::warn!(error = ?err, model = DENSE_MODEL_ID, "dense embedder unavailable; using fallback projection");
                    None
                }
            }
        })
        .as_ref()
}

fn select_dense_device() -> (Device, &'static str) {
    #[cfg(target_os = "macos")]
    {
        if candle_core::utils::metal_is_available() && !dense_embedder_force_cpu() {
            match Device::new_metal(0) {
                Ok(device) => return (device, "metal"),
                Err(err) => {
                    tracing::warn!(error = ?err, "failed to initialize metal dense embedder; falling back to cpu");
                }
            }
        }
    }
    (Device::Cpu, "cpu")
}

fn dense_embedder_disabled() -> bool {
    if cfg!(test) {
        return true;
    }
    std::env::var("SARE_DISABLE_DENSE_EMBEDDER")
        .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

fn dense_embedder_force_cpu() -> bool {
    std::env::var("SARE_FORCE_CPU_DENSE_EMBEDDER")
        .map(|value| matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on"))
        .unwrap_or(false)
}

fn dense_embedding_text(text: &str, representation_family: &str) -> String {
    let mut context_lines = vec![format!("representation family: {representation_family}")];
    let aliases = semantic_alias_tokens(text, representation_family);
    if !aliases.is_empty() {
        context_lines.push(format!("semantic aliases: {}", aliases.join(" ")));
    }
    let frames = abstract_frame_tokens(&text.to_ascii_lowercase(), representation_family)
        .into_iter()
        .map(|token| token.trim_start_matches("frame:").replace('_', " "))
        .collect::<Vec<_>>();
    if !frames.is_empty() {
        context_lines.push(format!("abstract frames: {}", frames.join(", ")));
    }
    format!("{text}\n{}", context_lines.join("\n"))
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
    use sare_memory::{ArtifactRecord, Fact, WorldModelRepo};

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

    #[test]
    fn refresh_from_memory_noops_when_manifest_unchanged() {
        let db = Db::open_in_memory().unwrap();
        let world = WorldModelRepo::new(&db);
        world
            .upsert_fact(&Fact {
                domain: "physics".into(),
                subject: "pressure".into(),
                predicate: "raises".into(),
                value: "flow resistance".into(),
                key: String::new(),
                confidence: 0.9,
                trust: 0.9,
                evidence_for: 3,
                evidence_against: 0,
                strength: "strong".into(),
                valid_until: None,
                source: "test".into(),
            })
            .unwrap();

        let mut index = EmbeddingsIndex::new();
        let first = index.rebuild_from_memory(&db, 64).unwrap();
        let second = index.refresh_from_memory(&db, 64).unwrap();

        assert_eq!(first, 1);
        assert_eq!(second, 0);
        assert_eq!(index.total_docs(), 1);
    }

    #[test]
    fn refresh_from_memory_updates_changed_fact_without_full_reset() {
        let db = Db::open_in_memory().unwrap();
        let world = WorldModelRepo::new(&db);
        world
            .upsert_fact(&Fact {
                domain: "technology".into(),
                subject: "queue depth".into(),
                predicate: "signals".into(),
                value: "load".into(),
                key: String::new(),
                confidence: 0.8,
                trust: 0.8,
                evidence_for: 2,
                evidence_against: 0,
                strength: "moderate".into(),
                valid_until: None,
                source: "test".into(),
            })
            .unwrap();

        let mut index = EmbeddingsIndex::new();
        index.rebuild_from_memory(&db, 64).unwrap();
        let original_manifest = index.state.source_manifest.clone();

        world
            .upsert_fact(&Fact {
                domain: "technology".into(),
                subject: "queue depth".into(),
                predicate: "signals".into(),
                value: "backpressure".into(),
                key: String::new(),
                confidence: 0.85,
                trust: 0.85,
                evidence_for: 3,
                evidence_against: 0,
                strength: "strong".into(),
                valid_until: None,
                source: "test".into(),
            })
            .unwrap();

        let changed = index.refresh_from_memory(&db, 64).unwrap();
        let doc_id = "fact::technology::queue depth::signals";
        let snippet = &index.state.metadata.get(doc_id).unwrap().snippet;

        assert_eq!(changed, 1);
        assert_ne!(index.state.source_manifest, original_manifest);
        assert!(snippet.contains("backpressure"));
        assert!(!snippet.contains("load"));
    }

    #[test]
    fn refresh_from_memory_removes_deleted_artifacts() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: "artifact-1".into(),
            domain: "technology".into(),
            source_kind: "book_ingest".into(),
            source_locator: "test".into(),
            title: "Retry loops stabilize transient failures".into(),
            verified: true,
            priority_boost: 0.4,
            reused_in_solving: 1,
            heldout_target_wins: 1,
            heldout_target_tests: 1,
            free_solve_gain: 0.1,
            payload: serde_json::json!({"summary": "retry with backoff avoids overload"}),
        })
        .unwrap();

        let mut index = EmbeddingsIndex::new();
        index.rebuild_from_memory(&db, 64).unwrap();
        assert_eq!(index.total_docs(), 1);

        db.conn()
            .execute(
                "DELETE FROM acquisition_artifacts WHERE artifact_key = ?1",
                ["artifact-1"],
            )
            .unwrap();

        let changed = index.refresh_from_memory(&db, 64).unwrap();
        assert_eq!(changed, 1);
        assert_eq!(index.total_docs(), 0);
        assert!(index.state.index.is_empty());
    }
}
