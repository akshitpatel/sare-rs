use crate::graph::Graph;
use dashmap::DashMap;
use serde::{Deserialize, Serialize};
use std::sync::atomic::{AtomicUsize, Ordering};

/// A cached resolution pathway for a solved sub-graph schema.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CacheEntry {
    pub proof_steps: Vec<String>,
}

/// Runtime statistics for the schema matcher.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SchemaStats {
    pub cached_schemas: usize,
    pub hits: usize,
    pub misses: usize,
    pub hit_rate: f64,
}

/// Matches graph operator-tree structures structurally to bypass redundant search branches.
///
/// Ports the Python `SchemaMatcher` class. Uses a concurrent `DashMap` and strips
/// scalar literal constants into generic `FLOAT` or `INT` tokens.
pub struct SchemaMatcher {
    cache: DashMap<[u8; 32], CacheEntry>,
    hits: AtomicUsize,
    misses: AtomicUsize,
    max_schemas: usize,
}

impl Default for SchemaMatcher {
    fn default() -> Self {
        Self {
            cache: DashMap::new(),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            max_schemas: 5000,
        }
    }
}

impl SchemaMatcher {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_max_schemas(max: usize) -> Self {
        Self {
            cache: DashMap::new(),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
            max_schemas: max,
        }
    }

    /// Computes a structural fingerprint hashing invariant of specific scalar strings.
    pub fn structural_hash(&self, graph: &Graph) -> [u8; 32] {
        let mut labels = Vec::with_capacity(graph.node_count());

        for node in graph.nodes() {
            let mut normalized = node.label.clone();

            // Normalize numbers exactly like the Python regex logic efficiently.
            if normalized.parse::<f64>().is_ok() {
                if normalized.contains('.') {
                    normalized = "FLOAT".to_string();
                } else {
                    normalized = "INT".to_string();
                }
            }

            labels.push(normalized);
        }

        // Sorting nodes ensures structural isomorphism regardless of node ID allocations.
        labels.sort();
        let fingerprint = labels.join("|");

        *blake3::hash(fingerprint.as_bytes()).as_bytes()
    }

    /// Retrieve a cached transform sequence if this graph structure has been solved before.
    pub fn match_graph(&self, graph: &Graph) -> Option<Vec<String>> {
        let hash = self.structural_hash(graph);
        if let Some(entry) = self.cache.get(&hash) {
            self.hits.fetch_add(1, Ordering::Relaxed);
            Some(entry.proof_steps.clone())
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
            None
        }
    }

    /// Insert a successfully solved graph and its transformation proof.
    pub fn record(&self, graph: &Graph, proof_steps: Vec<String>) {
        let hash = self.structural_hash(graph);
        self.cache.insert(hash, CacheEntry { proof_steps });

        // Lazy concurrent bounds enforcement (Python relied on a hard cap of 5000).
        if self.cache.len() > self.max_schemas {
            // Drop a chunk pseudo-randomly for simplicity instead of strict LRU overhead.
            let to_evict = self.cache.len() - (self.max_schemas - 1000);
            let mut dropped = 0;
            self.cache.retain(|_, _| {
                if dropped < to_evict {
                    dropped += 1;
                    false
                } else {
                    true
                }
            });
        }
    }

    pub fn stats(&self) -> SchemaStats {
        let h = self.hits.load(Ordering::Relaxed);
        let m = self.misses.load(Ordering::Relaxed);
        let total = h + m;
        let rate = if total > 0 {
            h as f64 / total as f64
        } else {
            0.0
        };

        SchemaStats {
            cached_schemas: self.cache.len(),
            hits: h,
            misses: m,
            hit_rate: (rate * 1000.0).round() / 1000.0, // Format to 3 precision like Python
        }
    }

    /// Load existing serialization map (e.g. from SQLite or JSON).
    pub fn load_state(&self, state: std::collections::HashMap<[u8; 32], CacheEntry>) {
        for (k, v) in state {
            self.cache.insert(k, v);
        }
    }

    /// Dump memory contents for persistence handling above primitive layers.
    pub fn dump_state(&self) -> std::collections::HashMap<[u8; 32], CacheEntry> {
        let mut map = std::collections::HashMap::with_capacity(self.cache.len());
        for entry in self.cache.iter() {
            map.insert(*entry.key(), entry.value().clone());
        }
        map
    }
}
