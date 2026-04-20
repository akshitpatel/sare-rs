//! Domain Discoverer — ports `python/sare/curiosity/domain_discoverer.py`.
//!
//! Clusters unsolvable problems by expression token patterns.  When a cluster
//! grows large enough the LLM is asked to name the new domain.  Discovered
//! domains are persisted so the curriculum and task-queue can target them.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;

use sare_memory::{Db, EpisodesRepo, LearningRepo};

const MIN_CLUSTER_SIZE: usize = 4;
const MAX_DOMAINS_PER_CYCLE: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DiscoveredDomain {
    pub name: String,
    pub cluster_size: usize,
    pub representative_exprs: Vec<String>,
    pub shared_tokens: Vec<String>,
    pub llm_rationale: String,
    pub discovered_at: String,
}

#[derive(Debug, Clone, Default)]
pub struct DomainDiscoverer;

impl DomainDiscoverer {
    /// Cluster recent failures by shared token vocabulary.
    /// Returns: Vec<(shared_tokens, sample_expressions)> sorted by cluster size desc.
    pub fn cluster_failures(&self, db: &Db) -> Result<Vec<(Vec<String>, Vec<String>)>> {
        let failures = EpisodesRepo::new(db).all_recent_failures(300)?;

        // Only look at problems that failed in domains with < 5 known solves —
        // these are the "unknown territory" expressions.
        let solved_domains: std::collections::HashSet<String> = EpisodesRepo::new(db)
            .recent_successes(500)?
            .into_iter()
            .map(|e| e.domain)
            .collect();

        let unknown: Vec<String> = failures
            .into_iter()
            .filter(|ep| !solved_domains.contains(&ep.domain))
            .map(|ep| ep.problem)
            .collect();

        if unknown.is_empty() {
            return Ok(vec![]);
        }

        // Tokenise each expression into alphabetic tokens (skip operators/numbers).
        let tokenise = |s: &str| -> Vec<String> {
            s.split(|c: char| !c.is_alphabetic())
                .filter(|t| t.len() >= 2)
                .map(|t| t.to_lowercase())
                .collect()
        };

        // Build token → expressions index.
        let mut token_exprs: HashMap<String, Vec<String>> = HashMap::new();
        for expr in &unknown {
            for tok in tokenise(expr) {
                token_exprs.entry(tok).or_default().push(expr.clone());
            }
        }

        // Find token groups that cluster ≥ MIN_CLUSTER_SIZE expressions.
        let mut clusters: Vec<(Vec<String>, Vec<String>)> = Vec::new();
        let mut used_exprs: std::collections::HashSet<String> = std::collections::HashSet::new();

        // Sort tokens by cluster size descending.
        let mut token_list: Vec<(String, Vec<String>)> = token_exprs.into_iter().collect();
        token_list.sort_by(|a, b| b.1.len().cmp(&a.1.len()));

        for (token, exprs) in &token_list {
            let fresh: Vec<String> = exprs
                .iter()
                .filter(|e| !used_exprs.contains(*e))
                .cloned()
                .collect();
            if fresh.len() < MIN_CLUSTER_SIZE {
                continue;
            }
            let sample: Vec<String> = fresh.iter().take(8).cloned().collect();
            for e in &sample {
                used_exprs.insert(e.clone());
            }
            clusters.push((vec![token.clone()], sample));
            if clusters.len() >= MAX_DOMAINS_PER_CYCLE {
                break;
            }
        }

        Ok(clusters)
    }

    /// Run one discovery cycle: cluster failures, ask LLM to name new domains,
    /// persist results.
    pub fn run_discovery_cycle(
        &self,
        db: &Db,
        llm: &crate::llm_bridge::LlmClient,
    ) -> Result<Vec<DiscoveredDomain>> {
        let clusters = self.cluster_failures(db)?;
        if clusters.is_empty() {
            return Ok(vec![]);
        }

        let repo = LearningRepo::new(db);
        let mut discovered = Vec::new();

        for (tokens, exprs) in &clusters {
            let sample_str = exprs.iter().take(5).cloned().collect::<Vec<_>>().join(", ");
            let token_str = tokens.join(", ");
            let prompt = format!(
                "These expressions appear in a symbolic reasoning system but don't fit \
                 known domains (algebra, logic, physics, chemistry, code): [{sample_str}]. \
                 They share vocabulary: [{token_str}]. \
                 Name the domain these belong to in 1–3 words (e.g. 'set theory', 'probability'). \
                 Reply with ONLY the domain name."
            );

            let name = match llm.complete_sync(&prompt) {
                Ok(r) => r.trim().to_lowercase().replace(['"', '\''], ""),
                Err(e) => {
                    tracing::warn!(error = %e, "LLM domain naming failed");
                    format!("discovered_{}", tokens.first().cloned().unwrap_or_default())
                }
            };

            let domain = DiscoveredDomain {
                name: name.clone(),
                cluster_size: exprs.len(),
                representative_exprs: exprs.iter().take(4).cloned().collect(),
                shared_tokens: tokens.clone(),
                llm_rationale: format!(
                    "Cluster of {n} unsolved expressions sharing tokens: {token_str}",
                    n = exprs.len()
                ),
                discovered_at: chrono::Utc::now().to_rfc3339(),
            };
            repo.save_snapshot(&format!("discovered_domain_{name}"), &json!(domain))?;
            discovered.push(domain);
        }

        Ok(discovered)
    }

    /// Load all persisted discovered domains.
    pub fn load_discovered(&self, db: &Db) -> Result<Vec<DiscoveredDomain>> {
        let repo = LearningRepo::new(db);
        let rows = repo.snapshots_with_prefix("discovered_domain_")?;
        let mut domains = Vec::new();
        for row in rows {
            if let Ok(d) = serde_json::from_value::<DiscoveredDomain>(row) {
                domains.push(d);
            }
        }
        Ok(domains)
    }

    pub fn summary_json(&self, db: &Db) -> serde_json::Value {
        let discovered = self.load_discovered(db).unwrap_or_default();
        let clusters = self.cluster_failures(db).unwrap_or_default();
        json!({
            "discovered_domain_count": discovered.len(),
            "pending_clusters": clusters.len(),
            "domains": discovered.iter().map(|d| json!({
                "name": d.name,
                "cluster_size": d.cluster_size,
                "sample": d.representative_exprs.first(),
            })).collect::<Vec<_>>(),
        })
    }
}
