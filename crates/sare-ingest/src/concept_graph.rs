//! Importer for `data/memory/concept_graph.json` → `concept_nodes` + `concept_edges` tables.
//!
//! Expected JSON shape:
//! ```json
//! {
//!   "nodes": [{"id":"c1","name":"number","domain":"math","grounded":true}],
//!   "edges": [{"source":"c1","target":"c2","relation":"is_a","weight":0.8}]
//! }
//! ```

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawConceptNode {
    id: String,
    name: String,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    grounded: Option<bool>,
    #[serde(flatten)]
    extra: Value,
}

#[derive(Debug, Deserialize)]
struct RawConceptEdge {
    source: String,
    target: String,
    #[serde(default)]
    relation: Option<String>,
    #[serde(default)]
    weight: Option<f64>,
}

/// Import `concept_graph.json` into `concept_nodes` and `concept_edges`.
pub fn import_concept_graph(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing concept_graph.json");

    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let raw: Value = serde_json::from_str(&text).context("parse concept_graph.json")?;

    let nodes: Vec<RawConceptNode> =
        serde_json::from_value(raw.get("nodes").cloned().unwrap_or(Value::Array(vec![])))
            .unwrap_or_default();

    let edges: Vec<RawConceptEdge> =
        serde_json::from_value(raw.get("edges").cloned().unwrap_or(Value::Array(vec![])))
            .unwrap_or_default();

    let mut nodes_section = SectionReport {
        name: "concept_nodes".into(),
        ..Default::default()
    };
    let mut edges_section = SectionReport {
        name: "concept_edges".into(),
        ..Default::default()
    };

    let conn = db.conn();

    // Import nodes
    {
        let mut stmt = conn.prepare(
            "INSERT OR IGNORE INTO concept_nodes (id, name, domain, grounded, metadata_json) VALUES (?1,?2,?3,?4,?5)"
        )?;
        for node in &nodes {
            nodes_section.seen += 1;
            let dom = node.domain.as_deref().unwrap_or("");
            let grounded = node.grounded.unwrap_or(false) as i32;
            let meta = serde_json::to_string(&node.extra).unwrap_or_else(|_| "{}".into());
            match stmt.execute(rusqlite::params![node.id, node.name, dom, grounded, meta]) {
                Ok(n) => nodes_section.imported += n,
                Err(e) => {
                    tracing::trace!(error=%e, "concept_node skip");
                    nodes_section.skipped += 1;
                }
            }
        }
    }

    // Import edges
    {
        let mut stmt = conn.prepare(
            "INSERT OR IGNORE INTO concept_edges (src, dst, relation, weight) VALUES (?1,?2,?3,?4)",
        )?;
        for edge in &edges {
            edges_section.seen += 1;
            let rel = edge.relation.as_deref().unwrap_or("related");
            let weight = edge.weight.unwrap_or(1.0);
            match stmt.execute(rusqlite::params![edge.source, edge.target, rel, weight]) {
                Ok(n) => edges_section.imported += n,
                Err(e) => {
                    tracing::trace!(error=%e, "concept_edge skip");
                    edges_section.skipped += 1;
                }
            }
        }
    }

    let mut report = ImportReport::default();
    report.add_section(nodes_section);
    report.add_section(edges_section);
    tracing::info!("concept_graph import complete");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn imports_nodes_and_edges() {
        let json = r#"{"nodes":[{"id":"c1","name":"number","domain":"math"}],"edges":[{"source":"c1","target":"c1","relation":"self_ref"}]}"#;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_concept_graph(f.path(), &db).unwrap();
        assert_eq!(report.records_imported, 2);
    }
}
