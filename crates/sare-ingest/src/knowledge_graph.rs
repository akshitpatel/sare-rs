//! Importer for `data/memory/knowledge_graph.json` → `kg_triples` table.
//!
//! Expected JSON shape (either form is accepted):
//! ```json
//! {"triples": [{"subject":"A","predicate":"is_a","object":"B","domain":"math","confidence":0.9}]}
//! ```
//! or a top-level array of triple objects.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawTriple {
    subject: String,
    predicate: String,
    object: String,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    confidence: Option<f64>,
}

/// Import `knowledge_graph.json` into `kg_triples`. Idempotent via `UNIQUE(subject, predicate, object)`.
pub fn import_knowledge_graph(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing knowledge_graph.json");

    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let raw: Value = serde_json::from_str(&text).context("parse knowledge_graph.json")?;

    let triples_val = if let Some(arr) = raw.get("triples") {
        arr.clone()
    } else {
        raw.clone()
    };

    let triples: Vec<RawTriple> = serde_json::from_value(triples_val).unwrap_or_default();

    let mut section = SectionReport {
        name: "kg_triples".into(),
        ..Default::default()
    };

    let conn = db.conn();
    let mut stmt = conn.prepare(
        "INSERT OR IGNORE INTO kg_triples (subject, predicate, object, domain, confidence) VALUES (?1,?2,?3,?4,?5)"
    )?;

    for triple in &triples {
        section.seen += 1;
        let dom = triple.domain.as_deref().unwrap_or("");
        let conf = triple.confidence.unwrap_or(0.5);
        match stmt.execute(rusqlite::params![
            triple.subject,
            triple.predicate,
            triple.object,
            dom,
            conf
        ]) {
            Ok(n) => section.imported += n,
            Err(e) => {
                tracing::trace!(error=%e, "kg triple skip");
                section.skipped += 1;
            }
        }
    }

    let mut report = ImportReport::default();
    let imported = section.imported;
    report.add_section(section);
    tracing::info!(imported, "kg_triples import complete");
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn imports_kg_triples() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"{{"triples":[{{"subject":"cat","predicate":"is_a","object":"animal"}}]}}"#
        )
        .unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_knowledge_graph(f.path(), &db).unwrap();
        assert_eq!(report.records_imported, 1);
    }

    #[test]
    fn kg_import_idempotent() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(
            f,
            r#"{{"triples":[{{"subject":"X","predicate":"rel","object":"Y"}}]}}"#
        )
        .unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        import_knowledge_graph(f.path(), &db).unwrap();
        let r2 = import_knowledge_graph(f.path(), &db).unwrap();
        assert_eq!(r2.records_imported, 0, "second import should be no-op");
    }
}
