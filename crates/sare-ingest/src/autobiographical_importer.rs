//! Importer for `data/memory/autobiographical.json` → `autobiographical_episodes` table.
//!
//! Expected JSON shape:
//! ```json
//! {"episodes": [{"id":"uuid","timestamp":1234.5,"event_type":"solve","domain":"algebra",
//!                "description":"solved x+0","importance":0.7,"related_rules":["add_zero_elim"],
//!                "emotional_valence":0.3}]}
//! ```
//! or a bare array. Each row is idempotent via `INSERT OR IGNORE` on `id` (TEXT PRIMARY KEY).

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;
use uuid::Uuid;

#[derive(Debug, Deserialize)]
struct RawEpisode {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    timestamp: Option<f64>,
    #[serde(default)]
    event_type: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    description: Option<String>,
    #[serde(default)]
    importance: Option<f64>,
    #[serde(default)]
    related_rules: Option<Value>,
    #[serde(default)]
    emotional_valence: Option<f64>,
}

/// Import `autobiographical.json` into `autobiographical_episodes`. Idempotent.
pub fn import_autobiographical(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing autobiographical.json");

    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let raw: Value = serde_json::from_str(&text).context("parse autobiographical.json")?;

    let episodes_val = if let Some(arr) = raw.get("episodes") {
        arr.clone()
    } else {
        raw.clone()
    };
    let episodes: Vec<RawEpisode> = serde_json::from_value(episodes_val).unwrap_or_default();

    let mut section = SectionReport {
        name: "autobiographical_episodes".into(),
        ..Default::default()
    };

    let conn = db.conn();
    let mut stmt = conn.prepare(
        "INSERT OR IGNORE INTO autobiographical_episodes
         (id, timestamp, event_type, domain, description, importance, related_rules, emotional_valence)
         VALUES (?1,?2,?3,?4,?5,?6,?7,?8)"
    )?;

    for ep in &episodes {
        section.seen += 1;
        let id = ep.id.clone().unwrap_or_else(|| Uuid::new_v4().to_string());
        let ts = ep.timestamp.unwrap_or(0.0);
        let evt = ep.event_type.as_deref().unwrap_or("unknown");
        let dom = ep.domain.as_deref().unwrap_or("unknown");
        let desc = ep.description.as_deref().unwrap_or("");
        let importance = ep.importance.unwrap_or(0.5);
        let rules_json = match &ep.related_rules {
            Some(v) => serde_json::to_string(v).unwrap_or_else(|_| "[]".into()),
            None => "[]".into(),
        };
        let valence = ep.emotional_valence.unwrap_or(0.0);

        match stmt.execute(rusqlite::params![
            id, ts, evt, dom, desc, importance, rules_json, valence
        ]) {
            Ok(n) => section.imported += n,
            Err(e) => {
                tracing::trace!(error=%e, "autobio skip");
                section.skipped += 1;
            }
        }
    }

    let mut report = ImportReport::default();
    report.add_section(section);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn imports_autobiographical_episodes() {
        let json = r#"{"episodes":[
            {"id":"e1","timestamp":1000.0,"event_type":"solve","domain":"algebra",
             "description":"solved x","importance":0.8,"related_rules":["add_zero"],"emotional_valence":0.2}
        ]}"#;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_autobiographical(f.path(), &db).unwrap();
        assert_eq!(report.records_imported, 1);
    }

    #[test]
    fn autobiographical_idempotent() {
        let json = r#"[{"id":"e2","timestamp":1.0,"event_type":"rule","domain":"logic","description":"","importance":0.5,"emotional_valence":0.0}]"#;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        import_autobiographical(f.path(), &db).unwrap();
        let r2 = import_autobiographical(f.path(), &db).unwrap();
        assert_eq!(r2.records_imported, 0);
    }
}
