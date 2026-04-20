//! Importer for `data/memory/algorithm_selector.json` → `algorithm_selector_winrates` table.
//!
//! Expected JSON shape:
//! ```json
//! {"beam":{"algebra":{"wins":10,"attempts":15}}, "mcts":{"logic":{"wins":5,"attempts":8}}}
//! ```
//! or a flat list:
//! ```json
//! [{"task":"algebra","strategy":"beam","wins":10,"attempts":15}]
//! ```

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs;
use std::path::Path;

#[derive(Debug, Deserialize)]
struct FlatRecord {
    task: String,
    strategy: String,
    #[serde(default)]
    wins: i64,
    #[serde(default)]
    attempts: i64,
}

/// Import `algorithm_selector.json` into `algorithm_selector_winrates`.
/// Supports both nested (strategy → task → {wins,attempts}) and flat-list layouts.
pub fn import_algorithm_selector(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing algorithm_selector.json");

    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let raw: Value = serde_json::from_str(&text).context("parse algorithm_selector.json")?;

    let mut records: Vec<FlatRecord> = Vec::new();

    if let Value::Array(arr) = &raw {
        // Flat format
        for item in arr {
            if let Ok(r) = serde_json::from_value::<FlatRecord>(item.clone()) {
                records.push(r);
            }
        }
    } else if let Value::Object(map) = &raw {
        // Nested format: strategy → task → {wins, attempts}
        for (strategy, tasks) in map {
            if let Value::Object(task_map) = tasks {
                for (task, stats) in task_map {
                    let wins = stats.get("wins").and_then(Value::as_i64).unwrap_or(0);
                    let attempts = stats.get("attempts").and_then(Value::as_i64).unwrap_or(0);
                    records.push(FlatRecord {
                        task: task.clone(),
                        strategy: strategy.clone(),
                        wins,
                        attempts,
                    });
                }
            }
        }
    }

    let mut section = SectionReport {
        name: "algorithm_selector_winrates".into(),
        ..Default::default()
    };

    let conn = db.conn();
    let mut stmt = conn.prepare(
        "INSERT INTO algorithm_selector_winrates (task, strategy, wins, attempts) VALUES (?1,?2,?3,?4)
         ON CONFLICT(task, strategy) DO UPDATE SET wins=excluded.wins, attempts=excluded.attempts, updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')"
    )?;

    for r in &records {
        section.seen += 1;
        match stmt.execute(rusqlite::params![r.task, r.strategy, r.wins, r.attempts]) {
            Ok(n) => section.imported += n,
            Err(e) => {
                tracing::trace!(error=%e, "selector row skip");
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
    fn imports_nested_format() {
        let json = r#"{"beam":{"algebra":{"wins":10,"attempts":15}},"mcts":{"logic":{"wins":5,"attempts":8}}}"#;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_algorithm_selector(f.path(), &db).unwrap();
        assert_eq!(report.records_imported, 2);
    }

    #[test]
    fn imports_flat_format() {
        let json = r#"[{"task":"algebra","strategy":"beam","wins":3,"attempts":5}]"#;
        let mut f = tempfile::NamedTempFile::new().unwrap();
        write!(f, "{json}").unwrap();
        f.flush().unwrap();
        let db = Db::open_in_memory().unwrap();
        let report = import_algorithm_selector(f.path(), &db).unwrap();
        assert_eq!(report.records_imported, 1);
    }
}
