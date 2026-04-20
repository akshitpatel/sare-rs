//! Importer for `data/memory/learning_quarantine.jsonl` → `quarantine` table.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawQuarantine {
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    reason: Option<String>,
    #[serde(flatten)]
    extra: Value,
}

/// Import `learning_quarantine.jsonl` into the `quarantine` table.
/// No unique constraint on quarantine, so all rows are inserted.
pub fn import_quarantine(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing learning_quarantine.jsonl");

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut section = SectionReport {
        name: "quarantine".into(),
        ..Default::default()
    };

    let conn = db.conn();
    let mut stmt =
        conn.prepare("INSERT INTO quarantine (domain, reason, payload_json) VALUES (?1, ?2, ?3)")?;

    for (idx, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!(line=idx, error=%e, "read error");
                section.skipped += 1;
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        section.seen += 1;

        let raw: RawQuarantine = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                tracing::trace!(line=idx, error=%e, "malformed row");
                section.skipped += 1;
                continue;
            }
        };

        let dom = raw.domain.unwrap_or_else(|| "unknown".into());
        let reason = raw.reason.unwrap_or_else(|| "unspecified".into());
        let payload = serde_json::to_string(&raw.extra).unwrap_or_else(|_| "{}".into());

        match stmt.execute(rusqlite::params![dom, reason, payload]) {
            Ok(n) => section.imported += n,
            Err(e) => {
                tracing::trace!(error=%e, "insert error");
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

    fn write_jsonl(lines: &[&str]) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        for l in lines {
            writeln!(f, "{l}").unwrap();
        }
        f.flush().unwrap();
        f
    }

    #[test]
    fn imports_quarantine_rows() {
        let f = write_jsonl(&[
            r#"{"domain":"algebra","reason":"stuck","problem":"x^2+1"}"#,
            r#"{"domain":"logic","reason":"timeout"}"#,
        ]);
        let db = Db::open_in_memory().unwrap();
        let report = import_quarantine(f.path(), &db).unwrap();
        assert_eq!(report.records_seen, 2);
        assert_eq!(report.records_imported, 2);
    }
}
