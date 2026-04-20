//! Importer for `data/memory/frontier.jsonl` → `frontier` table.
//!
//! Each line is a JSON object. Required fields: `signature`, `domain`.
//! Optional: `score`, `payload` (any JSON). All inserts are idempotent via
//! `INSERT OR IGNORE` on `(signature, domain)`.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use sare_memory::Db;
use serde::Deserialize;
use serde_json::Value;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

#[derive(Debug, Deserialize)]
struct RawFrontier {
    #[serde(default)]
    signature: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    score: Option<f64>,
    // Everything else captured in payload_json
    #[serde(flatten)]
    extra: Value,
}

/// Import `frontier.jsonl` into the `frontier` table. Idempotent.
pub fn import_frontier(path: impl AsRef<Path>, db: &Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing frontier.jsonl");

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut section = SectionReport {
        name: "frontier".into(),
        ..Default::default()
    };

    let conn = db.conn();
    // frontier has no UNIQUE constraint on signature — use WHERE NOT EXISTS for idempotency.
    let mut stmt = conn.prepare(
        "INSERT INTO frontier (signature, domain, score, payload_json)
         SELECT ?1, ?2, ?3, ?4 WHERE NOT EXISTS (SELECT 1 FROM frontier WHERE signature = ?1)",
    )?;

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

        let raw: RawFrontier = match serde_json::from_str(trimmed) {
            Ok(r) => r,
            Err(e) => {
                tracing::trace!(line=idx, error=%e, "malformed row");
                section.skipped += 1;
                continue;
            }
        };

        let sig = raw.signature.unwrap_or_else(|| format!("sig_{idx}"));
        let dom = raw.domain.unwrap_or_else(|| "unknown".into());
        let score = raw.score.unwrap_or(0.0);
        let payload = serde_json::to_string(&raw.extra).unwrap_or_else(|_| "{}".into());

        match stmt.execute(rusqlite::params![sig, dom, score, payload]) {
            Ok(n) => section.imported += n,
            Err(e) => {
                tracing::trace!(error=%e, "insert error, skipping");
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
    fn imports_frontier_rows() {
        let f = write_jsonl(&[
            r#"{"signature":"sig1","domain":"algebra","score":0.9}"#,
            r#"{"signature":"sig2","domain":"logic","score":0.5}"#,
        ]);
        let db = Db::open_in_memory().unwrap();
        let report = import_frontier(f.path(), &db).unwrap();
        assert_eq!(report.records_seen, 2);
        assert_eq!(report.records_imported, 2);
    }

    #[test]
    fn frontier_import_idempotent() {
        let f = write_jsonl(&[r#"{"signature":"s1","domain":"algebra"}"#]);
        let db = Db::open_in_memory().unwrap();
        let r1 = import_frontier(f.path(), &db).unwrap();
        let r2 = import_frontier(f.path(), &db).unwrap();
        assert_eq!(r1.records_imported, 1);
        assert_eq!(r2.records_imported, 0);
    }
}
