//! Importer for `data/memory/commonsense.json` → `commonsense_facts` table.
//!
//! Schema verified 2026-04-18 — the file is:
//!     { "forward":  { "<subject>": [ ["<relation>", "<object>"], ... ] },
//!       "backward": { "<object>":  [ ["<relation>", "<subject>"], ... ] } }
//!
//! `forward` contains 466k+ subject keys with 611k+ total (subject, relation,
//! object) triples (many duplicates). We import `forward` only; `backward` is
//! the inverse and would duplicate rows. The `UNIQUE(subject, relation,
//! object)` constraint on `commonsense_facts` absorbs the duplicates inside
//! `forward`.
//!
//! Streaming caveat: the file is 43 MB — small enough for one `json::Value`
//! parse, but the loop commits in 10k-row batches so progress shows and WAL
//! stays reasonable.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use rusqlite::params;
use sare_memory::Db;
use serde_json::Value;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;

const BATCH_SIZE: usize = 10_000;

pub fn import_commonsense(path: impl AsRef<Path>, db: &mut Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing commonsense.json");

    let reader =
        BufReader::new(File::open(path).with_context(|| format!("open {}", path.display()))?);
    let root: Value = serde_json::from_reader(reader).context("parse commonsense.json")?;

    let forward = root
        .get("forward")
        .and_then(Value::as_object)
        .context("commonsense.json missing `forward` object")?;

    let mut section = SectionReport {
        name: "commonsense_facts".into(),
        ..Default::default()
    };

    // Batch (subject, relation, object) tuples and INSERT OR IGNORE per batch.
    let mut batch: Vec<(String, String, String)> = Vec::with_capacity(BATCH_SIZE);

    for (subject, rels) in forward.iter() {
        let Some(arr) = rels.as_array() else {
            continue;
        };
        for pair in arr {
            section.seen += 1;
            let Some(parr) = pair.as_array() else {
                section.skipped += 1;
                continue;
            };
            if parr.len() < 2 {
                section.skipped += 1;
                continue;
            }
            let relation = parr[0].as_str().unwrap_or("").to_string();
            let object = parr[1].as_str().unwrap_or("").to_string();
            if relation.is_empty() || object.is_empty() {
                section.skipped += 1;
                continue;
            }
            batch.push((subject.clone(), relation, object));
            if batch.len() >= BATCH_SIZE {
                section.imported += flush(db, &batch)?;
                batch.clear();
                if section.imported > 0 && section.imported % 100_000 == 0 {
                    tracing::info!(imported = section.imported, "commonsense import progress");
                }
            }
        }
    }
    if !batch.is_empty() {
        section.imported += flush(db, &batch)?;
    }

    tracing::info!(
        imported = section.imported,
        seen = section.seen,
        skipped = section.skipped,
        "commonsense import complete"
    );

    let mut report = ImportReport::default();
    report.add_section(section);
    Ok(report)
}

fn flush(db: &mut Db, batch: &[(String, String, String)]) -> Result<usize> {
    let tx = db.conn_mut().transaction()?;
    let mut n = 0usize;
    {
        let mut stmt = tx.prepare(
            "INSERT OR IGNORE INTO commonsense_facts (subject, relation, object)
             VALUES (?1, ?2, ?3)",
        )?;
        for (s, r, o) in batch {
            let rows = stmt.execute(params![s, r, o])?;
            if rows > 0 {
                n += 1;
            }
        }
    }
    tx.commit()?;
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn write_temp_json(v: &Value) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(v.to_string().as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn imports_forward_map() {
        let payload = json!({
            "forward": {
                "fire": [
                    ["HasProperty", "hot"],
                    ["UsedFor", "cooking"],
                    ["RequiredFor", "oxygen"],
                    ["RequiredFor", "oxygen"]
                ],
                "ice": [
                    ["HasProperty", "cold"]
                ]
            },
            "backward": {}
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_commonsense(f.path(), &mut db).unwrap();
        // 5 seen total
        assert_eq!(report.records_seen, 5);
        // Dedupe happens at UNIQUE: "RequiredFor/oxygen" counted once in imported.
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM commonsense_facts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 4);
    }

    #[test]
    fn rerun_is_idempotent() {
        let payload = json!({
            "forward": { "x": [["A", "y"]] }
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        import_commonsense(f.path(), &mut db).unwrap();
        import_commonsense(f.path(), &mut db).unwrap();
        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM commonsense_facts", [], |r| r.get(0))
            .unwrap();
        assert_eq!(count, 1);
    }

    #[test]
    fn fts5_index_is_queryable_after_import() {
        let payload = json!({
            "forward": {
                "fire": [["HasProperty", "hot"], ["UsedFor", "cooking"]]
            }
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        import_commonsense(f.path(), &mut db).unwrap();

        // FTS search for "hot" — should find the fire->HasProperty->hot row.
        let mut stmt = db
            .conn()
            .prepare(
                "SELECT subject, relation, object
                 FROM commonsense_fts
                 WHERE commonsense_fts MATCH ?1",
            )
            .unwrap();
        let rows: Vec<(String, String, String)> = stmt
            .query_map(["hot"], |row| Ok((row.get(0)?, row.get(1)?, row.get(2)?)))
            .unwrap()
            .collect::<Result<Vec<_>, _>>()
            .unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].0, "fire");
    }

    #[test]
    fn skips_malformed_pairs() {
        let payload = json!({
            "forward": {
                "x": [
                    "not an array",
                    ["Partial"],
                    ["", "object"],
                    ["Relation", ""],
                    ["Valid", "target"]
                ]
            }
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_commonsense(f.path(), &mut db).unwrap();
        assert_eq!(report.records_seen, 5);
        assert_eq!(report.records_imported, 1);
        assert!(report.records_skipped >= 4);
    }
}
