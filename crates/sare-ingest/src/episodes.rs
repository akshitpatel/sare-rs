//! Importer for `data/memory/episodes.jsonl` → `episodes` table.
//!
//! Live schema verified 2026-04-17 — each line is a JSON object with:
//!   problem_id, transform_sequence, energy_trajectory, initial_energy,
//!   final_energy, compute_time_seconds, total_expansions, success
//!
//! The Python schema has no explicit domain or UUID; we default domain to
//! `"unknown"` and generate a deterministic UUID per row so re-imports are
//! idempotent on `(problem, final_energy, initial_energy, line_index)`.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use chrono::Utc;
use sare_memory::{Db, Episode, EpisodesRepo};
use serde::Deserialize;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use uuid::Uuid;

/// Bulk-insert batch size. 5000 is a good sweet spot for rusqlite:
/// larger batches start to slow down per-row due to statement reset cost.
const BATCH_SIZE: usize = 5_000;

/// Namespace UUID for deterministic episode IDs. Fixed constant — do not
/// change, or re-imports stop being idempotent.
const EPISODE_NS: Uuid = Uuid::from_bytes([
    0x5a, 0xbe, 0xf2, 0x10, 0x7e, 0x11, 0x4a, 0x3d, 0x9c, 0x01, 0xe1, 0xde, 0x50, 0x1e, 0x57, 0x71,
]);

#[derive(Debug, Deserialize)]
struct RawEpisode {
    problem_id: Option<String>,
    #[serde(default)]
    transform_sequence: Vec<String>,
    #[serde(default)]
    energy_trajectory: Vec<f64>,
    initial_energy: Option<f64>,
    final_energy: Option<f64>,
    compute_time_seconds: Option<f64>,
    total_expansions: Option<i64>,
    success: Option<bool>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    signature: Option<String>,
}

/// Import `episodes.jsonl` into the given DB. Streams line-by-line so 59 MB
/// files don't blow RAM. Malformed lines are counted and skipped, not fatal.
pub fn import_episodes_jsonl(path: impl AsRef<Path>, db: &mut Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing episodes.jsonl");

    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(file);

    let mut section = SectionReport {
        name: "episodes".into(),
        ..Default::default()
    };
    let mut batch: Vec<Episode> = Vec::with_capacity(BATCH_SIZE);

    for (idx, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(l) => l,
            Err(e) => {
                tracing::warn!(line = idx, error = %e, "read error, skipping");
                section.skipped += 1;
                continue;
            }
        };
        if line.trim().is_empty() {
            continue;
        }
        section.seen += 1;

        let raw: RawEpisode = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                tracing::trace!(line = idx, error = %e, "malformed jsonl row");
                section.skipped += 1;
                continue;
            }
        };

        let problem = raw.problem_id.unwrap_or_default();
        if problem.is_empty() {
            section.skipped += 1;
            continue;
        }

        let ep = Episode {
            uuid: deterministic_uuid(idx, &problem),
            created_at: Utc::now(),
            domain: raw.domain.unwrap_or_else(|| infer_domain(&problem)),
            problem,
            solved: raw.success.unwrap_or(false),
            steps: raw.total_expansions.unwrap_or(0).max(0) as u32,
            final_energy: raw.final_energy,
            transforms: raw.transform_sequence,
            signature: raw.signature,
            metadata: serde_json::json!({
                "initial_energy": raw.initial_energy,
                "compute_time_seconds": raw.compute_time_seconds,
                "energy_trajectory": raw.energy_trajectory,
            }),
        };

        batch.push(ep);
        if batch.len() >= BATCH_SIZE {
            section.imported += flush_batch(db, &batch)?;
            batch.clear();
            if section.imported > 0 && section.imported % 50_000 == 0 {
                tracing::info!(imported = section.imported, "episode import progress");
            }
        }
    }
    if !batch.is_empty() {
        section.imported += flush_batch(db, &batch)?;
    }

    let mut report = ImportReport::default();
    report.add_section(section);
    tracing::info!(
        imported = report.records_imported,
        seen = report.records_seen,
        skipped = report.records_skipped,
        "episodes import complete"
    );
    Ok(report)
}

/// Commit one batch. Duplicate-UUID errors (from re-imports) are absorbed
/// as "already imported" rather than fatal, keeping the operation idempotent.
fn flush_batch(db: &mut Db, batch: &[Episode]) -> Result<usize> {
    match EpisodesRepo::insert_many(db, batch) {
        Ok(n) => Ok(n),
        Err(e) => {
            // A UNIQUE constraint violation means the batch overlaps a previous
            // import — fall back to per-row inserts so non-duplicates still land.
            if is_unique_violation(&e) {
                let repo = EpisodesRepo::new(db);
                let mut inserted = 0;
                for ep in batch {
                    match repo.insert(ep) {
                        Ok(_) => inserted += 1,
                        Err(inner) if is_unique_violation(&inner) => {}
                        Err(inner) => return Err(inner),
                    }
                }
                Ok(inserted)
            } else {
                Err(e)
            }
        }
    }
}

fn is_unique_violation(err: &anyhow::Error) -> bool {
    err.downcast_ref::<rusqlite::Error>()
        .map(|e| {
            matches!(
                e,
                rusqlite::Error::SqliteFailure(
                    rusqlite::ffi::Error {
                        code: rusqlite::ErrorCode::ConstraintViolation,
                        ..
                    },
                    _
                )
            )
        })
        .unwrap_or(false)
}

/// Deterministic UUID from `(line_index, problem)`. Re-running the importer
/// on the same file produces identical UUIDs so the `UNIQUE(uuid)` constraint
/// absorbs duplicates silently.
fn deterministic_uuid(line_index: usize, problem: &str) -> Uuid {
    let name = format!("{line_index}:{problem}");
    Uuid::new_v5(&EPISODE_NS, name.as_bytes())
}

/// Cheap first-pass domain inference from the problem text. Extend as needed.
fn infer_domain(problem: &str) -> String {
    let p = problem.trim();
    if p.is_empty() {
        return "unknown".into();
    }
    // boolean / logic: contains ~, &, |, ∨, ∧ or has pattern like "A op B"
    if p.contains('~')
        || p.contains('¬')
        || p.contains('∧')
        || p.contains('∨')
        || p.contains(" and ")
        || p.contains(" or ")
    {
        return "logic".into();
    }
    // arithmetic/algebra heuristic: contains digits and math operators, no alpha
    let has_alpha = p.chars().any(|c| c.is_ascii_alphabetic());
    let has_digit = p.chars().any(|c| c.is_ascii_digit());
    let has_op = p
        .chars()
        .any(|c| matches!(c, '+' | '-' | '*' | '/' | '^' | '='));
    match (has_alpha, has_digit, has_op) {
        (true, _, true) => "algebra".into(),
        (false, true, true) => "arithmetic".into(),
        _ => "unknown".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_jsonl(lines: &[&str]) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        for line in lines {
            writeln!(f, "{line}").unwrap();
        }
        f.flush().unwrap();
        f
    }

    #[test]
    fn imports_basic_jsonl() {
        let f = write_jsonl(&[
            r#"{"problem_id":"2 + 2","success":true,"final_energy":0.1,"total_expansions":1}"#,
            r#"{"problem_id":"x + 0","success":true,"final_energy":0.0,"transform_sequence":["additive_identity"]}"#,
            r#"{"problem_id":"~(~A)","success":true,"final_energy":0.5}"#,
        ]);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_episodes_jsonl(f.path(), &mut db).unwrap();

        assert_eq!(report.records_seen, 3);
        assert_eq!(report.records_imported, 3);
        assert_eq!(report.records_skipped, 0);

        let repo = EpisodesRepo::new(&db);
        assert_eq!(repo.count().unwrap(), 3);
        assert_eq!(repo.count_by_domain("arithmetic").unwrap(), 1);
        assert_eq!(repo.count_by_domain("algebra").unwrap(), 1);
        assert_eq!(repo.count_by_domain("logic").unwrap(), 1);
    }

    #[test]
    fn rerun_is_idempotent() {
        let f = write_jsonl(&[
            r#"{"problem_id":"a","success":true}"#,
            r#"{"problem_id":"b","success":false}"#,
        ]);
        let mut db = Db::open_in_memory().unwrap();
        let r1 = import_episodes_jsonl(f.path(), &mut db).unwrap();
        let r2 = import_episodes_jsonl(f.path(), &mut db).unwrap();
        assert_eq!(r1.records_imported, 2);
        assert_eq!(r2.records_imported, 0); // all are duplicates
        assert_eq!(EpisodesRepo::new(&db).count().unwrap(), 2);
    }

    #[test]
    fn skips_empty_and_malformed_lines() {
        let f = write_jsonl(&[
            r#"{"problem_id":"good","success":true}"#,
            "",
            "not json at all",
            r#"{"problem_id":"","success":true}"#, // empty problem
            r#"{"problem_id":"also good","success":false}"#,
        ]);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_episodes_jsonl(f.path(), &mut db).unwrap();
        // empty lines don't count; 2 valid + 2 skipped
        assert_eq!(report.records_imported, 2);
        assert_eq!(report.records_skipped, 2);
    }

    #[test]
    fn infer_domain_buckets() {
        assert_eq!(infer_domain("2 + 2"), "arithmetic");
        assert_eq!(infer_domain("x + 0"), "algebra");
        assert_eq!(infer_domain("~(~A)"), "logic");
        assert_eq!(infer_domain("hello world"), "unknown");
        assert_eq!(infer_domain(""), "unknown");
    }

    #[test]
    fn deterministic_uuid_is_stable() {
        let a = deterministic_uuid(42, "x + 0");
        let b = deterministic_uuid(42, "x + 0");
        assert_eq!(a, b);
        let c = deterministic_uuid(43, "x + 0");
        assert_ne!(a, c);
    }

    #[test]
    fn batch_larger_than_batch_size_commits_cleanly() {
        let mut lines = Vec::new();
        for i in 0..(BATCH_SIZE + 100) {
            lines.push(format!(
                r#"{{"problem_id":"p{i}","success":true,"final_energy":0.1}}"#
            ));
        }
        let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
        let f = write_jsonl(&refs);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_episodes_jsonl(f.path(), &mut db).unwrap();
        assert_eq!(report.records_imported, BATCH_SIZE + 100);
        assert_eq!(
            EpisodesRepo::new(&db).count().unwrap(),
            (BATCH_SIZE + 100) as i64
        );
    }
}
