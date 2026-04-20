//! CorpusProgressRepo — typed access to the `corpus_progress` table.
//!
//! Used by `CorpusManager` (in `sare-ingest`) to persist per-corpus
//! ingestion cursors, ROI counters, and enable/disable policy.

use crate::schema::Db;
use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

/// Full progress record for one corpus.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CorpusProgress {
    pub corpus_id: String,
    pub tier: u8,
    pub enabled: bool,
    pub cursor: Option<String>,
    pub last_import_at: Option<String>,
    pub records_imported: u64,
    pub concepts_promoted: u64,
    pub concepts_blocked: u64,
    pub world_model_delta: u64,
    pub consecutive_low_roi: u32,
    pub config_json: Option<String>,
}

impl CorpusProgress {
    pub fn new(corpus_id: impl Into<String>, tier: u8) -> Self {
        Self {
            corpus_id: corpus_id.into(),
            tier,
            enabled: true,
            cursor: None,
            last_import_at: None,
            records_imported: 0,
            concepts_promoted: 0,
            concepts_blocked: 0,
            world_model_delta: 0,
            consecutive_low_roi: 0,
            config_json: None,
        }
    }

    /// ROI = promoted / (promoted + blocked + 1)
    pub fn roi(&self) -> f64 {
        let denom = (self.concepts_promoted + self.concepts_blocked + 1) as f64;
        self.concepts_promoted as f64 / denom
    }
}

/// Lightweight ROI summary returned by `roi_by_corpus`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusROI {
    pub corpus_id: String,
    pub concepts_promoted: u64,
    pub concepts_blocked: u64,
    pub roi: f64,
    pub consecutive_low_roi: u32,
    pub tier: u8,
}

pub struct CorpusProgressRepo<'a> {
    db: &'a Db,
}

impl<'a> CorpusProgressRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    /// Upsert (insert or replace) a corpus progress record.
    pub fn upsert(&self, p: &CorpusProgress) -> Result<()> {
        self.db
            .conn()
            .prepare_cached(
                "INSERT INTO corpus_progress
                (corpus_id, tier, enabled, cursor, last_import_at,
                 records_imported, concepts_promoted, concepts_blocked,
                 world_model_delta, consecutive_low_roi, config_json, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,strftime('%Y-%m-%dT%H:%M:%fZ','now'))
             ON CONFLICT (corpus_id) DO UPDATE SET
                tier                = excluded.tier,
                enabled             = excluded.enabled,
                cursor              = excluded.cursor,
                last_import_at      = excluded.last_import_at,
                records_imported    = excluded.records_imported,
                concepts_promoted   = excluded.concepts_promoted,
                concepts_blocked    = excluded.concepts_blocked,
                world_model_delta   = excluded.world_model_delta,
                consecutive_low_roi = excluded.consecutive_low_roi,
                config_json         = excluded.config_json,
                updated_at          = strftime('%Y-%m-%dT%H:%M:%fZ','now')",
            )?
            .execute(params![
                p.corpus_id,
                p.tier as i64,
                p.enabled as i64,
                p.cursor,
                p.last_import_at,
                p.records_imported as i64,
                p.concepts_promoted as i64,
                p.concepts_blocked as i64,
                p.world_model_delta as i64,
                p.consecutive_low_roi as i64,
                p.config_json,
            ])?;
        Ok(())
    }

    /// Load all corpus progress rows.
    pub fn load_all(&self) -> Result<Vec<CorpusProgress>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT corpus_id, tier, enabled, cursor, last_import_at,
                    records_imported, concepts_promoted, concepts_blocked,
                    world_model_delta, consecutive_low_roi, config_json
             FROM corpus_progress
             ORDER BY tier ASC, corpus_id ASC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                Ok(CorpusProgress {
                    corpus_id: row.get(0)?,
                    tier: {
                        let v: i64 = row.get(1)?;
                        v as u8
                    },
                    enabled: {
                        let v: i64 = row.get(2)?;
                        v != 0
                    },
                    cursor: row.get(3)?,
                    last_import_at: row.get(4)?,
                    records_imported: {
                        let v: i64 = row.get(5)?;
                        v as u64
                    },
                    concepts_promoted: {
                        let v: i64 = row.get(6)?;
                        v as u64
                    },
                    concepts_blocked: {
                        let v: i64 = row.get(7)?;
                        v as u64
                    },
                    world_model_delta: {
                        let v: i64 = row.get(8)?;
                        v as u64
                    },
                    consecutive_low_roi: {
                        let v: i64 = row.get(9)?;
                        v as u32
                    },
                    config_json: row.get(10)?,
                })
            })?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        Ok(rows)
    }

    /// Fetch a single corpus progress record by id.
    pub fn load_one(&self, corpus_id: &str) -> Result<Option<CorpusProgress>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT corpus_id, tier, enabled, cursor, last_import_at,
                    records_imported, concepts_promoted, concepts_blocked,
                    world_model_delta, consecutive_low_roi, config_json
             FROM corpus_progress WHERE corpus_id = ?1",
        )?;
        let mut rows = stmt.query_map([corpus_id], |row| {
            Ok(CorpusProgress {
                corpus_id: row.get(0)?,
                tier: {
                    let v: i64 = row.get(1)?;
                    v as u8
                },
                enabled: {
                    let v: i64 = row.get(2)?;
                    v != 0
                },
                cursor: row.get(3)?,
                last_import_at: row.get(4)?,
                records_imported: {
                    let v: i64 = row.get(5)?;
                    v as u64
                },
                concepts_promoted: {
                    let v: i64 = row.get(6)?;
                    v as u64
                },
                concepts_blocked: {
                    let v: i64 = row.get(7)?;
                    v as u64
                },
                world_model_delta: {
                    let v: i64 = row.get(8)?;
                    v as u64
                },
                consecutive_low_roi: {
                    let v: i64 = row.get(9)?;
                    v as u32
                },
                config_json: row.get(10)?,
            })
        })?;
        Ok(rows.next().transpose()?)
    }

    /// ROI summary ordered by roi ascending (worst first).
    pub fn roi_by_corpus(&self) -> Result<Vec<CorpusROI>> {
        let all = self.load_all()?;
        let mut out: Vec<CorpusROI> = all
            .into_iter()
            .map(|p| {
                let roi = p.roi();
                CorpusROI {
                    corpus_id: p.corpus_id,
                    concepts_promoted: p.concepts_promoted,
                    concepts_blocked: p.concepts_blocked,
                    roi,
                    consecutive_low_roi: p.consecutive_low_roi,
                    tier: p.tier,
                }
            })
            .collect();
        out.sort_by(|a, b| {
            a.roi
                .partial_cmp(&b.roi)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.corpus_id.cmp(&b.corpus_id))
        });
        Ok(out)
    }

    /// Count total corpus entries.
    pub fn count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM corpus_progress", [], |r| r.get(0))?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::Db;

    #[test]
    fn upsert_and_load_round_trips() {
        let db = Db::open_in_memory().unwrap();
        let repo = CorpusProgressRepo::new(&db);
        let mut p = CorpusProgress::new("tier1::inject", 1);
        p.records_imported = 42;
        p.concepts_promoted = 5;
        p.concepts_blocked = 2;
        repo.upsert(&p).unwrap();

        let loaded = repo.load_one("tier1::inject").unwrap().unwrap();
        assert_eq!(loaded.records_imported, 42);
        assert_eq!(loaded.concepts_promoted, 5);
        assert_eq!(loaded.tier, 1);
    }

    #[test]
    fn upsert_is_idempotent_and_updates() {
        let db = Db::open_in_memory().unwrap();
        let repo = CorpusProgressRepo::new(&db);
        let mut p = CorpusProgress::new("t2::bundle", 2);
        repo.upsert(&p).unwrap();
        p.records_imported = 100;
        p.cursor = Some("file_23".into());
        repo.upsert(&p).unwrap();

        let loaded = repo.load_one("t2::bundle").unwrap().unwrap();
        assert_eq!(loaded.records_imported, 100);
        assert_eq!(loaded.cursor.as_deref(), Some("file_23"));
        assert_eq!(repo.count().unwrap(), 1); // still one row
    }

    #[test]
    fn roi_formula_is_correct() {
        let mut p = CorpusProgress::new("x", 2);
        p.concepts_promoted = 8;
        p.concepts_blocked = 2;
        // roi = 8 / (8 + 2 + 1) = 8/11 ≈ 0.727
        let roi = p.roi();
        assert!((roi - 8.0 / 11.0).abs() < 1e-9);
    }

    #[test]
    fn roi_by_corpus_returns_worst_first() {
        let db = Db::open_in_memory().unwrap();
        let repo = CorpusProgressRepo::new(&db);
        let mut good = CorpusProgress::new("good", 2);
        good.concepts_promoted = 10;
        good.concepts_blocked = 1;
        let mut bad = CorpusProgress::new("bad", 2);
        bad.concepts_promoted = 0;
        bad.concepts_blocked = 10;
        repo.upsert(&good).unwrap();
        repo.upsert(&bad).unwrap();

        let rois = repo.roi_by_corpus().unwrap();
        assert_eq!(rois[0].corpus_id, "bad");
        assert_eq!(rois[1].corpus_id, "good");
    }
}
