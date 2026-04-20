//! `episodes` table repository — replaces `data/memory/episodes.jsonl`.

use crate::schema::Db;
use anyhow::Result;
use chrono::{DateTime, Utc};
use rusqlite::params;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

/// Minimal row schema. Extra solve fields live in `metadata_json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Episode {
    pub uuid: Uuid,
    pub created_at: DateTime<Utc>,
    pub domain: String,
    pub problem: String,
    pub solved: bool,
    pub steps: u32,
    pub final_energy: Option<f64>,
    pub transforms: Vec<String>,
    pub signature: Option<String>,
    pub metadata: serde_json::Value,
}

impl Episode {
    pub fn new(domain: impl Into<String>, problem: impl Into<String>, solved: bool) -> Self {
        Self {
            uuid: Uuid::new_v4(),
            created_at: Utc::now(),
            domain: domain.into(),
            problem: problem.into(),
            solved,
            steps: 0,
            final_energy: None,
            transforms: Vec::new(),
            signature: None,
            metadata: serde_json::Value::Null,
        }
    }
}

pub struct EpisodesRepo<'a> {
    db: &'a Db,
}

impl<'a> EpisodesRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    /// Insert one episode. For bulk inserts, use `insert_many` under a
    /// single transaction — ~30× faster than per-row commits.
    pub fn insert(&self, ep: &Episode) -> Result<i64> {
        let transforms_json = serde_json::to_string(&ep.transforms)?;
        let metadata_json = serde_json::to_string(&ep.metadata)?;
        let mut stmt = self.db.conn().prepare_cached(
            "INSERT INTO episodes
                (uuid, created_at, domain, problem, solved, steps,
                 final_energy, transforms_json, signature, metadata_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
        )?;
        stmt.execute(params![
            ep.uuid.to_string(),
            ep.created_at.to_rfc3339(),
            ep.domain,
            ep.problem,
            ep.solved as i32,
            ep.steps,
            ep.final_energy,
            transforms_json,
            ep.signature,
            metadata_json,
        ])?;
        Ok(self.db.conn().last_insert_rowid())
    }

    /// Bulk insert under a single transaction. Takes `&mut Db` directly so
    /// the caller doesn't need to hold a mutable repo borrow. Returns the
    /// number of rows inserted. ~30× faster than per-row `insert`.
    pub fn insert_many(db: &mut Db, episodes: &[Episode]) -> Result<usize> {
        let tx = db.conn_mut().transaction()?;
        let mut count = 0usize;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO episodes
                    (uuid, created_at, domain, problem, solved, steps,
                     final_energy, transforms_json, signature, metadata_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            )?;
            for ep in episodes {
                let transforms_json = serde_json::to_string(&ep.transforms)?;
                let metadata_json = serde_json::to_string(&ep.metadata)?;
                stmt.execute(params![
                    ep.uuid.to_string(),
                    ep.created_at.to_rfc3339(),
                    ep.domain,
                    ep.problem,
                    ep.solved as i32,
                    ep.steps,
                    ep.final_energy,
                    transforms_json,
                    ep.signature,
                    metadata_json,
                ])?;
                count += 1;
            }
        }
        tx.commit()?;
        Ok(count)
    }

    pub fn count(&self) -> Result<i64> {
        Ok(self
            .db
            .conn()
            .query_row("SELECT COUNT(*) FROM episodes", [], |r| r.get(0))?)
    }

    pub fn count_by_domain(&self, domain: &str) -> Result<i64> {
        Ok(self.db.conn().query_row(
            "SELECT COUNT(*) FROM episodes WHERE domain = ?1",
            [domain],
            |r| r.get(0),
        )?)
    }

    pub fn recent_failures(&self, domain: &str, limit: i64) -> Result<Vec<Episode>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT uuid, created_at, domain, problem, solved, steps,
                    final_energy, transforms_json, signature, metadata_json
             FROM episodes
             WHERE domain = ?1 AND solved = 0
             ORDER BY id DESC
             LIMIT ?2",
        )?;
        let rows = stmt
            .query_map(params![domain, limit], row_to_episode)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn recent_successes(&self, limit: i64) -> Result<Vec<Episode>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT uuid, created_at, domain, problem, solved, steps,
                    final_energy, transforms_json, signature, metadata_json
             FROM episodes
             WHERE solved = 1
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit], row_to_episode)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn recent_episodes(&self, limit: i64) -> Result<Vec<Episode>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT uuid, created_at, domain, problem, solved, steps,
                    final_energy, transforms_json, signature, metadata_json
             FROM episodes
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit], row_to_episode)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    /// All failures across all domains (used by synthesizer / domain discoverer).
    pub fn all_recent_failures(&self, limit: i64) -> Result<Vec<Episode>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT uuid, created_at, domain, problem, solved, steps,
                    final_energy, transforms_json, signature, metadata_json
             FROM episodes
             WHERE solved = 0
             ORDER BY id DESC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit], row_to_episode)?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    pub fn failure_counts_by_domain(&self, limit: i64) -> Result<Vec<(String, i64)>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT domain, COUNT(*) AS failures
             FROM episodes
             WHERE solved = 0
             GROUP BY domain
             ORDER BY failures DESC, domain ASC
             LIMIT ?1",
        )?;
        let rows = stmt
            .query_map(params![limit], |row| Ok((row.get(0)?, row.get(1)?)))?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }
}

fn row_to_episode(row: &rusqlite::Row<'_>) -> rusqlite::Result<Episode> {
    let uuid_str: String = row.get(0)?;
    let created_str: String = row.get(1)?;
    let transforms_json: String = row.get(7)?;
    let metadata_json: String = row.get(9)?;
    Ok(Episode {
        uuid: Uuid::parse_str(&uuid_str).map_err(|e| {
            rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(e))
        })?,
        created_at: DateTime::parse_from_rfc3339(&created_str)
            .map_err(|e| {
                rusqlite::Error::FromSqlConversionFailure(
                    1,
                    rusqlite::types::Type::Text,
                    Box::new(e),
                )
            })?
            .with_timezone(&Utc),
        domain: row.get(2)?,
        problem: row.get(3)?,
        solved: row.get::<_, i32>(4)? != 0,
        steps: row.get(5)?,
        final_energy: row.get(6)?,
        transforms: serde_json::from_str(&transforms_json).unwrap_or_default(),
        signature: row.get(8)?,
        metadata: serde_json::from_str(&metadata_json).unwrap_or(serde_json::Value::Null),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn insert_and_count() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        let ep = Episode::new("arithmetic", "2 + 2", true);
        repo.insert(&ep).unwrap();
        assert_eq!(repo.count().unwrap(), 1);
        assert_eq!(repo.count_by_domain("arithmetic").unwrap(), 1);
        assert_eq!(repo.count_by_domain("logic").unwrap(), 0);
    }

    #[test]
    fn bulk_insert_roundtrip() {
        let mut db = Db::open_in_memory().unwrap();
        let batch: Vec<Episode> = (0..500)
            .map(|i| Episode::new("logic", format!("p{i}"), i % 3 != 0))
            .collect();
        let n = EpisodesRepo::insert_many(&mut db, &batch).unwrap();
        assert_eq!(n, 500);

        let repo = EpisodesRepo::new(&db);
        assert_eq!(repo.count().unwrap(), 500);
        let failures = repo.recent_failures("logic", 10).unwrap();
        assert!(!failures.is_empty());
        assert!(failures.iter().all(|e| !e.solved && e.domain == "logic"));
    }

    #[test]
    fn uuid_uniqueness_enforced() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        let ep = Episode::new("x", "y", true);
        repo.insert(&ep).unwrap();
        // Re-insert same uuid must fail (UNIQUE constraint).
        assert!(repo.insert(&ep).is_err());
    }

    #[test]
    fn recent_successes_returns_only_solved_rows() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        repo.insert(&Episode::new("logic", "a", true)).unwrap();
        repo.insert(&Episode::new("logic", "b", false)).unwrap();
        let rows = repo.recent_successes(10).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].solved);
    }

    #[test]
    fn recent_episodes_returns_mixed_rows_newest_first() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        repo.insert(&Episode::new("logic", "older", true)).unwrap();
        repo.insert(&Episode::new("physics", "newer", false))
            .unwrap();

        let rows = repo.recent_episodes(10).unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].problem, "newer");
        assert_eq!(rows[1].problem, "older");
    }

    #[test]
    fn failure_counts_are_grouped_by_domain() {
        let db = Db::open_in_memory().unwrap();
        let repo = EpisodesRepo::new(&db);
        repo.insert(&Episode::new("logic", "a", false)).unwrap();
        repo.insert(&Episode::new("logic", "b", false)).unwrap();
        repo.insert(&Episode::new("algebra", "c", false)).unwrap();
        let rows = repo.failure_counts_by_domain(10).unwrap();
        assert_eq!(rows[0], ("logic".into(), 2));
    }
}
