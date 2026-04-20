//! `LearnedTransformRepo` — persistence for rules induced by the
//! runtime (Phase 1c).
//!
//! The repo intentionally does *not* know about `sare_core::Pattern` —
//! it stores LHS/RHS as opaque JSON strings. The runtime is the only
//! layer that knows how to parse those back into `Pattern`s and wrap
//! them in `InducedTransform`s for the search loop. That keeps `sare-core`
//! and `sare-memory` decoupled.

use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

use crate::schema::Db;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearnedTransformRow {
    pub id: i64,
    pub transform_id: String,
    pub family: String,
    pub lhs_json: String,
    pub rhs_json: String,
    pub arity: i64,
    pub estimated_delta: f64,
    pub status: String,
    pub support_count: i64,
    pub apply_count: i64,
    pub win_count: i64,
    pub eval_solved_at_promotion: Option<i64>,
    pub eval_solved_baseline: Option<i64>,
    pub provenance_json: String,
    pub created_at: String,
    pub updated_at: String,
}

#[derive(Debug, Clone)]
pub struct NewLearnedTransform {
    pub transform_id: String,
    pub family: String,
    pub lhs_json: String,
    pub rhs_json: String,
    pub arity: i64,
    pub estimated_delta: f64,
    /// Initial status. Inducer should pass `"candidate"`; promotion
    /// transitions to `"active"` only after the eval gate passes.
    pub status: String,
    pub support_count: i64,
    pub provenance_json: String,
}

pub struct LearnedTransformRepo<'a> {
    db: &'a Db,
}

impl<'a> LearnedTransformRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    /// Insert a new candidate. Idempotent on `transform_id`: a duplicate
    /// returns `Ok(existing_id)` without overwriting fields.
    pub fn insert(&self, t: &NewLearnedTransform) -> Result<i64> {
        let conn = self.db.conn();
        if let Some(existing) = self.find_by_transform_id(&t.transform_id)? {
            return Ok(existing.id);
        }
        conn.execute(
            "INSERT INTO learned_transforms
                (transform_id, family, lhs_json, rhs_json, arity,
                 estimated_delta, status, support_count, provenance_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
            params![
                t.transform_id,
                t.family,
                t.lhs_json,
                t.rhs_json,
                t.arity,
                t.estimated_delta,
                t.status,
                t.support_count,
                t.provenance_json,
            ],
        )?;
        Ok(conn.last_insert_rowid())
    }

    pub fn find_by_transform_id(&self, transform_id: &str) -> Result<Option<LearnedTransformRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, transform_id, family, lhs_json, rhs_json, arity,
                    estimated_delta, status, support_count, apply_count, win_count,
                    eval_solved_at_promotion, eval_solved_baseline, provenance_json,
                    created_at, updated_at
             FROM learned_transforms WHERE transform_id = ?1",
        )?;
        let mut rows = stmt.query_map(params![transform_id], row_to_learned)?;
        match rows.next() {
            Some(Ok(r)) => Ok(Some(r)),
            Some(Err(e)) => Err(e.into()),
            None => Ok(None),
        }
    }

    pub fn list_active(&self) -> Result<Vec<LearnedTransformRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, transform_id, family, lhs_json, rhs_json, arity,
                    estimated_delta, status, support_count, apply_count, win_count,
                    eval_solved_at_promotion, eval_solved_baseline, provenance_json,
                    created_at, updated_at
             FROM learned_transforms WHERE status = 'active'
             ORDER BY id ASC",
        )?;
        let rows: Result<Vec<_>, _> = stmt.query_map([], row_to_learned)?.collect();
        Ok(rows?)
    }

    pub fn list_candidates(&self) -> Result<Vec<LearnedTransformRow>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, transform_id, family, lhs_json, rhs_json, arity,
                    estimated_delta, status, support_count, apply_count, win_count,
                    eval_solved_at_promotion, eval_solved_baseline, provenance_json,
                    created_at, updated_at
             FROM learned_transforms WHERE status = 'candidate'
             ORDER BY id ASC",
        )?;
        let rows: Result<Vec<_>, _> = stmt.query_map([], row_to_learned)?.collect();
        Ok(rows?)
    }

    pub fn promote(&self, transform_id: &str, eval_baseline: i64, eval_after: i64) -> Result<()> {
        self.db.conn().execute(
            "UPDATE learned_transforms
             SET status = 'active',
                 eval_solved_baseline = ?2,
                 eval_solved_at_promotion = ?3,
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE transform_id = ?1",
            params![transform_id, eval_baseline, eval_after],
        )?;
        Ok(())
    }

    pub fn demote(&self, transform_id: &str) -> Result<()> {
        self.db.conn().execute(
            "UPDATE learned_transforms
             SET status = 'demoted',
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE transform_id = ?1",
            params![transform_id],
        )?;
        Ok(())
    }
}

fn row_to_learned(row: &rusqlite::Row<'_>) -> rusqlite::Result<LearnedTransformRow> {
    Ok(LearnedTransformRow {
        id: row.get(0)?,
        transform_id: row.get(1)?,
        family: row.get(2)?,
        lhs_json: row.get(3)?,
        rhs_json: row.get(4)?,
        arity: row.get(5)?,
        estimated_delta: row.get(6)?,
        status: row.get(7)?,
        support_count: row.get(8)?,
        apply_count: row.get(9)?,
        win_count: row.get(10)?,
        eval_solved_at_promotion: row.get(11)?,
        eval_solved_baseline: row.get(12)?,
        provenance_json: row.get(13)?,
        created_at: row.get(14)?,
        updated_at: row.get(15)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> NewLearnedTransform {
        NewLearnedTransform {
            transform_id: "induced::test::add_zero".into(),
            family: "induced_algebra".into(),
            lhs_json: "{\"Op\":{\"label\":\"+\",\"children\":[]}}".into(),
            rhs_json: "{\"Var\":0}".into(),
            arity: 1,
            estimated_delta: 0.5,
            status: "candidate".into(),
            support_count: 3,
            provenance_json: "{\"source_episodes\":[]}".into(),
        }
    }

    #[test]
    fn insert_then_find_roundtrip() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearnedTransformRepo::new(&db);
        let id = repo.insert(&sample()).unwrap();
        assert!(id > 0);
        let found = repo
            .find_by_transform_id("induced::test::add_zero")
            .unwrap()
            .unwrap();
        assert_eq!(found.arity, 1);
        assert_eq!(found.status, "candidate");
        assert_eq!(found.support_count, 3);
    }

    #[test]
    fn insert_is_idempotent_on_transform_id() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearnedTransformRepo::new(&db);
        let id1 = repo.insert(&sample()).unwrap();
        let id2 = repo.insert(&sample()).unwrap();
        assert_eq!(id1, id2);
    }

    #[test]
    fn promote_transitions_status_and_records_baseline() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearnedTransformRepo::new(&db);
        repo.insert(&sample()).unwrap();
        repo.promote("induced::test::add_zero", 12, 14).unwrap();
        let row = repo
            .find_by_transform_id("induced::test::add_zero")
            .unwrap()
            .unwrap();
        assert_eq!(row.status, "active");
        assert_eq!(row.eval_solved_baseline, Some(12));
        assert_eq!(row.eval_solved_at_promotion, Some(14));
        assert_eq!(repo.list_active().unwrap().len(), 1);
        assert!(repo.list_candidates().unwrap().is_empty());
    }

    #[test]
    fn demote_moves_to_demoted_status() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearnedTransformRepo::new(&db);
        repo.insert(&sample()).unwrap();
        repo.promote("induced::test::add_zero", 12, 14).unwrap();
        repo.demote("induced::test::add_zero").unwrap();
        let row = repo
            .find_by_transform_id("induced::test::add_zero")
            .unwrap()
            .unwrap();
        assert_eq!(row.status, "demoted");
        assert!(repo.list_active().unwrap().is_empty());
    }
}
