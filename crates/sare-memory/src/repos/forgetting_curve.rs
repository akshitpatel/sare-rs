use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryCurveItem {
    pub item_id: String,
    pub item_type: String,
    pub domain: String,
    pub strength: f64,
    pub stability: f64,
    pub leitner_box: i64,
    pub review_count: i64,
    pub last_reviewed: f64,
    pub registered_at: f64,
    pub due_at: f64,
}

pub struct ForgettingCurveRepo<'a> {
    db: &'a mut crate::Db,
}

impl<'a> ForgettingCurveRepo<'a> {
    pub fn new(db: &'a mut crate::Db) -> Self {
        Self { db }
    }

    pub fn upsert_item(&self, item: &MemoryCurveItem) -> Result<()> {
        self.db.conn().execute(
            "INSERT OR REPLACE INTO memory_curve_items 
             (item_id, item_type, domain, strength, stability, leitner_box, review_count, last_reviewed, registered_at, due_at) 
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
             params![
                item.item_id,
                item.item_type,
                item.domain,
                item.strength,
                item.stability,
                item.leitner_box,
                item.review_count,
                item.last_reviewed,
                item.registered_at,
                item.due_at
             ]
        )?;
        Ok(())
    }

    pub fn get_due_items(
        &self,
        current_time: f64,
        threshold: f64,
        limit: usize,
    ) -> Result<Vec<MemoryCurveItem>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT item_id, item_type, domain, strength, stability, leitner_box, review_count, last_reviewed, registered_at, due_at 
             FROM memory_curve_items 
             WHERE due_at <= ?1 OR strength < ?2 
             ORDER BY strength ASC LIMIT ?3"
        )?;

        let items = stmt.query_map(params![current_time, threshold, limit], |row| {
            Ok(MemoryCurveItem {
                item_id: row.get(0)?,
                item_type: row.get(1)?,
                domain: row.get(2)?,
                strength: row.get(3)?,
                stability: row.get(4)?,
                leitner_box: row.get(5)?,
                review_count: row.get(6)?,
                last_reviewed: row.get(7)?,
                registered_at: row.get(8)?,
                due_at: row.get(9)?,
            })
        })?;

        let mut out = Vec::new();
        for item in items {
            out.push(item?);
        }
        Ok(out)
    }

    pub fn decay_all(&self, current_time: f64, decay_rate: f64) -> Result<()> {
        self.db.conn().execute(
            "UPDATE memory_curve_items 
             SET strength = MAX(0.0, strength * EXP(-?1 * ((?2 - last_reviewed)/86400.0) / MAX(stability, 0.1))) 
             WHERE (?2 - last_reviewed) > 0.0",
             params![decay_rate, current_time]
        )?;
        Ok(())
    }
}
