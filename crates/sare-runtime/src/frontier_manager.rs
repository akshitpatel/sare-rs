//! Frontier Manager — Phase 3: Autonomous Learning Autonomy.
//!
//! Manages the persistent pool of failed learning tasks ("The Frontier").
//! Ensures that hard problems are not abandoned but are instead revisited
//! with graded difficulty scaffolding and exponential backoff.

use crate::self_model::SelfModelSnapshot;
use anyhow::Result;
use chrono::{Duration, Utc};
use sare_memory::{Db, FrontierTask, LearningRepo};
use serde_json::json;

pub struct FrontierManager;

impl FrontierManager {
    /// Records a task failure and updates its frontier state.
    /// If the task is already in the frontier, we increment fail_count
    /// and increase the scaffolding level.
    pub fn on_task_failed(db: &Db, task: &FrontierTask) -> Result<()> {
        let repo = LearningRepo::new(db);
        let mut updated = task.clone();

        updated.fail_count += 1;
        updated.last_fail_at = Utc::now();

        // Exponential backoff: 2^fails * 10 minutes
        let backoff_mins = 2i64.pow(updated.fail_count as u32).min(1440) * 10;
        updated.next_retry_at = updated.last_fail_at + Duration::minutes(backoff_mins);

        // Scaffold logic: every 3 failures, we increase the scaffold level.
        // Higher scaffold level might trigger simpler variant generation in the future.
        if updated.fail_count % 3 == 0 {
            updated.scaffold_level += 1;
        }

        repo.upsert_frontier_task(&updated)?;
        Ok(())
    }

    /// Marks a frontier task as solved and removes it from the persistent frontier.
    pub fn on_task_succeeded(db: &Db, task_key: &str) -> Result<()> {
        let repo = LearningRepo::new(db);
        repo.delete_frontier_task(task_key)?;
        Ok(())
    }

    /// Loads and updates a frontier task after a failure.
    pub fn on_task_failed_key(db: &Db, task_key: &str) -> Result<()> {
        let repo = LearningRepo::new(db);
        let Some(task) = repo.frontier_task(task_key)? else {
            return Ok(());
        };
        Self::on_task_failed(db, &task)
    }

    /// Pulls a batch of frontier tasks for the next curriculum cycle.
    pub fn revive_batch(
        db: &Db,
        limit: usize,
        _self_model: &SelfModelSnapshot,
    ) -> Result<Vec<FrontierTask>> {
        let repo = LearningRepo::new(db);
        let tasks = repo.pending_frontier_tasks(limit as i64)?;
        Ok(tasks)
    }

    /// Moves a task from the general repository into the persistent frontier.
    pub fn introduce_to_frontier(db: &Db, task_key: &str) -> Result<()> {
        let repo = LearningRepo::new(db);
        if let Some(task) = repo.learning_task(task_key)? {
            let frontier_task = FrontierTask {
                task_key: task.task_key,
                domain: task.domain,
                expression: task.expression,
                source_kind: task.source_kind,
                artifact_key: Some(task.artifact_key),
                difficulty: 0.5, // default
                fail_count: 1,
                last_fail_at: Utc::now(),
                next_retry_at: Utc::now() + Duration::minutes(10),
                scaffold_level: 0,
                metadata: json!({}),
            };
            repo.upsert_frontier_task(&frontier_task)?;
        }
        Ok(())
    }
}
