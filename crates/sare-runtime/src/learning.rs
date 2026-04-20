//! Core traits for the SARE autonomous learning loops.

use anyhow::Result;
use std::collections::HashMap;

/// An abstracted learning strategy (e.g., free solve, tutorial, hint-driven).
pub trait LearningStrategy {
    fn name(&self) -> &str;
    fn can_handle(&self, domain: &str, task_type: &str) -> bool;

    /// Execute the strategy on the given expression and expected output.
    fn execute(&self, expression: &str, expected: &str, context: &str) -> Result<LearningResult>;
}

/// The result returned by a `LearningStrategy` or brain solve call.
#[derive(Debug, Clone)]
pub struct LearningResult {
    pub solved: bool,
    pub confidence: f64,
    pub elapsed_ms: f64,
    pub mode: String,
    pub metadata: HashMap<String, String>,
}

/// Policy for picking tasks dynamically based on broker states and winrates.
pub trait LearningPolicy {
    fn allocate_sources(&self, sources: &[String], total_slots: usize) -> HashMap<String, usize>;
}
