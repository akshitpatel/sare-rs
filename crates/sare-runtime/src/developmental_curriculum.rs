//! Developmental Curriculum — stage-based learning progression.
//!
//! Mirrors human learning more closely: toddler → preschooler → elementary
//! → middle school → high school → undergraduate → graduate → PhD.
//! Each domain has prerequisites, staged difficulty, and ZPD-based problem selection.
//! Includes Leitner-style spaced repetition for mastered domains.
//!
//! Port of Python `curriculum/developmental.py`.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

use sare_memory::{Db, LearningRepo};

const SUSTAINED_CYCLES_REQUIRED: u32 = 5;

// ── Stage definitions ──────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum LearnerStage {
    Toddler,
    Preschooler,
    Elementary,
    MiddleSchool,
    HighSchool,
    Undergraduate,
    Graduate,
    PhD,
}

impl LearnerStage {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Toddler => "toddler",
            Self::Preschooler => "preschooler",
            Self::Elementary => "elementary",
            Self::MiddleSchool => "middle_school",
            Self::HighSchool => "high_school",
            Self::Undergraduate => "undergraduate",
            Self::Graduate => "graduate",
            Self::PhD => "phd",
        }
    }

    pub fn display_name(&self) -> &'static str {
        match self {
            Self::Toddler => "Toddler",
            Self::Preschooler => "Preschooler",
            Self::Elementary => "Elementary",
            Self::MiddleSchool => "Middle School",
            Self::HighSchool => "High School",
            Self::Undergraduate => "Undergraduate",
            Self::Graduate => "Graduate",
            Self::PhD => "PhD",
        }
    }

    pub fn all() -> &'static [Self] {
        &[
            Self::Toddler,
            Self::Preschooler,
            Self::Elementary,
            Self::MiddleSchool,
            Self::HighSchool,
            Self::Undergraduate,
            Self::Graduate,
            Self::PhD,
        ]
    }

    pub fn parse(raw: &str) -> Self {
        match raw {
            "infant" => Self::Toddler,
            "toddler" => Self::Toddler,
            "preschooler" => Self::Preschooler,
            "elementary" | "elementary_school" => Self::Elementary,
            "middle_school" | "middle-school" => Self::MiddleSchool,
            "high_school" | "high-school" => Self::HighSchool,
            "student" => Self::Undergraduate,
            "undergraduate" => Self::Undergraduate,
            "graduate" => Self::Graduate,
            "researcher" | "phd" | "doctorate" => Self::PhD,
            _ => Self::Toddler,
        }
    }

    /// Minimum global solve rate to advance from this stage.
    pub fn advance_threshold(&self) -> f64 {
        match self {
            Self::Toddler => 0.28,
            Self::Preschooler => 0.38,
            Self::Elementary => 0.50,
            Self::MiddleSchool => 0.60,
            Self::HighSchool => 0.70,
            Self::Undergraduate => 0.79,
            Self::Graduate => 0.87,
            Self::PhD => 0.93,
        }
    }

    /// Minimum global attempts before this stage can graduate.
    pub fn min_attempts(&self) -> u64 {
        match self {
            Self::Toddler => 40,
            Self::Preschooler => 150,
            Self::Elementary => 450,
            Self::MiddleSchool => 1_000,
            Self::HighSchool => 2_000,
            Self::Undergraduate => 3_500,
            Self::Graduate => 6_000,
            Self::PhD => u64::MAX,
        }
    }

    /// Minimum mastered domains before this stage can graduate.
    pub fn min_mastered_domains(&self) -> usize {
        match self {
            Self::Toddler => 1,
            Self::Preschooler => 2,
            Self::Elementary => 4,
            Self::MiddleSchool => 5,
            Self::HighSchool => 6,
            Self::Undergraduate => 7,
            Self::Graduate => 8,
            Self::PhD => usize::MAX,
        }
    }

    pub fn min_grounded_success_rate(&self) -> f64 {
        match self {
            Self::Toddler => 0.05,
            Self::Preschooler => 0.10,
            Self::Elementary => 0.18,
            Self::MiddleSchool => 0.25,
            Self::HighSchool => 0.32,
            Self::Undergraduate => 0.40,
            Self::Graduate => 0.48,
            Self::PhD => 0.60,
        }
    }

    pub fn min_verified_transfer_rate(&self) -> f64 {
        match self {
            Self::Toddler => 0.0,
            Self::Preschooler => 0.02,
            Self::Elementary => 0.05,
            Self::MiddleSchool => 0.08,
            Self::HighSchool => 0.12,
            Self::Undergraduate => 0.18,
            Self::Graduate => 0.24,
            Self::PhD => 0.32,
        }
    }

    pub fn next(&self) -> Option<Self> {
        match self {
            Self::Toddler => Some(Self::Preschooler),
            Self::Preschooler => Some(Self::Elementary),
            Self::Elementary => Some(Self::MiddleSchool),
            Self::MiddleSchool => Some(Self::HighSchool),
            Self::HighSchool => Some(Self::Undergraduate),
            Self::Undergraduate => Some(Self::Graduate),
            Self::Graduate => Some(Self::PhD),
            Self::PhD => None,
        }
    }
}

// ── Domain node ────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DomainNode {
    pub name: String,
    pub prerequisites: Vec<String>,
    pub competence_threshold: f64,
    pub unlocked: bool,
    pub mastered: bool,
    pub attempts: u64,
    pub successes: u64,
    pub last_attempted_secs: f64,
    pub last_reviewed_secs: f64,
    pub leitner_box: u8,
}

impl DomainNode {
    pub fn new(name: &str, prerequisites: Vec<String>, competence_threshold: f64) -> Self {
        Self {
            name: name.to_string(),
            prerequisites,
            competence_threshold,
            unlocked: false,
            mastered: false,
            attempts: 0,
            successes: 0,
            last_attempted_secs: 0.0,
            last_reviewed_secs: 0.0,
            leitner_box: 1,
        }
    }

    pub fn solve_rate(&self) -> f64 {
        self.successes as f64 / self.attempts.max(1) as f64
    }

    /// Spaced repetition: needs review if mastered but idle > review interval.
    pub fn needs_review(&self) -> bool {
        if !self.mastered {
            return false;
        }
        let hours = review_interval_hours(self.leitner_box);
        let elapsed = (unix_secs() - self.last_reviewed_secs) / 3600.0;
        elapsed > hours
    }

    pub fn record_attempt(&mut self, success: bool) {
        self.attempts += 1;
        if success {
            self.successes += 1;
        }
        self.last_attempted_secs = unix_secs();
    }

    pub fn record_review(&mut self, correct: bool) {
        self.last_reviewed_secs = unix_secs();
        if correct {
            self.leitner_box = (self.leitner_box + 1).min(5);
        } else {
            self.leitner_box = 1;
        }
    }
}

fn review_interval_hours(leitner_box: u8) -> f64 {
    match leitner_box {
        1 => 0.5,
        2 => 2.0,
        3 => 8.0,
        4 => 24.0,
        _ => 72.0,
    }
}

// ── Curriculum state ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DevCurriculumState {
    pub stage: String,
    pub domains: HashMap<String, DomainNode>,
    pub global_attempts: u64,
    pub global_successes: u64,
    #[serde(default)]
    pub grounded_success_rate: f64,
    #[serde(default)]
    pub verified_transfer_rate: f64,
    #[serde(default)]
    pub stage_consecutive_good: u32,
}

pub struct DevelopmentalCurriculum {
    pub stage: LearnerStage,
    pub domains: HashMap<String, DomainNode>,
    pub global_attempts: u64,
    pub global_successes: u64,
    pub grounded_success_rate: f64,
    pub verified_transfer_rate: f64,
    pub stage_consecutive_good: u32,
}

impl DevelopmentalCurriculum {
    pub fn new() -> Self {
        let mut dc = Self {
            stage: LearnerStage::Toddler,
            domains: HashMap::new(),
            global_attempts: 0,
            global_successes: 0,
            grounded_success_rate: 0.0,
            verified_transfer_rate: 0.0,
            stage_consecutive_good: 0,
        };
        dc.seed_default_domains();
        dc
    }

    pub fn load(db: &Db) -> Result<Self> {
        let lr = LearningRepo::new(db);
        let mut dc = Self::new();
        if let Ok(Some(rec)) = lr.latest_snapshot("developmental_curriculum") {
            if let Ok(state) = serde_json::from_value::<DevCurriculumState>(rec.payload) {
                dc.stage = LearnerStage::parse(&state.stage);
                dc.domains = state.domains;
                dc.global_attempts = state.global_attempts;
                dc.global_successes = state.global_successes;
                dc.grounded_success_rate = state.grounded_success_rate;
                dc.verified_transfer_rate = state.verified_transfer_rate;
                dc.stage_consecutive_good = state.stage_consecutive_good;
            }
        }
        Ok(dc)
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        let lr = LearningRepo::new(db);
        let state = DevCurriculumState {
            stage: self.stage.name().to_string(),
            domains: self.domains.clone(),
            global_attempts: self.global_attempts,
            global_successes: self.global_successes,
            grounded_success_rate: self.grounded_success_rate,
            verified_transfer_rate: self.verified_transfer_rate,
            stage_consecutive_good: self.stage_consecutive_good,
        };
        lr.save_snapshot("developmental_curriculum", &serde_json::to_value(state)?)?;
        Ok(())
    }

    fn seed_default_domains(&mut self) {
        let defs = vec![
            ("arithmetic", vec![], 0.7),
            ("fractions", vec!["arithmetic"], 0.65),
            ("algebra", vec!["arithmetic"], 0.6),
            ("logic", vec![], 0.75),
            ("geometry", vec!["arithmetic"], 0.55),
            ("physics", vec!["algebra", "arithmetic"], 0.50),
            ("chemistry", vec!["arithmetic"], 0.50),
            ("code", vec!["logic"], 0.65),
            ("general", vec![], 0.50),
        ];
        for (name, prereqs, threshold) in defs {
            let unlocked = prereqs.is_empty();
            let mut node = DomainNode::new(
                name,
                prereqs.into_iter().map(|s| s.to_string()).collect(),
                threshold,
            );
            node.unlocked = unlocked;
            self.domains.insert(name.to_string(), node);
        }
    }

    fn stage_floor_for_domain(domain: &str) -> LearnerStage {
        match domain {
            "general" => LearnerStage::Toddler,
            "arithmetic" => LearnerStage::Toddler,
            "logic" => LearnerStage::Preschooler,
            "fractions" | "geometry" => LearnerStage::Elementary,
            "algebra" => LearnerStage::MiddleSchool,
            "code" | "chemistry" => LearnerStage::HighSchool,
            "physics" => LearnerStage::Undergraduate,
            _ => LearnerStage::Toddler,
        }
    }

    fn domain_is_available(&self, node: &DomainNode) -> bool {
        node.unlocked && self.stage >= Self::stage_floor_for_domain(&node.name)
    }

    fn mastered_domain_count(&self) -> usize {
        self.domains.values().filter(|node| node.mastered).count()
    }

    /// Record outcome for a domain; returns true if domain was just mastered.
    pub fn record_outcome(&mut self, domain: &str, success: bool) -> bool {
        self.global_attempts += 1;
        if success {
            self.global_successes += 1;
        }

        let just_mastered = if let Some(node) = self.domains.get_mut(domain) {
            node.record_attempt(success);
            if !node.mastered
                && node.solve_rate() >= node.competence_threshold
                && node.attempts >= 5
            {
                node.mastered = true;
                tracing::info!(
                    "developmental-curriculum: domain '{}' mastered (rate={:.2})",
                    domain,
                    node.solve_rate()
                );
                true
            } else {
                false
            }
        } else {
            false
        };

        if just_mastered {
            self.unlock_dependents(domain);
        }

        self.maybe_advance_stage();
        just_mastered
    }

    pub fn refresh_progress_signals(
        &mut self,
        grounded_success_rate: f64,
        verified_transfer_rate: f64,
    ) {
        self.grounded_success_rate = grounded_success_rate.clamp(0.0, 1.0);
        self.verified_transfer_rate = verified_transfer_rate.clamp(0.0, 1.0);
    }

    fn unlock_dependents(&mut self, mastered_domain: &str) {
        let to_unlock: Vec<String> = self
            .domains
            .iter()
            .filter(|(_, node)| {
                !node.unlocked && node.prerequisites.contains(&mastered_domain.to_string())
            })
            .map(|(name, _)| name.clone())
            .collect();

        for name in to_unlock {
            // Check ALL prerequisites satisfied
            let all_met = self
                .domains
                .get(&name)
                .map(|n| {
                    n.prerequisites
                        .iter()
                        .all(|p| self.domains.get(p).map(|d| d.mastered).unwrap_or(false))
                })
                .unwrap_or(false);
            if all_met {
                if let Some(node) = self.domains.get_mut(&name) {
                    node.unlocked = true;
                    tracing::info!("developmental-curriculum: domain '{}' unlocked", name);
                }
            }
        }
    }

    fn global_solve_rate(&self) -> f64 {
        self.global_successes as f64 / self.global_attempts.max(1) as f64
    }

    fn maybe_advance_stage(&mut self) {
        // Must accumulate enough attempts in the current stage before graduating.
        if self.global_attempts < self.stage.min_attempts() {
            return;
        }
        if self.mastered_domain_count() < self.stage.min_mastered_domains() {
            self.stage_consecutive_good = 0;
            return;
        }
        let rate = self.global_solve_rate();
        let grounded_ok = self.grounded_success_rate >= self.stage.min_grounded_success_rate();
        let transfer_ok = self.verified_transfer_rate >= self.stage.min_verified_transfer_rate();
        if rate >= self.stage.advance_threshold() && grounded_ok && transfer_ok {
            self.stage_consecutive_good += 1;
        } else {
            self.stage_consecutive_good = 0;
            return;
        }
        // Require sustained mastery across multiple checks before advancing.
        if self.stage_consecutive_good >= SUSTAINED_CYCLES_REQUIRED {
            if let Some(next_stage) = self.stage.next() {
                tracing::info!(
                    "developmental-curriculum: advancing stage {} → {} (rate={:.2}, sustained={})",
                    self.stage.name(),
                    next_stage.name(),
                    rate,
                    self.stage_consecutive_good,
                );
                self.stage = next_stage;
                self.stage_consecutive_good = 0;
            }
        }
    }

    /// Return domains due for spaced-repetition review.
    pub fn domains_due_for_review(&self) -> Vec<&DomainNode> {
        self.domains.values().filter(|d| d.needs_review()).collect()
    }

    /// Return unlocked, unmastered domains (ZPD: working zone).
    pub fn zpd_domains(&self) -> Vec<&DomainNode> {
        self.domains
            .values()
            .filter(|d| self.domain_is_available(d) && !d.mastered)
            .collect()
    }

    pub fn status_json(&self) -> serde_json::Value {
        let domain_summary: Vec<_> = self
            .domains
            .values()
            .map(|d| {
                let stage_floor = Self::stage_floor_for_domain(&d.name);
                serde_json::json!({
                    "name": d.name,
                    "unlocked": d.unlocked,
                    "available": self.domain_is_available(d),
                    "mastered": d.mastered,
                    "solve_rate": (d.solve_rate() * 100.0).round() / 100.0,
                    "attempts": d.attempts,
                    "leitner_box": d.leitner_box,
                    "needs_review": d.needs_review(),
                    "stage_floor": stage_floor.name(),
                })
            })
            .collect();
        serde_json::json!({
            "stage": self.stage.name(),
            "stage_display": self.stage.display_name(),
            "stage_path": LearnerStage::all().iter().map(|stage| stage.name()).collect::<Vec<_>>(),
            "next_stage": self.stage.next().map(|stage| stage.name()),
            "mastered_domains": self.mastered_domain_count(),
            "global_solve_rate": (self.global_solve_rate() * 100.0).round() / 100.0,
            "global_attempts": self.global_attempts,
            "grounded_success_rate": (self.grounded_success_rate * 100.0).round() / 100.0,
            "verified_transfer_rate": (self.verified_transfer_rate * 100.0).round() / 100.0,
            "grounded_threshold": self.stage.min_grounded_success_rate(),
            "transfer_threshold": self.stage.min_verified_transfer_rate(),
            "advancement_ready": self.global_attempts >= self.stage.min_attempts()
                && self.mastered_domain_count() >= self.stage.min_mastered_domains()
                && self.global_solve_rate() >= self.stage.advance_threshold()
                && self.grounded_success_rate >= self.stage.min_grounded_success_rate()
                && self.verified_transfer_rate >= self.stage.min_verified_transfer_rate(),
            "domains": domain_summary,
            "available_domains": self
                .domains
                .values()
                .filter(|d| self.domain_is_available(d))
                .map(|d| d.name.clone())
                .collect::<Vec<_>>(),
            "zpd_domains": self.zpd_domains().iter().map(|d| &d.name).collect::<Vec<_>>(),
            "review_due": self.domains_due_for_review().iter().map(|d| &d.name).collect::<Vec<_>>(),
        })
    }
}

impl Default for DevelopmentalCurriculum {
    fn default() -> Self {
        Self::new()
    }
}

fn unix_secs() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs_f64()
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{Db, LearningRepo};
    use serde_json::json;

    #[test]
    fn toddler_stage_starts_with_early_domains_only() {
        let dc = DevelopmentalCurriculum::new();
        let zpd = dc
            .zpd_domains()
            .into_iter()
            .map(|domain| domain.name.as_str())
            .collect::<Vec<_>>();

        assert_eq!(dc.stage, LearnerStage::Toddler);
        assert!(zpd.contains(&"general"));
        assert!(zpd.contains(&"arithmetic"));
        assert!(!zpd.contains(&"algebra"));
        assert!(!zpd.contains(&"physics"));
    }

    #[test]
    fn stage_gate_blocks_future_domains_until_maturity() {
        let mut dc = DevelopmentalCurriculum::new();
        for _ in 0..5 {
            let _ = dc.record_outcome("arithmetic", true);
        }

        assert!(dc.domains.get("algebra").unwrap().unlocked);
        assert!(!dc
            .zpd_domains()
            .iter()
            .any(|domain| domain.name == "algebra"));

        dc.stage = LearnerStage::HighSchool;
        assert!(dc
            .zpd_domains()
            .iter()
            .any(|domain| domain.name == "algebra"));
    }

    #[test]
    fn loads_legacy_stage_names_into_new_ladder() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .save_snapshot(
                "developmental_curriculum",
                &json!({
                    "stage": "student",
                    "domains": {},
                    "global_attempts": 1234,
                    "global_successes": 900,
                    "stage_consecutive_good": 2
                }),
            )
            .unwrap();

        let dc = DevelopmentalCurriculum::load(&db).unwrap();
        assert_eq!(dc.stage, LearnerStage::Undergraduate);
        assert_eq!(dc.global_attempts, 1234);
        assert_eq!(dc.global_successes, 900);
        assert_eq!(dc.stage_consecutive_good, 2);
    }

    #[test]
    fn stage_does_not_advance_on_global_solve_rate_alone() {
        let mut dc = DevelopmentalCurriculum::new();
        dc.stage = LearnerStage::Toddler;
        dc.global_attempts = dc.stage.min_attempts();
        dc.global_successes = (dc.global_attempts as f64 * 0.95) as u64;
        dc.domains.get_mut("arithmetic").unwrap().mastered = true;
        dc.refresh_progress_signals(0.0, 0.0);
        for _ in 0..SUSTAINED_CYCLES_REQUIRED {
            dc.maybe_advance_stage();
        }
        assert_eq!(dc.stage, LearnerStage::Toddler);
    }

    #[test]
    fn stage_advances_when_grounded_and_transfer_signals_are_ready() {
        let mut dc = DevelopmentalCurriculum::new();
        dc.stage = LearnerStage::Toddler;
        dc.global_attempts = dc.stage.min_attempts();
        dc.global_successes = (dc.global_attempts as f64 * 0.95) as u64;
        dc.domains.get_mut("arithmetic").unwrap().mastered = true;
        dc.refresh_progress_signals(
            dc.stage.min_grounded_success_rate(),
            dc.stage.min_verified_transfer_rate(),
        );
        for _ in 0..SUSTAINED_CYCLES_REQUIRED {
            dc.maybe_advance_stage();
        }
        assert_eq!(dc.stage, LearnerStage::Preschooler);
    }
}
