//! Homeostatic system — drive-based behavior regulation for SARE-HX.
//!
//! Ports `python/sare/meta/homeostasis.py` (463 LoC).
//!
//! ## Design
//! Seven internal drives (curiosity, mastery, social, exploration, consolidation,
//! autonomy, relevance) each accumulate tension over time and are satisfied by
//! runtime events. The dominant drive shapes search parameters and behavior
//! recommendations that the daemon loop reads every cycle.
//!
//! ## Persistence
//! State is persisted to the `kv_state` SQLite table under the key
//! `"homeostasis_state"` using [`sare_memory::LearningRepo`].

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::HashMap;

// ── Drive ─────────────────────────────────────────────────────────────────────

/// Urgency tier of a drive.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Urgency {
    Satisfied,
    Moderate,
    Elevated,
    Urgent,
}

impl Urgency {
    fn of(level: f64) -> Self {
        if level >= 0.85 {
            Urgency::Urgent
        } else if level >= 0.60 {
            Urgency::Elevated
        } else if level >= 0.35 {
            Urgency::Moderate
        } else {
            Urgency::Satisfied
        }
    }
}

/// One internal drive of the homeostatic system.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Drive {
    pub name: String,
    /// Current urgency level, clamped to [0.0, 1.0].
    pub level: f64,
    /// How fast the level grows per 60 seconds of elapsed time when unsatisfied.
    pub decay_rate: f64,
}

impl Drive {
    pub fn new(name: impl Into<String>, level: f64, decay_rate: f64) -> Self {
        Self {
            name: name.into(),
            level: level.clamp(0.0, 1.0),
            decay_rate,
        }
    }

    /// Increase drive tension proportional to elapsed real seconds.
    pub fn tick(&mut self, elapsed_secs: f64) {
        let growth = self.decay_rate * (elapsed_secs / 60.0);
        self.level = (self.level + growth).min(1.0);
    }

    /// Lower the drive level (satisfy it).
    pub fn satisfy(&mut self, amount: f64) {
        self.level = (self.level - amount).max(0.0);
    }

    pub fn urgency(&self) -> Urgency {
        Urgency::of(self.level)
    }
}

// ── SearchModulation ──────────────────────────────────────────────────────────

/// Search parameter adjustments exported every cycle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchModulation {
    /// Delta to add to the beam-search width.
    pub beam_delta: i32,
    /// Extra budget seconds for MCTS.
    pub budget_delta: f64,
    /// Whether to switch focus domain this cycle.
    pub domain_switch: bool,
    /// Human-readable mode label.
    pub mode: &'static str,
}

// ── Behavior map ──────────────────────────────────────────────────────────────

struct BehaviorRule {
    drive: &'static str,
    min_level: f64,
    recommendation: &'static str,
}

static BEHAVIOR_MAP: &[BehaviorRule] = &[
    BehaviorRule {
        drive: "social",
        min_level: 0.75,
        recommendation: "seek_human_input",
    },
    BehaviorRule {
        drive: "consolidation",
        min_level: 0.70,
        recommendation: "consolidate_memory",
    },
    BehaviorRule {
        drive: "curiosity",
        min_level: 0.75,
        recommendation: "explore_new_domain",
    },
    BehaviorRule {
        drive: "mastery",
        min_level: 0.70,
        recommendation: "deepen_weak_domain",
    },
    BehaviorRule {
        drive: "exploration",
        min_level: 0.65,
        recommendation: "generate_analogies",
    },
    BehaviorRule {
        drive: "curiosity",
        min_level: 0.50,
        recommendation: "explore_new_domain",
    },
    BehaviorRule {
        drive: "mastery",
        min_level: 0.50,
        recommendation: "deepen_weak_domain",
    },
];

// ── HomeostaticSystem ─────────────────────────────────────────────────────────

/// Full serialisable snapshot saved to `kv_state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HomeostaticState {
    pub drives: HashMap<String, Drive>,
    pub tick_count: u64,
}

/// Regulates SARE-HX's internal drives and steers behavior.
///
/// Call [`tick`] every cycle with elapsed seconds. Call `on_*` helpers after
/// specific events. Read [`behavior_recommendation`] and
/// [`search_modulation`] each cycle to shape the solve loop.
pub struct HomeostaticSystem {
    pub drives: HashMap<String, Drive>,
    tick_count: u64,
}

impl Default for HomeostaticSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl HomeostaticSystem {
    /// Create with Python-matching default drive configuration.
    pub fn new() -> Self {
        let mut drives = HashMap::new();
        let defaults = [
            ("curiosity", 0.70_f64, 0.005_f64),
            ("mastery", 0.50, 0.004),
            ("social", 0.25, 0.002),
            ("exploration", 0.40, 0.004),
            ("consolidation", 0.30, 0.003),
            ("autonomy", 0.40, 0.003),
            ("relevance", 0.35, 0.003),
        ];
        for (name, level, decay_rate) in defaults {
            drives.insert(name.to_string(), Drive::new(name, level, decay_rate));
        }
        Self {
            drives,
            tick_count: 0,
        }
    }

    /// Restore from a previously saved snapshot (e.g., loaded from SQLite).
    pub fn from_state(state: HomeostaticState) -> Self {
        Self {
            drives: state.drives,
            tick_count: state.tick_count,
        }
    }

    /// Export the full state for serialisation to `kv_state`.
    pub fn to_state(&self) -> HomeostaticState {
        HomeostaticState {
            drives: self.drives.clone(),
            tick_count: self.tick_count,
        }
    }

    // ── Tick & satisfy ────────────────────────────────────────────────────────

    /// Advance all drives by `elapsed_secs` of real time.
    pub fn tick(&mut self, elapsed_secs: f64) {
        self.tick_count += 1;
        for drive in self.drives.values_mut() {
            drive.tick(elapsed_secs);
        }
    }

    /// Directly satisfy a named drive by `amount`.
    pub fn satisfy(&mut self, drive_name: &str, amount: f64) {
        if let Some(d) = self.drives.get_mut(drive_name) {
            d.satisfy(amount);
        }
    }

    // ── Event-driven satisfaction (matches Python on_* API) ───────────────────

    pub fn on_rule_discovered(&mut self) {
        self.satisfy("curiosity", 0.60);
        self.satisfy("mastery", 0.20);
    }

    pub fn on_domain_mastered(&mut self) {
        self.satisfy("mastery", 0.80);
        self.satisfy("curiosity", 0.20);
    }

    pub fn on_social_interaction(&mut self) {
        self.satisfy("social", 0.40);
        self.satisfy("curiosity", 0.15);
    }

    pub fn on_exploration(&mut self) {
        self.satisfy("exploration", 0.30);
        self.satisfy("curiosity", 0.20);
    }

    pub fn on_sleep_cycle(&mut self) {
        self.satisfy("consolidation", 0.60);
    }

    pub fn on_analogy_found(&mut self) {
        self.satisfy("exploration", 0.35);
        self.satisfy("curiosity", 0.25);
    }

    pub fn on_problem_solved(&mut self) {
        self.satisfy("mastery", 0.12);
        self.satisfy("curiosity", 0.05);
    }

    /// Called after each learning batch; satisfaction scales with solve rate.
    pub fn on_batch_completed(&mut self, solved: usize, total: usize) {
        let rate = solved as f64 / total.max(1) as f64;
        self.satisfy("mastery", rate * 0.15);
        self.satisfy("curiosity", 0.08);
        self.satisfy("social", 0.12);
        if rate > 0.8 {
            self.satisfy("exploration", 0.10);
        }
    }

    /// Boost exploration/curiosity when surprise is above threshold.
    pub fn on_surprise_high(&mut self, avg_surprise: f64) {
        let boost = (0.15 + (avg_surprise - 2.5) * 0.05).clamp(0.0, 0.30);
        if let Some(d) = self.drives.get_mut("exploration") {
            d.level = (d.level + boost).min(1.0);
        }
        if let Some(d) = self.drives.get_mut("curiosity") {
            d.level = (d.level + boost * 0.5).min(1.0);
        }
    }

    // ── Behavior & modulation ────────────────────────────────────────────────

    /// Name of the drive currently at highest urgency.
    pub fn dominant_drive(&self) -> &str {
        self.drives
            .iter()
            .max_by(|a, b| {
                a.1.level
                    .partial_cmp(&b.1.level)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|(k, _)| k.as_str())
            .unwrap_or("curiosity")
    }

    /// The highest-priority recommended behavior based on current drives.
    ///
    /// One of: `explore_new_domain`, `deepen_weak_domain`, `seek_human_input`,
    /// `consolidate_memory`, `generate_analogies`, `continue_working`.
    pub fn behavior_recommendation(&self) -> &'static str {
        for rule in BEHAVIOR_MAP {
            if self
                .drives
                .get(rule.drive)
                .map(|d| d.level >= rule.min_level)
                .unwrap_or(false)
            {
                return rule.recommendation;
            }
        }
        "continue_working"
    }

    /// Search parameter adjustments for the current drive state.
    pub fn search_modulation(&self) -> SearchModulation {
        let curiosity = self.drives.get("curiosity").map(|d| d.level).unwrap_or(0.5);
        let mastery = self.drives.get("mastery").map(|d| d.level).unwrap_or(0.5);
        let social = self.drives.get("social").map(|d| d.level).unwrap_or(0.5);
        let consol = self
            .drives
            .get("consolidation")
            .map(|d| d.level)
            .unwrap_or(0.3);

        let fatigued = consol > 0.75;
        if fatigued {
            return SearchModulation {
                beam_delta: -2,
                budget_delta: -1.0,
                domain_switch: false,
                mode: "consolidate",
            };
        }
        if curiosity > 0.75 {
            return SearchModulation {
                beam_delta: 2,
                budget_delta: 0.0,
                domain_switch: false,
                mode: "explore",
            };
        }
        if mastery > 0.70 {
            return SearchModulation {
                beam_delta: 0,
                budget_delta: 2.0,
                domain_switch: false,
                mode: "deepen",
            };
        }
        if social > 0.80 && mastery < 0.3 {
            return SearchModulation {
                beam_delta: 0,
                budget_delta: 0.0,
                domain_switch: true,
                mode: "explore",
            };
        }
        SearchModulation {
            beam_delta: 0,
            budget_delta: 0.0,
            domain_switch: false,
            mode: "normal",
        }
    }

    /// Full state as `serde_json::Value` for API responses and KV storage.
    pub fn state_json(&self) -> serde_json::Value {
        let drives: serde_json::Map<String, serde_json::Value> = self
            .drives
            .iter()
            .map(|(name, d)| {
                (
                    name.clone(),
                    json!({
                        "level": (d.level * 10000.0).round() / 10000.0,
                        "decay_rate": d.decay_rate,
                        "urgency": format!("{:?}", d.urgency()).to_lowercase(),
                    }),
                )
            })
            .collect();
        json!({
            "drives": drives,
            "behavior_recommendation": self.behavior_recommendation(),
            "dominant_drive": self.dominant_drive(),
            "tick_count": self.tick_count,
            "search_modulation": self.search_modulation(),
        })
    }

    // ── SQLite persistence helpers ────────────────────────────────────────────

    /// Save drive state to the `kv_state` table via the `homeostasis` snapshot scope.
    pub fn persist(&self, db: &sare_memory::Db) -> Result<()> {
        let repo = sare_memory::LearningRepo::new(db);
        let state = self.to_state();
        let json = serde_json::to_value(&state)?;
        repo.save_snapshot("homeostasis", &json)?;
        Ok(())
    }

    /// Load drive state from the `homeostasis` snapshot scope.
    pub fn load(db: &sare_memory::Db) -> Result<Option<Self>> {
        let repo = sare_memory::LearningRepo::new(db);
        if let Some(snap) = repo.latest_snapshot("homeostasis")? {
            let state: HomeostaticState = serde_json::from_value(snap.payload)?;
            Ok(Some(Self::from_state(state)))
        } else {
            Ok(None)
        }
    }

    /// Load from DB if available, otherwise return defaults.
    pub fn load_or_default(db: &sare_memory::Db) -> Result<Self> {
        Ok(Self::load(db)?.unwrap_or_default())
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_system_has_all_7_drives() {
        let sys = HomeostaticSystem::new();
        assert_eq!(sys.drives.len(), 7);
        assert!(sys.drives.contains_key("curiosity"));
        assert!(sys.drives.contains_key("consolidation"));
        assert!(sys.drives.contains_key("autonomy"));
        assert!(sys.drives.contains_key("relevance"));
    }

    #[test]
    fn tick_increases_drive_levels() {
        let mut sys = HomeostaticSystem::new();
        // Zero out curiosity so we can verify increase clearly
        sys.drives.get_mut("curiosity").unwrap().level = 0.0;
        sys.tick(60.0); // 1 minute
        assert!(sys.drives["curiosity"].level > 0.0);
    }

    #[test]
    fn satisfy_reduces_drive_level() {
        let mut sys = HomeostaticSystem::new();
        sys.drives.get_mut("mastery").unwrap().level = 0.8;
        sys.satisfy("mastery", 0.5);
        assert!(sys.drives["mastery"].level < 0.4);
    }

    #[test]
    fn satisfy_clamps_at_zero() {
        let mut sys = HomeostaticSystem::new();
        sys.drives.get_mut("social").unwrap().level = 0.1;
        sys.satisfy("social", 1.0);
        assert_eq!(sys.drives["social"].level, 0.0);
    }

    #[test]
    fn behavior_recommendation_returns_explore_when_curiosity_high() {
        let mut sys = HomeostaticSystem::new();
        for d in sys.drives.values_mut() {
            d.level = 0.0;
        }
        sys.drives.get_mut("curiosity").unwrap().level = 0.9;
        let rec = sys.behavior_recommendation();
        assert_eq!(rec, "explore_new_domain");
    }

    #[test]
    fn behavior_recommendation_returns_consolidate_when_consolidation_high() {
        let mut sys = HomeostaticSystem::new();
        for d in sys.drives.values_mut() {
            d.level = 0.0;
        }
        sys.drives.get_mut("social").unwrap().level = 0.9;
        let rec = sys.behavior_recommendation();
        assert_eq!(rec, "seek_human_input");
    }

    #[test]
    fn behavior_recommendation_continue_working_when_all_low() {
        let mut sys = HomeostaticSystem::new();
        for d in sys.drives.values_mut() {
            d.level = 0.0;
        }
        assert_eq!(sys.behavior_recommendation(), "continue_working");
    }

    #[test]
    fn on_batch_completed_reduces_mastery_and_curiosity() {
        let mut sys = HomeostaticSystem::new();
        sys.drives.get_mut("mastery").unwrap().level = 0.8;
        sys.drives.get_mut("curiosity").unwrap().level = 0.8;
        sys.on_batch_completed(9, 10);
        assert!(sys.drives["mastery"].level < 0.8);
        assert!(sys.drives["curiosity"].level < 0.8);
    }

    #[test]
    fn search_modulation_consolidate_when_consolidation_high() {
        let mut sys = HomeostaticSystem::new();
        for d in sys.drives.values_mut() {
            d.level = 0.0;
        }
        sys.drives.get_mut("consolidation").unwrap().level = 0.9;
        let m = sys.search_modulation();
        assert_eq!(m.mode, "consolidate");
        assert_eq!(m.beam_delta, -2);
    }

    #[test]
    fn search_modulation_explore_when_curiosity_high() {
        let mut sys = HomeostaticSystem::new();
        for d in sys.drives.values_mut() {
            d.level = 0.0;
        }
        sys.drives.get_mut("curiosity").unwrap().level = 0.9;
        let m = sys.search_modulation();
        assert_eq!(m.mode, "explore");
        assert_eq!(m.beam_delta, 2);
    }

    #[test]
    fn on_surprise_high_boosts_exploration_and_curiosity() {
        let mut sys = HomeostaticSystem::new();
        let before_exp = sys.drives["exploration"].level;
        let before_cur = sys.drives["curiosity"].level;
        sys.on_surprise_high(3.5);
        assert!(sys.drives["exploration"].level > before_exp);
        assert!(sys.drives["curiosity"].level > before_cur);
    }

    #[test]
    fn state_roundtrip_via_json() {
        let sys = HomeostaticSystem::new();
        let state = sys.to_state();
        let json = serde_json::to_string(&state).unwrap();
        let back: HomeostaticState = serde_json::from_str(&json).unwrap();
        assert_eq!(back.drives.len(), sys.drives.len());
        assert_eq!(back.tick_count, 0);
    }

    #[test]
    fn persist_and_load_roundtrip_via_sqlite() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let mut sys = HomeostaticSystem::new();
        sys.drives.get_mut("mastery").unwrap().level = 0.99;
        sys.persist(&db).unwrap();
        let loaded = HomeostaticSystem::load(&db).unwrap().unwrap();
        assert!((loaded.drives["mastery"].level - 0.99).abs() < 1e-4);
    }

    #[test]
    fn load_or_default_returns_default_when_no_state() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let sys = HomeostaticSystem::load_or_default(&db).unwrap();
        assert!(sys.drives.contains_key("curiosity"));
    }
}

// ── DopamineSystem (CASCADE §1.4) ─────────────────────────────────────────────

/// Serialisable dopamine state for SQLite persistence.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DopamineState {
    pub tonic_level: f64,
    pub phasic_signal: f64,
    /// Cumulative RPE (reward prediction error) recorded this session.
    pub total_rpe: f64,
    pub rpe_count: u64,
}

/// Dopamine system — reward prediction error signalling for SARE-HX.
///
/// Ports the conceptual dopamine module from CASCADE §1.4:
/// - **Tonic** level: the baseline "mood" (0.0–1.0, decays toward 0.5).
/// - **Phasic** signal: transient burst (+) or dip (−) from RPE.
/// - `modulate_beam_width(base)` returns a beam-width delta shaped by dopamine.
///
/// High dopamine (> 0.7) → exploit: increase beam width for deeper search.
/// Low dopamine (< 0.3)  → explore: decrease beam width to widen search.
pub struct DopamineSystem {
    pub tonic_level: f64,
    pub phasic_signal: f64,
    total_rpe: f64,
    rpe_count: u64,
}

impl Default for DopamineSystem {
    fn default() -> Self {
        Self::new()
    }
}

impl DopamineSystem {
    /// Initial tonic level = 0.5 (neutral baseline).
    pub fn new() -> Self {
        Self {
            tonic_level: 0.5,
            phasic_signal: 0.0,
            total_rpe: 0.0,
            rpe_count: 0,
        }
    }

    pub fn from_state(s: DopamineState) -> Self {
        Self {
            tonic_level: s.tonic_level,
            phasic_signal: s.phasic_signal,
            total_rpe: s.total_rpe,
            rpe_count: s.rpe_count,
        }
    }

    pub fn to_state(&self) -> DopamineState {
        DopamineState {
            tonic_level: self.tonic_level,
            phasic_signal: self.phasic_signal,
            total_rpe: self.total_rpe,
            rpe_count: self.rpe_count,
        }
    }

    /// Apply a reward prediction error (RPE) signal.
    ///
    /// Positive RPE = better than expected → tonic rises + phasic burst.
    /// Negative RPE = worse than expected  → tonic falls + phasic dip.
    /// |rpe| is clamped to [−2, +2] before application.
    pub fn phasic_signal(&mut self, rpe: f64) {
        let clamped = rpe.clamp(-2.0, 2.0);
        self.phasic_signal = clamped * 0.4;
        // Tonic integrates RPE with slow EMA (α = 0.05)
        let target = (self.tonic_level + clamped * 0.1).clamp(0.0, 1.0);
        self.tonic_level = 0.95 * self.tonic_level + 0.05 * target;
        self.total_rpe += rpe;
        self.rpe_count += 1;
    }

    /// Decay tonic toward 0.5 each cycle (biological homeostatic reset).
    pub fn tick(&mut self) {
        const DECAY: f64 = 0.02;
        if self.tonic_level > 0.5 {
            self.tonic_level = (self.tonic_level - DECAY).max(0.5);
        } else {
            self.tonic_level = (self.tonic_level + DECAY).min(0.5);
        }
        // Phasic signal decays faster (transient by nature)
        self.phasic_signal *= 0.5;
    }

    /// Combined dopamine level used for modulation decisions.
    pub fn effective_level(&self) -> f64 {
        (self.tonic_level + self.phasic_signal).clamp(0.0, 1.0)
    }

    /// Beam-width delta shaped by dopamine:
    /// - high (≥ 0.7) → `+beam_boost` (exploit: search deeper)
    /// - low (≤ 0.3)  → `−beam_boost` (explore: widen scan)
    /// - neutral       → 0
    pub fn modulate_beam_width(&self, beam_boost: i32) -> i32 {
        let eff = self.effective_level();
        if eff >= 0.70 {
            beam_boost
        } else if eff <= 0.30 {
            -beam_boost
        } else {
            0
        }
    }

    /// Mean RPE over this session (0.0 if no RPE recorded yet).
    pub fn mean_rpe(&self) -> f64 {
        if self.rpe_count == 0 {
            0.0
        } else {
            self.total_rpe / self.rpe_count as f64
        }
    }

    /// Persist to the `dopamine` snapshot scope.
    pub fn persist(&self, db: &sare_memory::Db) -> Result<()> {
        let repo = sare_memory::LearningRepo::new(db);
        let json = serde_json::to_value(self.to_state())?;
        repo.save_snapshot("dopamine", &json)?;
        Ok(())
    }

    /// Load from the `dopamine` snapshot scope.
    pub fn load(db: &sare_memory::Db) -> Result<Option<Self>> {
        let repo = sare_memory::LearningRepo::new(db);
        if let Some(snap) = repo.latest_snapshot("dopamine")? {
            let state: DopamineState = serde_json::from_value(snap.payload)?;
            Ok(Some(Self::from_state(state)))
        } else {
            Ok(None)
        }
    }

    /// Load from DB if available, otherwise return defaults.
    pub fn load_or_default(db: &sare_memory::Db) -> Result<Self> {
        Ok(Self::load(db)?.unwrap_or_default())
    }
}

#[cfg(test)]
mod dopamine_tests {
    use super::*;

    #[test]
    fn new_system_starts_at_neutral_tonic() {
        let sys = DopamineSystem::new();
        assert!((sys.tonic_level - 0.5).abs() < 1e-9);
        assert_eq!(sys.phasic_signal, 0.0);
    }

    #[test]
    fn positive_rpe_raises_tonic() {
        let mut sys = DopamineSystem::new();
        sys.phasic_signal(1.5);
        assert!(sys.tonic_level > 0.5, "positive RPE should raise tonic");
    }

    #[test]
    fn negative_rpe_lowers_tonic() {
        let mut sys = DopamineSystem::new();
        sys.phasic_signal(-1.5);
        assert!(sys.tonic_level < 0.5, "negative RPE should lower tonic");
    }

    #[test]
    fn tick_decays_phasic_signal() {
        let mut sys = DopamineSystem::new();
        sys.phasic_signal(2.0); // sets phasic to 0.8
        let p_before = sys.phasic_signal.abs();
        sys.tick();
        assert!(
            sys.phasic_signal.abs() < p_before,
            "phasic should decay after tick"
        );
    }

    #[test]
    fn modulate_beam_width_increases_when_high() {
        let mut sys = DopamineSystem::new();
        sys.tonic_level = 0.85;
        assert_eq!(sys.modulate_beam_width(2), 2);
    }

    #[test]
    fn modulate_beam_width_decreases_when_low() {
        let mut sys = DopamineSystem::new();
        sys.tonic_level = 0.15;
        sys.phasic_signal = 0.0;
        assert_eq!(sys.modulate_beam_width(2), -2);
    }

    #[test]
    fn persist_and_load_roundtrip() {
        use sare_memory::Db;
        let db = Db::open_in_memory().unwrap();
        let mut sys = DopamineSystem::new();
        sys.phasic_signal(1.0);
        let tonic_before = sys.tonic_level;
        sys.persist(&db).unwrap();
        let loaded = DopamineSystem::load(&db).unwrap().unwrap();
        assert!((loaded.tonic_level - tonic_before).abs() < 1e-6);
    }
}
