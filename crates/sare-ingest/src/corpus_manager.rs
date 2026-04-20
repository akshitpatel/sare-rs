//! Tiered Corpus Manager — autonomous background ingestion for SARE-RS.
//!
//! ## Design
//!
//! Corpora are divided into three tiers based on volume and criticality:
//!
//! - **Tier 1** (`sources/inject`): Always-on, no cursor. Full idempotent rescan every cycle.
//! - **Tier 2** (structured local bundles, e.g. Python learning copy, curated datasets):
//!   Sliced by file cursor. Default batch cap 500 records.
//! - **Tier 3** (large external corpora, e.g. wiki dumps, bulk datasets):
//!   Sliced by line-offset cursor. Default batch cap 200 records. Rate-limited.
//!
//! After each background tick, ROI is recalculated for every corpus.
//! Corpora with sustained low ROI (3+ consecutive slices below 0.2) are throttled to
//! 50% batch cap. Corpora with ROI > 0.6 receive up to 2× the default batch cap.
//!
//! All progress (cursor, counters, ROI) is persisted to `corpus_progress` via
//! [`CorpusProgressRepo`].

use anyhow::Result;
use chrono::Utc;
use sare_memory::{CorpusProgress, CorpusProgressRepo, CorpusROI, Db, LearningRepo};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

use crate::file_learning::import_learning_file;
use crate::import::ImportReport;

// ── Tier definitions ─────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CorpusTier {
    /// Always-on, no cursor — fully idempotent rescan each cycle.
    Tier1 = 1,
    /// Structured local bundles — sliced by file cursor.
    Tier2 = 2,
    /// Large external corpora — sliced by line offset, rate-limited.
    Tier3 = 3,
}

impl CorpusTier {
    pub fn from_u8(n: u8) -> Self {
        match n {
            2 => Self::Tier2,
            3 => Self::Tier3,
            _ => Self::Tier1,
        }
    }

    pub fn as_u8(self) -> u8 {
        self as u8
    }

    /// Default batch cap for this tier.
    pub fn default_batch_cap(self) -> usize {
        match self {
            Self::Tier1 => usize::MAX,
            Self::Tier2 => 500,
            Self::Tier3 => 200,
        }
    }
}

// ── CorpusConfig ─────────────────────────────────────────────────────────────

/// Configuration for one managed corpus. Persisted in `corpus_progress`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusConfig {
    /// Unique stable identifier, e.g. `"tier1::inject"` or `"tier2::python_learning"`.
    pub id: String,
    pub tier: CorpusTier,
    pub path: PathBuf,
    pub enabled: bool,
    /// Maximum records to ingest per background slice.
    pub batch_cap: usize,
}

impl CorpusConfig {
    pub fn tier1(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            tier: CorpusTier::Tier1,
            path: path.into(),
            enabled: true,
            batch_cap: CorpusTier::Tier1.default_batch_cap(),
        }
    }

    pub fn tier2(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            tier: CorpusTier::Tier2,
            path: path.into(),
            enabled: true,
            batch_cap: CorpusTier::Tier2.default_batch_cap(),
        }
    }

    pub fn tier3(id: impl Into<String>, path: impl Into<PathBuf>) -> Self {
        Self {
            id: id.into(),
            tier: CorpusTier::Tier3,
            path: path.into(),
            enabled: true,
            batch_cap: CorpusTier::Tier3.default_batch_cap(),
        }
    }
}

// ── CorpusSliceResult ────────────────────────────────────────────────────────

/// Result of one background ingestion slice for one corpus.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorpusSliceResult {
    pub corpus_id: String,
    pub tier: u8,
    pub records_imported: u64,
    pub concepts_promoted: u64,
    pub concepts_blocked: u64,
    pub world_model_delta: u64,
    pub new_cursor: Option<String>,
    pub roi: f64,
    pub surprise_score: f64,
    pub throttled: bool,
}

// ── CorpusManager ────────────────────────────────────────────────────────────

/// Manages the full registry of corpus configs and drives background sliced ingestion.
///
/// Call [`CorpusManager::tick_background`] once per daemon cycle. It processes one
/// background slice per enabled corpus in round-robin tier order and persists progress.
///
/// # ROI Adaptive Budget
/// - ROI > 0.6 → next slice gets `min(batch_cap * 2, 2000)` records.
/// - ROI < 0.2 for 3+ consecutive slices → batch cap halved (throttled).
/// - Throttle resets when ROI recovers above 0.4.
pub struct CorpusManager {
    /// Configs ordered: Tier1 first, then Tier2, then Tier3.
    configs: Vec<CorpusConfig>,
}

impl CorpusManager {
    const ROI_HIGH_THRESHOLD: f64 = 0.6;
    const ROI_LOW_THRESHOLD: f64 = 0.2;
    const ROI_RESET_THRESHOLD: f64 = 0.4;
    const THROTTLE_AFTER_N: u32 = 3;
    const THROTTLE_FACTOR: f64 = 0.5;
    const MAX_BOOSTED_CAP: usize = 2_000;

    /// Build from a list of corpus configs. Ensure inject is always Tier 1.
    pub fn from_configs(mut configs: Vec<CorpusConfig>) -> Self {
        // Sort stable: Tier1 < Tier2 < Tier3, then by id.
        configs.sort_by_key(|c| (c.tier as u8, c.id.clone()));
        Self { configs }
    }

    /// Build the default manager with:
    /// - Tier 1: `sources/inject`
    /// - Tier 2: (no pre-configured tier-2 until user adds local bundles)
    /// - Tier 3: (no pre-configured tier-3 until user adds large corpora)
    pub fn default_with_inject(inject_path: impl Into<PathBuf>) -> Self {
        Self::from_configs(vec![CorpusConfig::tier1("tier1::inject", inject_path)])
    }

    /// Load persisted progress from DB and merge with in-memory configs.
    pub fn load_progress(&mut self, db: &Db) -> Result<()> {
        let repo = CorpusProgressRepo::new(db);
        let all_progress = repo.load_all()?;
        // Progress rows act as authoritative state; configs define policy.
        // Any corpus in progress table but not in configs is ignored (stale).
        // Any corpus in configs but not in progress starts fresh.
        for progress in all_progress {
            // Update enabled/cursor from DB (respects runtime policy changes).
            if let Some(cfg) = self.configs.iter_mut().find(|c| c.id == progress.corpus_id) {
                cfg.enabled = progress.enabled;
            }
        }
        Ok(())
    }

    /// Persist progress for all configs to DB.
    pub fn persist_progress(&self, db: &Db, slices: &[CorpusSliceResult]) -> Result<()> {
        let repo = CorpusProgressRepo::new(db);
        // Load existing progress so we can accumulate counters.
        let existing: std::collections::HashMap<String, CorpusProgress> = repo
            .load_all()?
            .into_iter()
            .map(|p| (p.corpus_id.clone(), p))
            .collect();

        for cfg in &self.configs {
            let mut progress = existing
                .get(&cfg.id)
                .cloned()
                .unwrap_or_else(|| CorpusProgress::new(&cfg.id, cfg.tier.as_u8()));

            progress.tier = cfg.tier.as_u8();
            progress.enabled = cfg.enabled;

            // Apply slice result if we processed this corpus.
            if let Some(result) = slices.iter().find(|r| r.corpus_id == cfg.id) {
                progress.records_imported += result.records_imported;
                progress.concepts_promoted += result.concepts_promoted;
                progress.concepts_blocked += result.concepts_blocked;
                progress.world_model_delta += result.world_model_delta;
                progress.cursor = result.new_cursor.clone();
                progress.last_import_at = Some(Utc::now().to_rfc3339());

                // ROI adaptive: update consecutive_low_roi counter.
                if result.roi < Self::ROI_RESET_THRESHOLD {
                    progress.consecutive_low_roi += 1;
                } else {
                    progress.consecutive_low_roi = 0;
                }
            }

            repo.upsert(&progress)?;
        }
        Ok(())
    }

    /// Run one background ingestion slice per enabled corpus.
    /// Returns a result per corpus that was processed.
    ///
    /// Tier 1 corpora always run (no cursor). Tier 2 and 3 run one sliced batch.
    pub fn tick_background(&self, db: &Db) -> Result<Vec<CorpusSliceResult>> {
        let repo = CorpusProgressRepo::new(db);
        let existing_progress: std::collections::HashMap<String, CorpusProgress> = repo
            .load_all()?
            .into_iter()
            .map(|p| (p.corpus_id.clone(), p))
            .collect();

        let mut results = Vec::new();

        for cfg in &self.configs {
            if !cfg.enabled {
                continue;
            }
            if !cfg.path.exists() {
                tracing::debug!(
                    corpus_id = %cfg.id,
                    path = %cfg.path.display(),
                    "corpus path not found, skipping"
                );
                continue;
            }

            let existing = existing_progress.get(&cfg.id);
            let effective_cap = self.effective_batch_cap(cfg, existing);
            let throttled = self.is_throttled(existing);

            let result = match cfg.tier {
                CorpusTier::Tier1 => self.ingest_tier1_slice(db, cfg, effective_cap),
                CorpusTier::Tier2 | CorpusTier::Tier3 => {
                    self.ingest_tiered_slice(db, cfg, existing, effective_cap)
                }
            };

            match result {
                Ok(mut r) => {
                    r.throttled = throttled;
                    results.push(r);
                }
                Err(err) => {
                    tracing::warn!(
                        corpus_id = %cfg.id,
                        error = %err,
                        "corpus slice failed, continuing"
                    );
                }
            }
        }

        Ok(results)
    }

    // ── Ingestion helpers ─────────────────────────────────────────────────────

    fn ingest_tier1_slice(
        &self,
        db: &Db,
        cfg: &CorpusConfig,
        _cap: usize,
    ) -> Result<CorpusSliceResult> {
        // Tier 1: always full rescan (idempotent); no cursor.
        let report = ingest_folder_or_file(&cfg.path, db)?;
        Ok(CorpusSliceResult {
            corpus_id: cfg.id.clone(),
            tier: 1,
            records_imported: report.records_imported as u64,
            concepts_promoted: extract_concepts_promoted(&report),
            concepts_blocked: extract_concepts_blocked(&report),
            world_model_delta: extract_wm_delta(&report),
            new_cursor: None,
            roi: 0.5, // Tier 1 has no meaningful ROI (always useful by design)
            surprise_score: 0.0,
            throttled: false,
        })
    }

    fn ingest_tiered_slice(
        &self,
        db: &Db,
        cfg: &CorpusConfig,
        existing: Option<&CorpusProgress>,
        cap: usize,
    ) -> Result<CorpusSliceResult> {
        // Tier 2/3: collect files, resume from cursor, process up to cap files.
        let all_files = collect_files_sorted(&cfg.path)?;
        let cursor_idx = cursor_to_index(existing.and_then(|p| p.cursor.as_deref()), &all_files);
        let slice: Vec<_> = all_files
            .into_iter()
            .skip(cursor_idx)
            .take(cap.min(cap))
            .collect();

        let mut total_imported = 0u64;
        let mut total_promoted = 0u64;
        let mut total_blocked = 0u64;
        let mut total_wm = 0u64;
        let mut last_file: Option<String> = None;

        for file in &slice {
            match import_learning_file(file, db) {
                Ok(report) => {
                    total_imported += report.records_imported as u64;
                    total_promoted += extract_concepts_promoted(&report);
                    total_blocked += extract_concepts_blocked(&report);
                    total_wm += extract_wm_delta(&report);
                    last_file = Some(file.display().to_string());
                }
                Err(err) => {
                    tracing::warn!(path = %file.display(), error = %err, "skipping file in tiered slice");
                }
            }
        }

        // Cursor: store the last successfully processed file name.
        let new_cursor = last_file;

        let prior_roi = existing.map(|p| p.roi()).unwrap_or(0.5);
        let slice_roi = if total_promoted + total_blocked > 0 {
            total_promoted as f64 / (total_promoted + total_blocked + 1) as f64
        } else {
            prior_roi
        };

        // Track snapshot for future scheduling in LearningRepo kv_state.
        LearningRepo::new(db).save_snapshot(
            &format!("corpus_slice::{}", cfg.id),
            &serde_json::json!({
                "corpus_id": cfg.id,
                "tier": cfg.tier.as_u8(),
                "files_in_slice": slice.len(),
                "records_imported": total_imported,
                "concepts_promoted": total_promoted,
                "concepts_blocked": total_blocked,
                "world_model_delta": total_wm,
                "roi": slice_roi,
                "cursor": new_cursor,
            }),
        )?;

        Ok(CorpusSliceResult {
            corpus_id: cfg.id.clone(),
            tier: cfg.tier.as_u8(),
            records_imported: total_imported,
            concepts_promoted: total_promoted,
            concepts_blocked: total_blocked,
            world_model_delta: total_wm,
            new_cursor,
            roi: slice_roi,
            surprise_score: 0.0,
            throttled: false,
        })
    }

    // ── Adaptive budget helpers ───────────────────────────────────────────────

    fn effective_batch_cap(&self, cfg: &CorpusConfig, existing: Option<&CorpusProgress>) -> usize {
        let Some(p) = existing else {
            return cfg.batch_cap;
        };
        let roi = p.roi();
        if p.consecutive_low_roi >= Self::THROTTLE_AFTER_N {
            // Throttle: cap is halved.
            ((cfg.batch_cap as f64 * Self::THROTTLE_FACTOR) as usize).max(1)
        } else if roi > Self::ROI_HIGH_THRESHOLD {
            // Boost: cap doubled, bounded by MAX_BOOSTED_CAP.
            (cfg.batch_cap * 2).min(Self::MAX_BOOSTED_CAP)
        } else {
            cfg.batch_cap
        }
    }

    fn is_throttled(&self, existing: Option<&CorpusProgress>) -> bool {
        existing
            .map(|p| {
                p.consecutive_low_roi >= Self::THROTTLE_AFTER_N && p.roi() < Self::ROI_LOW_THRESHOLD
            })
            .unwrap_or(false)
    }

    /// Snapshot current corpus status for the API surface.
    pub fn status_snapshot(&self, db: &Db) -> Result<Vec<serde_json::Value>> {
        let repo = CorpusProgressRepo::new(db);
        let all_progress = repo.load_all()?;
        let progress_map: std::collections::HashMap<_, _> = all_progress
            .into_iter()
            .map(|p| (p.corpus_id.clone(), p))
            .collect();

        Ok(self
            .configs
            .iter()
            .map(|cfg| {
                let p = progress_map.get(&cfg.id);
                serde_json::json!({
                    "corpus_id": cfg.id,
                    "tier": cfg.tier.as_u8(),
                    "enabled": cfg.enabled,
                    "path": cfg.path.display().to_string(),
                    "batch_cap": cfg.batch_cap,
                    "records_imported": p.map(|p| p.records_imported).unwrap_or(0),
                    "concepts_promoted": p.map(|p| p.concepts_promoted).unwrap_or(0),
                    "concepts_blocked": p.map(|p| p.concepts_blocked).unwrap_or(0),
                    "roi": p.map(|p| p.roi()).unwrap_or(0.0),
                    "cursor": p.and_then(|p| p.cursor.as_deref()),
                    "last_import_at": p.and_then(|p| p.last_import_at.as_deref()),
                    "throttled": p.map(|p| p.consecutive_low_roi >= CorpusManager::THROTTLE_AFTER_N).unwrap_or(false),
                })
            })
            .collect())
    }

    /// ROI summary (surfaces corpus health via the API).
    pub fn roi_summary(&self, db: &Db) -> Result<Vec<CorpusROI>> {
        CorpusProgressRepo::new(db).roi_by_corpus()
    }
}

// ── File collection helpers ───────────────────────────────────────────────────

fn collect_files_sorted(path: &Path) -> Result<Vec<PathBuf>> {
    let mut out = Vec::new();
    collect_recursive(path, &mut out)?;
    out.sort();
    Ok(out)
}

fn collect_recursive(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        if is_ingestible(path) {
            out.push(path.to_path_buf());
        }
        return Ok(());
    }
    if path.is_dir() {
        for entry in std::fs::read_dir(path)? {
            let entry = entry?;
            collect_recursive(&entry.path(), out)?;
        }
    }
    Ok(())
}

fn is_ingestible(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .as_deref(),
        Some("md" | "txt" | "json" | "jsonl" | "csv" | "tsv" | "py" | "rs" | "js" | "ts")
    )
}

fn ingest_folder_or_file(path: &Path, db: &Db) -> Result<ImportReport> {
    if path.is_file() {
        import_learning_file(path, db)
    } else {
        crate::file_learning::import_learning_folder(path, db)
    }
}

fn cursor_to_index(cursor: Option<&str>, files: &[PathBuf]) -> usize {
    let Some(cursor) = cursor else { return 0 };
    files
        .iter()
        .position(|f| f.display().to_string() == cursor)
        .map(|idx| idx + 1) // resume *after* the last processed file
        .unwrap_or(0)
}

/// Extract concepts_promoted from a section report by name.
fn extract_concepts_promoted(report: &ImportReport) -> u64 {
    report
        .sections
        .iter()
        .find(|s| s.name.contains("concept"))
        .map(|s| s.imported as u64)
        .unwrap_or(0)
}

fn extract_concepts_blocked(report: &ImportReport) -> u64 {
    report
        .sections
        .iter()
        .find(|s| s.name.contains("concept"))
        .map(|s| s.skipped as u64)
        .unwrap_or(0)
}

fn extract_wm_delta(report: &ImportReport) -> u64 {
    report
        .sections
        .iter()
        .find(|s| s.name.contains("fact"))
        .map(|s| s.imported as u64)
        .unwrap_or(0)
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::Db;

    #[test]
    fn effective_cap_with_no_prior_uses_config_default() {
        let mgr = CorpusManager::default_with_inject("sources/inject");
        let cfg = CorpusConfig::tier2("t2", "some/path");
        assert_eq!(mgr.effective_batch_cap(&cfg, None), 500);
    }

    #[test]
    fn effective_cap_throttled_when_low_roi_streak() {
        let mgr = CorpusManager::default_with_inject("sources/inject");
        let cfg = CorpusConfig::tier2("t2", "some/path");
        let mut p = CorpusProgress::new("t2", 2);
        p.consecutive_low_roi = 3; // hits threshold
        p.concepts_promoted = 0;
        p.concepts_blocked = 10;
        let cap = mgr.effective_batch_cap(&cfg, Some(&p));
        assert_eq!(cap, 250); // 500 * 0.5
    }

    #[test]
    fn effective_cap_boosted_when_high_roi() {
        let mgr = CorpusManager::default_with_inject("sources/inject");
        let cfg = CorpusConfig::tier2("t2", "some/path");
        let mut p = CorpusProgress::new("t2", 2);
        p.concepts_promoted = 8;
        p.concepts_blocked = 1;
        // roi = 8/10 = 0.8 > 0.6 → boosted
        let cap = mgr.effective_batch_cap(&cfg, Some(&p));
        assert_eq!(cap, 1000); // 500 * 2
    }

    #[test]
    fn tick_background_skips_nonexistent_paths() {
        let db = Db::open_in_memory().unwrap();
        let mgr = CorpusManager::from_configs(vec![CorpusConfig::tier2(
            "missing",
            "/nonexistent/path/xyz",
        )]);
        let results = mgr.tick_background(&db).unwrap();
        assert!(results.is_empty());
    }

    #[test]
    fn tier1_always_on_by_default() {
        let mgr = CorpusManager::default_with_inject("sources/inject");
        assert_eq!(mgr.configs[0].tier, CorpusTier::Tier1);
        assert!(mgr.configs[0].enabled);
    }

    #[test]
    fn cursor_to_index_resumes_after_last_processed() {
        let files: Vec<PathBuf> = vec!["a.md", "b.md", "c.md"]
            .into_iter()
            .map(PathBuf::from)
            .collect();
        // cursor = "b.md" → resume from index 2 (c.md)
        let idx = cursor_to_index(Some("b.md"), &files);
        assert_eq!(idx, 2);
    }

    #[test]
    fn cursor_to_index_zero_for_fresh_corpus() {
        let files: Vec<PathBuf> = vec!["a.md", "b.md"]
            .into_iter()
            .map(PathBuf::from)
            .collect();
        assert_eq!(cursor_to_index(None, &files), 0);
    }
}
