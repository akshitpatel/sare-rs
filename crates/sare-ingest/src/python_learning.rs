//! Bootstrap importer for Python SARE learning data.
//!
//! Reads the live `data/memory/` directory from the Python workspace and
//! seeds Rust with:
//! - solve history (`episodes.jsonl`)
//! - reusable training artifacts (`learning_examples.jsonl`)
//! - transfer history (`learned_transfers.json`)
//! - learning-policy priors (`autonomous_trainer_stats.json`)
//! - scorecard / progress snapshots for audit surfaces

use crate::episodes::import_episodes_jsonl;
use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use chrono::{DateTime, TimeZone, Utc};
use sare_memory::{ArtifactRecord, Db, LearningRepo, LearningTask, TransferEvent, TransferStats};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::fs;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

const PYTHON_LEARNING_FILES: &[&str] = &[
    "episodes.jsonl",
    "learning_examples.jsonl",
    "learned_transfers.json",
    "autonomous_trainer_stats.json",
    "learning_strategy_scorecard.json",
    "learning_progress_report.json",
];

pub fn import_python_learning_dir(path: impl AsRef<Path>, db: &mut Db) -> Result<ImportReport> {
    let root = path.as_ref();
    let mut report = ImportReport::default();

    let episodes = root.join("episodes.jsonl");
    if episodes.exists() {
        merge_report(&mut report, import_episodes_jsonl(&episodes, db)?);
    }

    let learning_examples = root.join("learning_examples.jsonl");
    if learning_examples.exists() {
        report.add_section(import_learning_examples_jsonl(&learning_examples, db)?);
    }

    let learned_transfers = root.join("learned_transfers.json");
    if learned_transfers.exists() {
        report.add_section(import_learned_transfers(&learned_transfers, db)?);
    }

    let trainer_stats = root.join("autonomous_trainer_stats.json");
    if trainer_stats.exists() {
        report.add_section(import_trainer_policy(&trainer_stats, db)?);
    }

    let strategy_scorecard = root.join("learning_strategy_scorecard.json");
    if strategy_scorecard.exists() {
        report.add_section(import_snapshot_file(
            &strategy_scorecard,
            db,
            "python_learning_strategy_scorecard",
            "learning_strategy_scorecard",
        )?);
    }

    let progress_report = root.join("learning_progress_report.json");
    if progress_report.exists() {
        report.add_section(import_snapshot_file(
            &progress_report,
            db,
            "python_learning_progress_report",
            "learning_progress_report",
        )?);
    }

    Ok(report)
}

pub fn copy_python_learning_bundle(
    src_root: impl AsRef<Path>,
    dest_root: impl AsRef<Path>,
) -> Result<ImportReport> {
    let src_root = src_root.as_ref();
    let dest_root = dest_root.as_ref();
    fs::create_dir_all(dest_root)
        .with_context(|| format!("create destination {}", dest_root.display()))?;

    let mut report = ImportReport::default();
    let mut manifest_files = Vec::new();
    let copied_at = Utc::now().to_rfc3339();

    for file_name in PYTHON_LEARNING_FILES {
        let mut section = SectionReport {
            name: file_name.to_string(),
            seen: 1,
            imported: 0,
            skipped: 0,
        };
        let src = src_root.join(file_name);
        if !src.exists() {
            section.skipped = 1;
            report.add_section(section);
            continue;
        }
        let dest = dest_root.join(file_name);
        fs::copy(&src, &dest)
            .with_context(|| format!("copy {} -> {}", src.display(), dest.display()))?;
        let size_bytes = fs::metadata(&dest).map(|meta| meta.len()).unwrap_or(0);
        manifest_files.push(json!({
            "name": file_name,
            "source": src.display().to_string(),
            "destination": dest.display().to_string(),
            "size_bytes": size_bytes,
        }));
        section.imported = 1;
        report.add_section(section);
    }

    let manifest = json!({
        "source_root": src_root.display().to_string(),
        "copied_at": copied_at,
        "files": manifest_files,
    });
    fs::write(
        dest_root.join("manifest.json"),
        serde_json::to_vec_pretty(&manifest)?,
    )
    .with_context(|| format!("write {}", dest_root.join("manifest.json").display()))?;

    Ok(report)
}

fn merge_report(dst: &mut ImportReport, src: ImportReport) {
    for section in src.sections {
        dst.add_section(section);
    }
}

#[derive(Debug, Deserialize)]
struct RawLearningExample {
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    domain: Option<String>,
    #[serde(default)]
    task_type: Option<String>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    expected: Option<String>,
    #[serde(default)]
    context: Option<String>,
    #[serde(default)]
    evidence_span: Option<String>,
    #[serde(default)]
    source_kind: Option<String>,
    #[serde(default)]
    source_path: Option<String>,
    #[serde(default)]
    source_id: Option<String>,
    #[serde(default)]
    generator: Option<String>,
    #[serde(default)]
    verifier: Option<String>,
    #[serde(default)]
    difficulty: Option<f64>,
    #[serde(default)]
    backend_hint: Option<String>,
    #[serde(default)]
    verification_level: Option<String>,
    #[serde(default)]
    hash: Option<String>,
    #[serde(default)]
    metadata: Value,
}

fn import_learning_examples_jsonl(path: &Path, db: &Db) -> Result<SectionReport> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = BufReader::new(file);
    let repo = LearningRepo::new(db);
    let mut section = SectionReport {
        name: "python_learning_examples".into(),
        ..Default::default()
    };

    for (idx, line_res) in reader.lines().enumerate() {
        let line = match line_res {
            Ok(line) => line,
            Err(_) => {
                section.skipped += 1;
                continue;
            }
        };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        section.seen += 1;

        let raw: RawLearningExample = match serde_json::from_str(trimmed) {
            Ok(raw) => raw,
            Err(_) => {
                section.skipped += 1;
                continue;
            }
        };

        let prompt = raw.prompt.unwrap_or_default();
        if prompt.trim().is_empty() {
            section.skipped += 1;
            continue;
        }

        let domain = raw.domain.unwrap_or_else(|| infer_learning_domain(&prompt));
        let normalized_prompt = normalize_learning_expression(&domain, &prompt);
        let example_id = raw.id.unwrap_or_else(|| format!("example_{idx}"));
        let source_kind = raw
            .source_kind
            .unwrap_or_else(|| "python_learning_example".into());
        let source_locator = raw
            .source_id
            .clone()
            .or(raw.source_path.clone())
            .unwrap_or_else(|| example_id.clone());
        let difficulty = raw.difficulty.unwrap_or(1.0);
        let verified = matches!(
            raw.verification_level.as_deref(),
            Some("authoritative") | Some("verified") | Some("runtime")
        );
        let priority_boost = (if verified { 0.8 } else { 0.35 }) + difficulty.min(4.0) * 0.08;
        let artifact_key = format!("python-example::{source_kind}::{source_locator}");
        let payload = json!({
            "id": example_id,
            "task_type": raw.task_type,
            "prompt": normalized_prompt,
            "original_prompt": prompt,
            "expected": raw.expected,
            "context": raw.context,
            "evidence_span": raw.evidence_span,
            "generator": raw.generator,
            "verifier": raw.verifier,
            "difficulty": difficulty,
            "backend_hint": raw.backend_hint,
            "verification_level": raw.verification_level,
            "hash": raw.hash,
            "metadata": raw.metadata,
        });

        repo.upsert_artifact(&ArtifactRecord {
            artifact_key: artifact_key.clone(),
            domain: domain.clone(),
            source_kind: source_kind.clone(),
            source_locator: source_locator.clone(),
            title: format!("Python learning example {source_locator}"),
            verified,
            priority_boost,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: payload.clone(),
        })?;

        let status = if is_solver_compatible_example(&domain, &normalized_prompt) {
            "pending"
        } else {
            "imported"
        };
        repo.upsert_learning_task(&LearningTask {
            task_key: format!("python-task::{source_kind}::{source_locator}"),
            domain,
            expression: normalized_prompt,
            source_kind,
            artifact_key,
            suite_name: "python_bootstrap".into(),
            priority: priority_boost,
            heldout: verified,
            status: status.into(),
            attempts: 0,
            successes: 0,
            last_result: payload,
        })?;

        section.imported += 1;
    }

    Ok(section)
}

fn import_learned_transfers(path: &Path, db: &Db) -> Result<SectionReport> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let json: Value = serde_json::from_str(&text).context("parse learned_transfers.json")?;
    let repo = LearningRepo::new(db);
    let mut section = SectionReport {
        name: "python_transfer_history".into(),
        ..Default::default()
    };
    let mut stats = TransferStats::default();

    for value in transfer_rows(&json) {
        section.seen += 1;
        let source_domain = value
            .get("source_domain")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let target_domain = value
            .get("target_domain")
            .and_then(Value::as_str)
            .unwrap_or("unknown")
            .to_string();
        let proposed_transform = value
            .get("proposed_transform")
            .or_else(|| value.get("rule_name"))
            .and_then(Value::as_str)
            .unwrap_or("unspecified_transfer")
            .to_string();
        let verified = value
            .get("verified")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let heldout_target_wins = value
            .get("heldout_target_wins")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let heldout_target_tests = value
            .get("heldout_target_tests")
            .and_then(Value::as_i64)
            .unwrap_or(0);
        let event = TransferEvent {
            source_domain,
            target_domain,
            source_role: value
                .get("source_role")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            proposed_transform,
            status: value
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or(if verified { "accepted" } else { "observed" })
                .to_string(),
            verified,
            evaluation_type: value
                .get("evaluation_type")
                .and_then(Value::as_str)
                .unwrap_or("python_bootstrap")
                .to_string(),
            heldout_target_wins,
            heldout_target_tests,
            delta: value.get("delta").and_then(Value::as_f64),
            verified_at: parse_timestamp(value.get("verified_at")),
            solve_uuid: value
                .get("solve_uuid")
                .and_then(Value::as_str)
                .map(ToString::to_string),
            metadata: Value::Object(extra_transfer_metadata(value)),
        };
        repo.upsert_transfer_event(&event)?;
        stats.runtime_transfer_attempts += 1;
        if verified || heldout_target_wins > 0 {
            stats.runtime_transfer_successes += 1;
        }
        if heldout_target_tests > 0 {
            stats.verified_transfer_runs += 1;
            if heldout_target_wins > 0 {
                stats.verified_transfer_successes += 1;
            }
        }
        stats.heldout_target_wins += heldout_target_wins;
        stats.heldout_target_tests += heldout_target_tests;
        section.imported += 1;
    }

    repo.set_transfer_stats(&stats)?;
    Ok(section)
}

fn import_trainer_policy(path: &Path, db: &Db) -> Result<SectionReport> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let json: Value = serde_json::from_str(&text).context("parse autonomous_trainer_stats.json")?;
    let repo = LearningRepo::new(db);
    repo.save_snapshot("python_autonomous_trainer_stats", &json)?;
    repo.upsert_trainer_stat("python_autonomous_trainer_stats", &json)?;

    let mut section = SectionReport {
        name: "python_trainer_policy".into(),
        seen: 1,
        imported: 1,
        skipped: 0,
    };

    if let Some(policy) = json.get("adaptive_learning_policy") {
        repo.upsert_trainer_stat("adaptive_learning_policy", policy)?;
        if let Some(map) = policy
            .get("source_expected_gain")
            .and_then(Value::as_object)
        {
            for (name, gain) in map {
                if let Some(score) = gain.as_f64() {
                    repo.upsert_trainer_stat(
                        &format!("source_expected_gain::{name}"),
                        &Value::from(score),
                    )?;
                    section.imported += 1;
                }
            }
        }
        if let Some(map) = policy
            .get("domain_expected_gain")
            .and_then(Value::as_object)
        {
            for (name, gain) in map {
                if let Some(score) = gain.as_f64() {
                    repo.upsert_trainer_stat(
                        &format!("domain_expected_gain::{name}"),
                        &Value::from(score),
                    )?;
                    section.imported += 1;
                }
            }
        }
        if let Some(map) = policy
            .get("task_type_expected_gain")
            .and_then(Value::as_object)
        {
            for (name, gain) in map {
                if let Some(score) = gain.as_f64() {
                    repo.upsert_trainer_stat(
                        &format!("task_type_expected_gain::{name}"),
                        &Value::from(score),
                    )?;
                    section.imported += 1;
                }
            }
        }
    }

    Ok(section)
}

fn import_snapshot_file(path: &Path, db: &Db, scope: &str, key: &str) -> Result<SectionReport> {
    let text = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let json: Value =
        serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))?;
    let repo = LearningRepo::new(db);
    repo.save_snapshot(scope, &json)?;
    repo.upsert_trainer_stat(key, &json)?;
    Ok(SectionReport {
        name: scope.into(),
        seen: 1,
        imported: 1,
        skipped: 0,
    })
}

fn transfer_rows(json: &Value) -> Vec<&Value> {
    if let Some(rows) = json.get("transfer_history").and_then(Value::as_array) {
        return rows.iter().collect();
    }
    if let Some(rows) = json.get("transfers").and_then(Value::as_array) {
        return rows.iter().collect();
    }
    if let Some(map) = json.get("transfers").and_then(Value::as_object) {
        return map.values().collect();
    }
    if let Some(rows) = json.as_array() {
        return rows.iter().collect();
    }
    Vec::new()
}

fn extra_transfer_metadata(value: &Value) -> Map<String, Value> {
    let mut out = Map::new();
    if let Some(obj) = value.as_object() {
        for (key, val) in obj {
            if !matches!(
                key.as_str(),
                "source_domain"
                    | "target_domain"
                    | "source_role"
                    | "proposed_transform"
                    | "rule_name"
                    | "status"
                    | "verified"
                    | "evaluation_type"
                    | "heldout_target_wins"
                    | "heldout_target_tests"
                    | "delta"
                    | "verified_at"
                    | "solve_uuid"
            ) {
                out.insert(key.clone(), val.clone());
            }
        }
    }
    out
}

fn parse_timestamp(value: Option<&Value>) -> Option<DateTime<Utc>> {
    let value = value?;
    if let Some(ts) = value.as_f64() {
        let secs = ts.trunc() as i64;
        let nanos = ((ts.fract() * 1_000_000_000.0).round() as u32).min(999_999_999);
        return Utc.timestamp_opt(secs, nanos).single();
    }
    if let Some(text) = value.as_str() {
        if let Ok(parsed) = DateTime::parse_from_rfc3339(text) {
            return Some(parsed.with_timezone(&Utc));
        }
    }
    None
}

fn infer_learning_domain(prompt: &str) -> String {
    let lower = prompt.to_ascii_lowercase();
    if lower.contains("not ")
        || lower.contains(" and ")
        || lower.contains(" or ")
        || lower.contains("true")
        || lower.contains("false")
    {
        return "logic".into();
    }
    if prompt.contains("d/dx") {
        return "calculus".into();
    }
    if prompt.chars().any(|c| c.is_ascii_digit()) {
        return "mathematics".into();
    }
    "general".into()
}

fn normalize_learning_expression(domain: &str, expression: &str) -> String {
    if domain != "logic" {
        return expression.trim().to_string();
    }
    expression
        .replace('(', " ( ")
        .replace(')', " ) ")
        .split_whitespace()
        .map(|token| match token {
            "AND" => "and".to_string(),
            "OR" => "or".to_string(),
            "NOT" => "not".to_string(),
            "TRUE" => "true".to_string(),
            "FALSE" => "false".to_string(),
            other if other.chars().all(|c| c.is_ascii_uppercase()) => other.to_ascii_lowercase(),
            other => other.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
        .replace("( ", "(")
        .replace(" )", ")")
}

fn is_solver_compatible_example(domain: &str, prompt: &str) -> bool {
    if !matches!(
        domain,
        "logic"
            | "algebra"
            | "arithmetic"
            | "mathematics"
            | "calculus"
            | "set_theory"
            | "trigonometry"
            | "propositional"
            | "factoring"
            | "distribution"
    ) {
        return false;
    }
    let word_count = prompt.split_whitespace().count();
    let looks_sentence = prompt.contains('?') || prompt.contains('.') || word_count > 12;
    let has_symbolic_token = prompt.chars().any(|c| {
        matches!(
            c,
            '+' | '-' | '*' | '/' | '^' | '=' | '(' | ')' | '[' | ']' | '{' | '}' | '&' | '|'
        )
    }) || prompt.contains("not ");
    !looks_sentence && has_symbolic_token
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bootstrap_import_seeds_tasks_transfers_and_policy() {
        let dir = tempfile::tempdir().unwrap();

        fs::write(
            dir.path().join("episodes.jsonl"),
            "{\"problem_id\":\"not not A\",\"success\":true,\"domain\":\"logic\"}\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("learning_examples.jsonl"),
            concat!(
                "{\"id\":\"logic_1\",\"domain\":\"logic\",\"prompt\":\"not not A\",\"expected\":\"A\",",
                "\"source_kind\":\"data_problem\",\"source_id\":\"logic:1\",\"difficulty\":1.0,",
                "\"verification_level\":\"authoritative\"}\n",
                "{\"id\":\"lang_1\",\"domain\":\"language\",\"prompt\":\"The opposite of hot is ___.\",",
                "\"expected\":\"cold\",\"source_kind\":\"data_problem\",\"source_id\":\"lang:1\"}\n"
            ),
        )
        .unwrap();
        fs::write(
            dir.path().join("learned_transfers.json"),
            r#"{"transfer_history":[{"source_domain":"logic","target_domain":"algebra","source_role":"involution","proposed_transform":"algebra_involution","heldout_target_wins":1,"heldout_target_tests":3,"verified":true,"status":"accepted","evaluation_type":"heldout","verified_at":1776256029.490935}]}"#,
        )
        .unwrap();
        fs::write(
            dir.path().join("autonomous_trainer_stats.json"),
            r#"{"adaptive_learning_policy":{"source_expected_gain":{"failure_replay":0.62},"domain_expected_gain":{"logic":0.71}}}"#,
        )
        .unwrap();
        fs::write(
            dir.path().join("learning_progress_report.json"),
            r#"{"summary":"ok"}"#,
        )
        .unwrap();

        let mut db = Db::open_in_memory().unwrap();
        let report = import_python_learning_dir(dir.path(), &mut db).unwrap();
        assert!(report.records_imported >= 5);

        let repo = LearningRepo::new(&db);
        let pending = repo.pending_learning_tasks(20).unwrap();
        assert!(pending.iter().any(|task| task.task_key.contains("logic:1")));
        assert!(!pending.iter().any(|task| task.task_key.contains("lang:1")));
        assert_eq!(repo.transfer_stats().unwrap().runtime_transfer_attempts, 1);
        assert_eq!(
            repo.trainer_stat_scalar("domain_expected_gain::logic")
                .unwrap()
                .unwrap(),
            0.71
        );
        assert!(repo
            .latest_snapshot("python_learning_progress_report")
            .unwrap()
            .is_some());
    }

    #[test]
    fn compatibility_filter_rejects_sentences() {
        assert!(is_solver_compatible_example("logic", "not not A"));
        assert!(!is_solver_compatible_example(
            "language",
            "The opposite of hot is ___."
        ));
        assert!(!is_solver_compatible_example(
            "mathematics",
            "What is the answer to this question?"
        ));
    }

    #[test]
    fn normalize_logic_expression_converts_python_style_tokens() {
        assert_eq!(
            normalize_learning_expression("logic", "A OR (NOT A)"),
            "a or (not a)"
        );
        assert_eq!(
            normalize_learning_expression("logic", "NOT (NOT A OR NOT B)"),
            "not (not a or not b)"
        );
    }

    #[test]
    fn copy_bundle_copies_expected_files_and_manifest() {
        let src = tempfile::tempdir().unwrap();
        let dest = tempfile::tempdir().unwrap();
        for file_name in PYTHON_LEARNING_FILES {
            fs::write(src.path().join(file_name), format!("sample:{file_name}")).unwrap();
        }

        let report = copy_python_learning_bundle(src.path(), dest.path()).unwrap();
        assert_eq!(report.records_imported, PYTHON_LEARNING_FILES.len());
        for file_name in PYTHON_LEARNING_FILES {
            assert!(dest.path().join(file_name).exists(), "missing {file_name}");
        }
        assert!(dest.path().join("manifest.json").exists());
    }
}
