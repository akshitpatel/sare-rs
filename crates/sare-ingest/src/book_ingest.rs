//! Book / document ingestion: TXT, Markdown, and basic structured text.
//!
//! Chunks text into ~500-word windows, extracts facts and learning tasks,
//! and inserts them into the SQLite learning queue.
//!
//! Port of Python `knowledge/book_ingester.py` (text portion).

use anyhow::{Context, Result};
use sare_memory::{Db, Fact, LearningRepo, LearningTask, WorldModelRepo};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;

const CHUNK_WORDS: usize = 500;
const OVERLAP_WORDS: usize = 50;
const MAX_FACTS_PER_CHUNK: usize = 10;
const MAX_TASKS_PER_CHUNK: usize = 5;

#[derive(Debug, Default)]
pub struct BookIngestReport {
    pub source: String,
    pub chunks_processed: usize,
    pub facts_added: usize,
    pub tasks_added: usize,
    pub skipped: usize,
}

/// Ingest any text-like file. Extension determines parsing strategy.
pub fn ingest_book(path: impl AsRef<Path>, db: &Db) -> Result<BookIngestReport> {
    let path = path.as_ref();
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();

    match ext.as_str() {
        "txt" | "md" | "rst" | "tex" => {
            let text = std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?;
            ingest_text(&text, &path.to_string_lossy(), db)
        }
        "json" | "jsonl" => Err(anyhow::anyhow!(
            "use import_learning_file for JSON/JSONL files"
        )),
        other => Err(anyhow::anyhow!(
            "unsupported format '{}' — add pdf-extract/epub crates for PDF/EPUB",
            other
        )),
    }
}

/// Ingest raw text (book, article, web page, etc.) into the learning queue.
pub fn ingest_text(text: &str, source_id: &str, db: &Db) -> Result<BookIngestReport> {
    let mut report = BookIngestReport {
        source: source_id.to_string(),
        ..Default::default()
    };

    let chunks = chunk_text(text);
    let lr = LearningRepo::new(db);
    let wm = WorldModelRepo::new(db);

    for (i, chunk) in chunks.iter().enumerate() {
        report.chunks_processed += 1;
        let chunk_key = format!("{:016x}::chunk::{}", stable_hash(source_id), i);

        // Skip if already ingested (idempotent)
        if lr.learning_task(&chunk_key).unwrap_or(None).is_some() {
            report.skipped += 1;
            continue;
        }

        let domain = classify_domain(chunk);

        for fact in extract_facts(chunk, &domain, source_id) {
            let _ = wm.upsert_fact(&fact);
            report.facts_added += 1;
        }

        for task in extract_tasks(chunk, &domain, source_id, &chunk_key) {
            let _ = lr.upsert_learning_task(&task);
            report.tasks_added += 1;
        }
    }

    tracing::info!(
        "book-ingest: {} — {} chunks, {} facts, {} tasks, {} skipped",
        source_id,
        report.chunks_processed,
        report.facts_added,
        report.tasks_added,
        report.skipped,
    );
    Ok(report)
}

// ── Chunking ───────────────────────────────────────────────────────────────────

fn chunk_text(text: &str) -> Vec<String> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() {
        return vec![];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < words.len() {
        let end = (start + CHUNK_WORDS).min(words.len());
        chunks.push(words[start..end].join(" "));
        if end == words.len() {
            break;
        }
        start = end.saturating_sub(OVERLAP_WORDS);
    }
    chunks
}

// ── Domain classification ─────────────────────────────────────────────────────

pub fn classify_domain(text: &str) -> String {
    let lower = text.to_lowercase();
    let matchers: &[(&[&str], &str)] = &[
        (
            &["equation", "algebra", "polynomial", "variable", "solve for"],
            "algebra",
        ),
        (
            &[
                "predicate",
                "implication",
                "modus ponens",
                "inference",
                "∀",
                "∃",
            ],
            "logic",
        ),
        (
            &[
                "atom", "molecule", "bond", "element", "reaction", "chemical",
            ],
            "chemistry",
        ),
        (
            &[
                "force",
                "velocity",
                "acceleration",
                "momentum",
                "photon",
                "thermodynamics",
            ],
            "physics",
        ),
        (
            &[
                "function",
                "def ",
                "class ",
                "import",
                "return",
                "algorithm",
            ],
            "code",
        ),
        (
            &["fraction", "numerator", "denominator", "ratio"],
            "fractions",
        ),
        (
            &[
                "triangle", "circle", "angle", "geometry", "polygon", "theorem",
            ],
            "geometry",
        ),
        (
            &[
                "addition",
                "subtraction",
                "multiplication",
                "integer",
                "digit",
            ],
            "arithmetic",
        ),
    ];
    for (keywords, domain) in matchers {
        if keywords.iter().any(|kw| lower.contains(kw)) {
            return domain.to_string();
        }
    }
    "general".to_string()
}

// ── Fact extraction ───────────────────────────────────────────────────────────

fn extract_facts(chunk: &str, domain: &str, source: &str) -> Vec<Fact> {
    let mut facts = Vec::new();
    for sentence in chunk.split(['.', '!', '?', '\n']) {
        let s = sentence.trim();
        if s.len() < 20 || s.len() > 300 {
            continue;
        }
        if !s.contains(" is ")
            && !s.contains(" are ")
            && !s.contains(" means ")
            && !s.contains(" equals ")
            && !s.contains(" implies ")
        {
            continue;
        }
        let subject: String = s.split_whitespace().take(5).collect::<Vec<_>>().join(" ");
        let key = format!("{:016x}", stable_hash(&format!("{}{}", source, s)));
        facts.push(Fact {
            domain: domain.to_string(),
            subject,
            predicate: "description".to_string(),
            value: s.to_string(),
            key,
            confidence: 0.6,
            trust: 0.6,
            evidence_for: 1,
            evidence_against: 0,
            strength: "weak".to_string(),
            valid_until: None,
            source: source.to_string(),
        });
        if facts.len() >= MAX_FACTS_PER_CHUNK {
            break;
        }
    }
    facts
}

// ── Task extraction ────────────────────────────────────────────────────────────

fn extract_tasks(chunk: &str, domain: &str, source: &str, chunk_key: &str) -> Vec<LearningTask> {
    let mut tasks = Vec::new();
    let words: Vec<&str> = chunk.split_whitespace().collect();
    for window in words.windows(7) {
        let candidate = window.join(" ");
        if looks_like_expression(&candidate) {
            let task_key = format!("{}::expr::{:016x}", chunk_key, stable_hash(&candidate));
            tasks.push(LearningTask {
                task_key,
                domain: domain.to_string(),
                expression: candidate,
                source_kind: "book_ingest".to_string(),
                artifact_key: source.to_string(),
                suite_name: "book".to_string(),
                priority: 1.0,
                heldout: false,
                status: "pending".to_string(),
                attempts: 0,
                successes: 0,
                last_result: serde_json::Value::Null,
            });
        }
        if tasks.len() >= MAX_TASKS_PER_CHUNK {
            break;
        }
    }
    tasks
}

fn looks_like_expression(s: &str) -> bool {
    let has_op = s.contains('=') || s.contains('+') || s.contains('-');
    let has_var = s.chars().any(|c| c.is_alphabetic());
    let has_num = s.chars().any(|c| c.is_ascii_digit());
    let open = s.chars().filter(|&c| c == '(').count();
    let close = s.chars().filter(|&c| c == ')').count();
    has_op && has_var && has_num && open == close && s.len() < 80
}

fn stable_hash(s: &str) -> u64 {
    let mut h = DefaultHasher::new();
    s.hash(&mut h);
    h.finish()
}
