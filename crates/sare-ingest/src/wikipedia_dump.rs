//! Wikipedia dump ingester — streams bz2-compressed enwiki XML dumps.
//!
//! Uses the `bzip2` crate (already a workspace dep) for decompression and
//! a naive state-machine XML parser to avoid `quick-xml` dependency.
//!
//! Extracts article title + first ~2000 chars of text, classifies domain,
//! ingests as facts + learning tasks via `ingest_text`.
//!
//! Usage:
//!   ingest_wikipedia_dump("enwiki-latest-pages-articles.xml.bz2", db, None)
//!
//! Port of Python `learning/wikipedia_dump_ingester.py`.

use anyhow::{Context, Result};
use bzip2::read::BzDecoder;
use sare_memory::Db;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use crate::book_ingest::ingest_text;

#[derive(Debug, Default)]
pub struct WikiIngestReport {
    pub articles_processed: usize,
    pub facts_added: usize,
    pub tasks_added: usize,
    pub errors: usize,
}

/// Stream-ingest a Wikipedia XML dump (optionally bz2-compressed).
/// `max_articles`: stop after this many (None = unlimited).
pub fn ingest_wikipedia_dump(
    path: impl AsRef<Path>,
    db: &Db,
    max_articles: Option<usize>,
) -> Result<WikiIngestReport> {
    let path = path.as_ref();
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;

    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    let mut report = WikiIngestReport::default();

    if ext == "bz2" {
        let decoder = BzDecoder::new(file);
        let reader = BufReader::new(decoder);
        process_xml_stream(reader, db, max_articles, &mut report)?;
    } else {
        let reader = BufReader::new(file);
        process_xml_stream(reader, db, max_articles, &mut report)?;
    }

    tracing::info!(
        "wikipedia-dump: {} articles, {} facts, {} tasks, {} errors",
        report.articles_processed,
        report.facts_added,
        report.tasks_added,
        report.errors,
    );
    Ok(report)
}

fn process_xml_stream<R: Read>(
    reader: BufReader<R>,
    db: &Db,
    max_articles: Option<usize>,
    report: &mut WikiIngestReport,
) -> Result<()> {
    let limit = max_articles.unwrap_or(usize::MAX);

    let mut current_title = String::new();
    let mut current_text = String::new();
    let mut in_title = false;
    let mut in_text = false;
    let mut in_redirect = false;

    for line_res in reader.lines() {
        if report.articles_processed >= limit {
            break;
        }
        let line = match line_res {
            Ok(l) => l,
            Err(_) => continue,
        };
        let trimmed = line.trim();

        if trimmed.contains("<title>") {
            let t = extract_between(trimmed, "<title>", "</title>");
            if !t.is_empty() {
                current_title = t;
                in_title = false;
            } else {
                in_title = true;
                current_title.clear();
            }
            current_text.clear();
            in_redirect = false;
        } else if in_title {
            if trimmed.contains("</title>") {
                current_title.push_str(&extract_before(trimmed, "</title>"));
                in_title = false;
            } else {
                current_title.push_str(trimmed);
            }
        } else if trimmed.contains("<redirect") || trimmed.starts_with("#REDIRECT") {
            in_redirect = true;
        } else if trimmed.contains("<text") {
            let after = extract_after_first(trimmed, ">");
            if trimmed.contains("</text>") {
                if !in_redirect && !current_title.is_empty() {
                    let text = extract_before(&after, "</text>");
                    process_article(&current_title, &text, db, report);
                }
                in_text = false;
            } else {
                current_text = after;
                in_text = true;
            }
        } else if in_text {
            if trimmed.contains("</text>") {
                current_text.push(' ');
                current_text.push_str(&extract_before(trimmed, "</text>"));
                in_text = false;
                if !in_redirect && !current_title.is_empty() && current_text.len() > 100 {
                    process_article(&current_title, &current_text, db, report);
                }
                current_text.clear();
            } else if current_text.len() < 4000 {
                current_text.push(' ');
                current_text.push_str(trimmed);
            }
        }
    }
    Ok(())
}

fn process_article(title: &str, text: &str, db: &Db, report: &mut WikiIngestReport) {
    // Skip disambiguation, file, and template pages
    if title.contains("(disambiguation)")
        || title.starts_with("File:")
        || title.starts_with("Template:")
        || title.starts_with("Wikipedia:")
        || title.starts_with("Category:")
    {
        return;
    }

    let clean = clean_wiki_markup(text);
    if clean.len() < 100 {
        return;
    }

    let source_id = format!("wikipedia::{}", title);
    match ingest_text(&clean, &source_id, db) {
        Ok(r) => {
            report.articles_processed += 1;
            report.facts_added += r.facts_added;
            report.tasks_added += r.tasks_added;
        }
        Err(e) => {
            tracing::debug!("wikipedia-dump: error on '{}': {}", title, e);
            report.errors += 1;
        }
    }
}

fn clean_wiki_markup(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut depth = 0usize;
    let mut skip_until: Option<char> = None;
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        match skip_until {
            Some(c) if chars[i] == c => {
                skip_until = None;
                i += 1;
                continue;
            }
            Some(_) => {
                i += 1;
                continue;
            }
            None => {}
        }

        if i + 1 < chars.len() && chars[i] == '{' && chars[i + 1] == '{' {
            depth += 1;
            i += 2;
            continue;
        }
        if i + 1 < chars.len() && chars[i] == '}' && chars[i + 1] == '}' {
            depth = depth.saturating_sub(1);
            i += 2;
            continue;
        }
        if depth > 0 {
            i += 1;
            continue;
        }
        // Skip [[File:...]] and [[Image:...]]
        if i + 1 < chars.len() && chars[i] == '[' && chars[i + 1] == '[' {
            // scan to closing ]]
            let rest: String = chars[i..].iter().take(20).collect();
            if rest.starts_with("[[File:") || rest.starts_with("[[Image:") {
                while i < chars.len() {
                    if i + 1 < chars.len() && chars[i] == ']' && chars[i + 1] == ']' {
                        i += 2;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
        }
        // Wiki links [[target|display]] → keep display part
        if i + 1 < chars.len() && chars[i] == '[' && chars[i + 1] == '[' {
            i += 2;
            let mut link_buf = String::new();
            while i < chars.len() {
                if i + 1 < chars.len() && chars[i] == ']' && chars[i + 1] == ']' {
                    i += 2;
                    break;
                }
                link_buf.push(chars[i]);
                i += 1;
            }
            // If "target|display" take display, else take target
            let display = link_buf
                .splitn(2, '|')
                .last()
                .unwrap_or(&link_buf)
                .trim()
                .to_string();
            out.push_str(&display);
            continue;
        }
        // Headings: strip = signs
        if chars[i] == '=' {
            while i < chars.len() && chars[i] == '=' {
                i += 1;
            }
            out.push(' ');
            continue;
        }
        // HTML tags
        if chars[i] == '<' {
            while i < chars.len() && chars[i] != '>' {
                i += 1;
            }
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn extract_between(s: &str, open: &str, close: &str) -> String {
    if let Some(start) = s.find(open) {
        let rest = &s[start + open.len()..];
        if let Some(end) = rest.find(close) {
            return rest[..end].to_string();
        }
    }
    String::new()
}

fn extract_before(s: &str, pattern: &str) -> String {
    s.find(pattern)
        .map(|i| s[..i].to_string())
        .unwrap_or_else(|| s.to_string())
}

fn extract_after_first(s: &str, pattern: &str) -> String {
    s.find(pattern)
        .map(|i| s[i + pattern.len()..].to_string())
        .unwrap_or_default()
}
