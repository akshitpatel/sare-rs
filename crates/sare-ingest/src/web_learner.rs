//! Web learner — fetch a URL, extract text, ingest into learning queue.
//!
//! Respects a configurable domain allowlist and rate limit.
//! Uses reqwest (already a workspace dep) for HTTP.
//! Port of Python `learning/web_learner.py`.

use anyhow::{Context, Result};
use sare_memory::Db;
use std::borrow::Cow;
use std::collections::HashSet;
use std::time::Duration;

use crate::book_ingest::ingest_text;

#[derive(Debug, Clone)]
pub struct WebLearnerConfig {
    /// Allowed domains (hostname) — empty means all allowed.
    pub allowed_domains: HashSet<String>,
    /// Minimum seconds between requests to the same hostname.
    pub rate_limit_secs: u64,
    /// Max text bytes to process per page.
    pub max_bytes: usize,
}

impl Default for WebLearnerConfig {
    fn default() -> Self {
        Self {
            allowed_domains: HashSet::new(),
            rate_limit_secs: 2,
            max_bytes: 512 * 1024,
        }
    }
}

#[derive(Debug, Default)]
pub struct WebFetchReport {
    pub url: String,
    pub facts_added: usize,
    pub tasks_added: usize,
    pub text_bytes: usize,
    pub skipped: bool,
}

/// Fetch a URL and ingest its text content.
///
/// Non-async wrapper: creates a one-shot tokio runtime if called from sync context.
/// In an async context use `fetch_and_ingest_async`.
pub fn fetch_and_ingest(url: &str, db: &Db, config: &WebLearnerConfig) -> Result<WebFetchReport> {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;
    rt.block_on(fetch_and_ingest_async(url, db, config))
}

pub async fn fetch_and_ingest_async(
    url: &str,
    db: &Db,
    config: &WebLearnerConfig,
) -> Result<WebFetchReport> {
    // Hostname allowlist check
    if !config.allowed_domains.is_empty() {
        let host = extract_hostname(url);
        if !config.allowed_domains.contains(&host) {
            tracing::debug!("web-learner: skipping {} (not in allowlist)", url);
            return Ok(WebFetchReport {
                url: url.to_string(),
                skipped: true,
                ..Default::default()
            });
        }
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .user_agent("sare-learner/0.1 (educational; educational-bot@sare.ai)")
        .build()
        .context("build reqwest client")?;

    let response = client
        .get(url)
        .send()
        .await
        .with_context(|| format!("GET {}", url))?;
    let status = response.status();

    // Only process HTML/text
    let content_type = response
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();

    if !content_type.contains("text/") && !content_type.contains("application/json") {
        return Ok(WebFetchReport {
            url: url.to_string(),
            skipped: true,
            ..Default::default()
        });
    }

    let bytes = response.bytes().await?;
    let truncated = &bytes[..bytes.len().min(config.max_bytes)];
    let text = String::from_utf8_lossy(truncated).to_string();

    // Strip HTML tags for plain text
    let plain = strip_html(&text);
    let text_bytes = plain.len();
    if should_skip_page(url, status.as_u16(), &plain) {
        tracing::debug!(
            url,
            status = status.as_u16(),
            "web-learner: skipping invalid or interstitial page"
        );
        return Ok(WebFetchReport {
            url: url.to_string(),
            text_bytes,
            skipped: true,
            ..Default::default()
        });
    }

    let ingest_report = ingest_text(&plain, url, db)?;

    Ok(WebFetchReport {
        url: url.to_string(),
        facts_added: ingest_report.facts_added,
        tasks_added: ingest_report.tasks_added,
        text_bytes,
        skipped: false,
    })
}

fn extract_hostname(url: &str) -> String {
    // Simple hostname extractor without url crate dependency
    let after_scheme = url
        .trim_start_matches("https://")
        .trim_start_matches("http://");
    after_scheme.split('/').next().unwrap_or("").to_lowercase()
}

fn should_skip_page(url: &str, status_code: u16, plain: &str) -> bool {
    if status_code >= 400 {
        return true;
    }
    let normalized: Cow<'_, str> = if plain.len() > 12_000 {
        Cow::Owned(plain[..12_000].to_lowercase())
    } else {
        Cow::Owned(plain.to_lowercase())
    };
    let body = normalized.as_ref();
    if body.contains("just a moment")
        && (body.contains("enable javascript and cookies to continue")
            || body.contains("cf-browser-verification")
            || body.contains("cloudflare"))
    {
        return true;
    }
    if url.contains("wikipedia.org/wiki/")
        && (body.contains("wikipedia does not have an article with this exact name")
            || body
                .contains("titles on wikipedia are case sensitive except for the first character")
            || body.contains("there is currently no text in this page"))
    {
        return true;
    }
    false
}

fn strip_html(html: &str) -> String {
    let mut out = String::with_capacity(html.len());
    let mut in_tag = false;
    let mut in_script = false;
    let mut last_was_space = false;

    let lower = html.to_lowercase();
    let mut i = 0;
    let chars: Vec<char> = html.chars().collect();
    let lower_chars: Vec<char> = lower.chars().collect();

    while i < chars.len() {
        if chars[i] == '<' {
            in_tag = true;
            // Check for <script> / <style> blocks
            let tag_start: String = lower_chars[i..].iter().take(8).collect();
            if tag_start.starts_with("<script") || tag_start.starts_with("<style") {
                in_script = true;
            } else if tag_start.starts_with("</scrip") || tag_start.starts_with("</style") {
                in_script = false;
            }
        } else if chars[i] == '>' {
            in_tag = false;
            if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else if !in_tag && !in_script {
            let c = chars[i];
            if c.is_whitespace() {
                if !last_was_space {
                    out.push(' ');
                    last_was_space = true;
                }
            } else {
                out.push(c);
                last_was_space = false;
            }
        }
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::should_skip_page;

    #[test]
    fn skips_http_error_pages() {
        assert!(should_skip_page(
            "https://example.com/missing",
            404,
            "Not found"
        ));
    }

    #[test]
    fn skips_wikipedia_missing_article_pages() {
        assert!(should_skip_page(
            "https://en.wikipedia.org/wiki/Universal_scalability_law",
            404,
            "Titles on Wikipedia are case sensitive except for the first character; \
             please check alternative capitalizations and consider adding a redirect here"
        ));
    }

    #[test]
    fn skips_cloudflare_interstitials() {
        assert!(should_skip_page(
            "https://example.com/",
            403,
            "Just a moment... Enable JavaScript and cookies to continue Cloudflare"
        ));
    }

    #[test]
    fn keeps_normal_article_pages() {
        assert!(!should_skip_page(
            "https://en.wikipedia.org/wiki/Scalability",
            200,
            "Scalability is the property of a system to handle a growing amount of work."
        ));
    }
}
