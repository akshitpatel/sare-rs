//! GitHub Ingestion Engine — Phase 3: Code Intelligence.
//!
//! This module provides the capability to scan and ingest source code
//! directly from GitHub repositories.
//!
//! It implements the `GitHubScanner` for repository discovery and
//! the `GitHubIngestor` for file-level acquisition.

use anyhow::Result;
use serde::{Deserialize, Serialize};

/// Result of a GitHub repository search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitHubRepo {
    pub name: String,
    pub full_name: String,
    pub html_url: String,
    pub stargazers_count: u64,
    pub language: Option<String>,
    pub default_branch: String,
}

/// Search response from GitHub API.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SearchResponse {
    pub items: Vec<GitHubRepo>,
}

pub struct GitHubScanner {
    client: reqwest::Client,
    _token: Option<String>,
}

impl GitHubScanner {
    pub fn new(token: Option<String>) -> Self {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "User-Agent",
            reqwest::header::HeaderValue::from_static("sare-rs-ingest"),
        );
        if let Some(ref t) = token {
            headers.insert(
                "Authorization",
                reqwest::header::HeaderValue::from_str(&format!("token {}", t)).unwrap(),
            );
        }

        Self {
            client: reqwest::Client::builder()
                .default_headers(headers)
                .build()
                .unwrap(),
            _token: token,
        }
    }

    /// Finds repositories based on a topic or query.
    pub async fn scan_repos(&self, query: &str) -> Result<Vec<GitHubRepo>> {
        let url = format!(
            "https://api.github.com/search/repositories?q={}&sort=stars&order=desc",
            query
        );
        let resp = self.client.get(&url).send().await?;
        if !resp.status().is_success() {
            let error_text = resp.text().await?;
            return Err(anyhow::anyhow!("GitHub API error: {}", error_text));
        }
        let search_resp: SearchResponse = resp.json().await?;
        Ok(search_resp.items)
    }
}

/// Represents a file or directory in a GitHub repository.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GitHubContent {
    pub name: String,
    pub path: String,
    pub sha: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub download_url: Option<String>,
}

pub struct GitHubIngestor {
    client: reqwest::Client,
    _token: Option<String>,
}

impl GitHubIngestor {
    pub fn new(token: Option<String>) -> Self {
        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert(
            "User-Agent",
            reqwest::header::HeaderValue::from_static("sare-rs-ingest"),
        );
        if let Some(ref t) = token {
            headers.insert(
                "Authorization",
                reqwest::header::HeaderValue::from_str(&format!("token {}", t)).unwrap(),
            );
        }

        Self {
            client: reqwest::Client::builder()
                .default_headers(headers)
                .build()
                .unwrap(),
            _token: token,
        }
    }

    /// Fetches the file tree for a repository path.
    pub async fn fetch_contents(
        &self,
        repo_full_name: &str,
        path: &str,
    ) -> Result<Vec<GitHubContent>> {
        let url = format!(
            "https://api.github.com/repos/{}/contents/{}",
            repo_full_name, path
        );
        let resp = self.client.get(&url).send().await?;
        if !resp.status().is_success() {
            let error_text = resp.text().await?;
            return Err(anyhow::anyhow!("GitHub API error: {}", error_text));
        }
        let contents: Vec<GitHubContent> = resp.json().await?;
        Ok(contents)
    }

    /// Downloads a single file's content.
    pub async fn download_file(&self, download_url: &str) -> Result<String> {
        let resp = self.client.get(download_url).send().await?;
        let text = resp.text().await?;
        Ok(text)
    }
}
