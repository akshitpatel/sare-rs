//! LLM bridge — replaces `python/sare/interface/llm_bridge.py`.
//!
//! Speaks the OpenAI-compatible `/v1/chat/completions` wire format so it
//! works against:
//! - **LM Studio** local (default, base_url `http://localhost:1234`)
//! - **OpenAI** (`https://api.openai.com/v1`)
//! - **DeepSeek / Ollama / any OpenAI-compatible endpoint**
//!
//! This is the adapter boundary. Modules that need LLM help call through
//! [`LlmClient`]; higher layers (synthesizer, teacher, world-hypothesis
//! generator) stay language-agnostic.
//!
//! ## CASCADE §0.3 additions
//! - [`LlmStats`] — per-session counters (calls, tokens, errors) serialisable
//!   to the `kv_state` table under key `"llm_bridge_stats"`.
//! - Concurrency limiter — tokio [`Semaphore`] caps in-flight requests to
//!   `max_parallel` (default 4, matching `llm_broker.py`).
//! - Oracle queue — [`OracleQueue`] / [`OracleRequest`] provide a
//!   fire-and-forget async channel for background hypothesis generation used
//!   by the world-model and reflection engine.

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicU32, AtomicU64, Ordering},
    Arc, Mutex,
};
use std::time::Duration;
use tokio::sync::{mpsc, Semaphore};

// ── Config ────────────────────────────────────────────────────────────────────

/// Configuration for a single LLM endpoint. Matches the shape of
/// `configs/llm.json` on the Python side so a future importer can re-use
/// the same file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LlmConfig {
    pub provider: String,
    pub base_url: String,
    pub model: String,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default = "default_timeout")]
    pub timeout_seconds: u64,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: u32,
    #[serde(default = "default_temperature")]
    pub temperature: f64,
    /// Maximum number of concurrent in-flight requests (default 4).
    #[serde(default = "default_max_parallel")]
    pub max_parallel: usize,
    /// Optional `HTTP-Referer` header. Required by OpenRouter, ignored by
    /// other providers. Defaults to a generic project URL.
    #[serde(default)]
    pub referer: Option<String>,
    /// Optional `X-Title` header. OpenRouter shows it in the dashboard.
    #[serde(default)]
    pub app_title: Option<String>,
}

fn default_timeout() -> u64 {
    120
}
fn default_max_tokens() -> u32 {
    2048
}
fn default_temperature() -> f64 {
    0.2
}
fn default_max_parallel() -> usize {
    4
}

impl LlmConfig {
    /// Default config targeting a local LM Studio instance — matches the
    /// current `configs/llm.json` in the Python repo.
    pub fn lm_studio_local() -> Self {
        Self {
            provider: "lmstudio".into(),
            base_url: "http://localhost:1234".into(),
            model: "local-model".into(),
            api_key: None,
            timeout_seconds: default_timeout(),
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            max_parallel: default_max_parallel(),
            referer: None,
            app_title: None,
        }
    }

    /// OpenRouter via DeepSeek v3.2 (or any other slug). Defaults are
    /// chosen to match what the rest of the codebase expects today.
    pub fn openrouter(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: "openrouter".into(),
            // The wire layer appends `/v1/chat/completions`, so this is
            // the right base for OpenRouter's OpenAI-compatible endpoint.
            base_url: "https://openrouter.ai/api".into(),
            model: model.into(),
            api_key: Some(api_key.into()),
            timeout_seconds: default_timeout(),
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            max_parallel: default_max_parallel(),
            referer: Some("https://github.com/sare-rs".into()),
            app_title: Some("sare-rs".into()),
        }
    }

    /// Build a config from environment variables. Returns `None` when
    /// neither `OPENROUTER_API_KEY` nor `SARE_LLM_API_KEY` is set, so
    /// callers can fall back to local LM Studio without surprise.
    ///
    /// Recognised env vars (in priority order for the API key):
    ///   - `OPENROUTER_API_KEY`   → also auto-selects the openrouter base
    ///   - `SARE_LLM_API_KEY`
    /// Plus optional overrides:
    ///   - `SARE_LLM_PROVIDER`    e.g. `openrouter`, `openai`, `lmstudio`
    ///   - `SARE_LLM_BASE_URL`    full base URL (omit `/v1/...`)
    ///   - `SARE_LLM_MODEL`       e.g. `deepseek/deepseek-v3.2-exp`
    ///   - `SARE_LLM_REFERER`     overrides default referer header
    ///   - `SARE_LLM_TITLE`       overrides default X-Title header
    pub fn from_env() -> Option<Self> {
        let api_key = std::env::var("OPENROUTER_API_KEY")
            .ok()
            .or_else(|| std::env::var("SARE_LLM_API_KEY").ok())?;
        let openrouter_default = std::env::var("OPENROUTER_API_KEY").is_ok();

        let provider = std::env::var("SARE_LLM_PROVIDER").unwrap_or_else(|_| {
            if openrouter_default {
                "openrouter".into()
            } else {
                "openai".into()
            }
        });
        let base_url =
            std::env::var("SARE_LLM_BASE_URL").unwrap_or_else(|_| match provider.as_str() {
                "openrouter" => "https://openrouter.ai/api".into(),
                "openai" => "https://api.openai.com".into(),
                _ => "http://localhost:1234".into(),
            });
        let model = std::env::var("SARE_LLM_MODEL").unwrap_or_else(|_| match provider.as_str() {
            "openrouter" => "deepseek/deepseek-v3.2-exp".into(),
            _ => "gpt-4o-mini".into(),
        });
        let referer = std::env::var("SARE_LLM_REFERER")
            .ok()
            .or_else(|| Some("https://github.com/sare-rs".into()));
        let app_title = std::env::var("SARE_LLM_TITLE")
            .ok()
            .or_else(|| Some("sare-rs".into()));

        Some(Self {
            provider,
            base_url,
            model,
            api_key: Some(api_key),
            timeout_seconds: default_timeout(),
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            max_parallel: default_max_parallel(),
            referer,
            app_title,
        })
    }
}

// ── Message types ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

impl ChatMessage {
    pub fn system(s: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: s.into(),
        }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: s.into(),
        }
    }
    pub fn assistant(s: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: s.into(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<ChatMessage>,
    /// Override the client's default max_tokens for this call.
    pub max_tokens: Option<u32>,
    pub temperature: Option<f64>,
}

impl ChatRequest {
    pub fn new(messages: Vec<ChatMessage>) -> Self {
        Self {
            messages,
            max_tokens: None,
            temperature: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub content: String,
    pub model: String,
    pub prompt_tokens: Option<u32>,
    pub completion_tokens: Option<u32>,
}

// ── Wire types (OpenAI-compatible) ────────────────────────────────────────────

#[derive(Serialize)]
struct WireRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    max_tokens: u32,
    temperature: f64,
    stream: bool,
}

#[derive(Deserialize)]
struct WireResponse {
    choices: Vec<WireChoice>,
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    usage: Option<WireUsage>,
}

#[derive(Deserialize)]
struct WireChoice {
    message: ChatMessage,
}

#[derive(Deserialize)]
struct WireUsage {
    #[serde(default)]
    prompt_tokens: Option<u32>,
    #[serde(default)]
    completion_tokens: Option<u32>,
}

// ── Stats ─────────────────────────────────────────────────────────────────────

/// Per-session call statistics, serialisable to the `kv_state` table under
/// the key `"llm_bridge_stats"`. Mirrors the Python `LlmBridge._stats` dict.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct LlmStats {
    pub total_calls: u64,
    pub total_prompt_tokens: u64,
    pub total_completion_tokens: u64,
    pub total_errors: u32,
}

/// Thread-safe atomic stats accumulator — wraps [`LlmStats`] without a Mutex.
#[derive(Debug, Default)]
pub struct AtomicLlmStats {
    total_calls: AtomicU64,
    total_prompt_tokens: AtomicU64,
    total_completion_tokens: AtomicU64,
    total_errors: AtomicU32,
}

impl AtomicLlmStats {
    pub fn snapshot(&self) -> LlmStats {
        LlmStats {
            total_calls: self.total_calls.load(Ordering::Relaxed),
            total_prompt_tokens: self.total_prompt_tokens.load(Ordering::Relaxed),
            total_completion_tokens: self.total_completion_tokens.load(Ordering::Relaxed),
            total_errors: self.total_errors.load(Ordering::Relaxed),
        }
    }

    fn record_success(&self, prompt: Option<u32>, completion: Option<u32>) {
        self.total_calls.fetch_add(1, Ordering::Relaxed);
        if let Some(p) = prompt {
            self.total_prompt_tokens
                .fetch_add(u64::from(p), Ordering::Relaxed);
        }
        if let Some(c) = completion {
            self.total_completion_tokens
                .fetch_add(u64::from(c), Ordering::Relaxed);
        }
    }

    fn record_error(&self) {
        self.total_calls.fetch_add(1, Ordering::Relaxed);
        self.total_errors.fetch_add(1, Ordering::Relaxed);
    }
}

// ── Oracle queue ──────────────────────────────────────────────────────────────

/// A single background hypothesis-generation request.
/// Callers post requests via [`OracleQueue::send`] and receive answers on
/// the embedded oneshot channel. This is the async oracle queue described in
/// CASCADE §0.3.
#[derive(Debug)]
pub struct OracleRequest {
    pub prompt: String,
    pub reply: tokio::sync::oneshot::Sender<Result<String>>,
}

/// Cloneable sender half that the world-model and reflection engine use to
/// fire background hypothesis tasks without blocking the solve loop.
#[derive(Clone, Debug)]
pub struct OracleQueue {
    tx: mpsc::UnboundedSender<OracleRequest>,
}

impl OracleQueue {
    /// Create a new queue. The returned receiver must be driven by
    /// [`LlmClient::drive_oracle_queue`].
    pub fn new() -> (Self, mpsc::UnboundedReceiver<OracleRequest>) {
        let (tx, rx) = mpsc::unbounded_channel();
        (Self { tx }, rx)
    }

    /// Send a hypothesis prompt asynchronously. Returns once the worker
    /// replies (or the queue is closed).
    pub async fn send(&self, prompt: String) -> Result<String> {
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(OracleRequest {
                prompt,
                reply: reply_tx,
            })
            .ok(); // best-effort; if receiver dropped, the await below errors
        reply_rx
            .await
            .unwrap_or_else(|_| bail!("oracle queue closed"))
    }

    /// Fire-and-forget queueing helper used by reflection/world-model paths.
    pub fn enqueue(&self, prompt: String) -> Result<()> {
        let (reply_tx, _reply_rx) = tokio::sync::oneshot::channel();
        self.tx
            .send(OracleRequest {
                prompt,
                reply: reply_tx,
            })
            .map_err(|_| anyhow::anyhow!("oracle queue closed"))?;
        Ok(())
    }
}

// ── Client ────────────────────────────────────────────────────────────────────

pub struct LlmClient {
    config: LlmConfig,
    http: reqwest::Client,
    semaphore: Arc<Semaphore>,
    pub stats: Arc<AtomicLlmStats>,
    oracle_queue: OracleQueue,
    oracle_rx: Mutex<Option<mpsc::UnboundedReceiver<OracleRequest>>>,
}

impl LlmClient {
    pub fn new(config: LlmConfig) -> Result<Self> {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(config.timeout_seconds))
            .build()
            .context("build reqwest client")?;
        let semaphore = Arc::new(Semaphore::new(config.max_parallel));
        let (oracle_queue, oracle_rx) = OracleQueue::new();
        Ok(Self {
            config,
            http,
            semaphore,
            stats: Arc::new(AtomicLlmStats::default()),
            oracle_queue,
            oracle_rx: Mutex::new(Some(oracle_rx)),
        })
    }

    pub fn config(&self) -> &LlmConfig {
        &self.config
    }

    /// Send a chat completion. Acquires a semaphore permit to cap concurrency,
    /// then POSTs to the OpenAI-compatible endpoint.
    pub async fn chat(&self, req: ChatRequest) -> Result<ChatResponse> {
        // Block until a permit is available (back-pressure / rate limiting).
        let _permit = self
            .semaphore
            .acquire()
            .await
            .context("llm semaphore closed")?;

        let url = format!(
            "{}/v1/chat/completions",
            self.config.base_url.trim_end_matches('/')
        );
        let payload = WireRequest {
            model: &self.config.model,
            messages: &req.messages,
            max_tokens: req.max_tokens.unwrap_or(self.config.max_tokens),
            temperature: req.temperature.unwrap_or(self.config.temperature),
            stream: false,
        };

        let mut builder = self.http.post(&url).json(&payload);
        builder = self.attach_auth_headers(builder);

        let resp = builder
            .send()
            .await
            .with_context(|| format!("POST {url}"))?;
        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            self.stats.record_error();
            bail!("LLM {} returned {}: {}", url, status, body);
        }
        let parsed: WireResponse = resp.json().await.context("parse chat response")?;
        let choice = parsed
            .choices
            .into_iter()
            .next()
            .context("LLM response had no choices")?;
        let response = ChatResponse {
            content: choice.message.content,
            model: parsed.model.unwrap_or_else(|| self.config.model.clone()),
            prompt_tokens: parsed.usage.as_ref().and_then(|u| u.prompt_tokens),
            completion_tokens: parsed.usage.as_ref().and_then(|u| u.completion_tokens),
        };
        self.stats
            .record_success(response.prompt_tokens, response.completion_tokens);
        Ok(response)
    }

    /// Quick health probe — returns `Ok(())` when the endpoint's `/v1/models`
    /// responds with 200. Does not cost any tokens.
    pub async fn ping(&self) -> Result<()> {
        let url = format!("{}/v1/models", self.config.base_url.trim_end_matches('/'));
        let mut builder = self.http.get(&url);
        builder = self.attach_auth_headers(builder);
        let resp = builder.send().await.with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            bail!("{} returned {}: {}", url, status, body);
        }
        Ok(())
    }

    /// Attach `Authorization`, `HTTP-Referer`, and `X-Title` headers as
    /// configured. Centralised so `chat` and `ping` cannot drift apart.
    fn attach_auth_headers(&self, mut builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        if let Some(key) = &self.config.api_key {
            if !key.is_empty() {
                builder = builder.bearer_auth(key);
            }
        }
        if let Some(referer) = &self.config.referer {
            if !referer.is_empty() {
                builder = builder.header("HTTP-Referer", referer);
            }
        }
        if let Some(title) = &self.config.app_title {
            if !title.is_empty() {
                builder = builder.header("X-Title", title);
            }
        }
        builder
    }

    /// Drive the oracle queue. Run this in a background `tokio::spawn`. Exits
    /// when the last [`OracleQueue`] sender is dropped.
    pub async fn drive_oracle_queue(
        self: Arc<Self>,
        mut rx: mpsc::UnboundedReceiver<OracleRequest>,
    ) {
        while let Some(req) = rx.recv().await {
            let client = Arc::clone(&self);
            tokio::spawn(async move {
                let result = client
                    .chat(ChatRequest::new(vec![ChatMessage::user(req.prompt)]))
                    .await
                    .map(|r| r.content);
                let _ = req.reply.send(result);
            });
        }
    }

    /// Fire-and-forget: sends `prompt` to the oracle queue without waiting for
    /// the response. Used by [`crate::world::WorldSimulator::hypothesis_if_surprised`].
    ///
    /// Returns an error only if the oracle queue channel has been closed.
    pub fn enqueue_oracle(&self, prompt: String) -> Result<()> {
        self.oracle_queue.enqueue(prompt)
    }

    /// Take ownership of the internal oracle receiver so a background worker
    /// can be spawned exactly once per client.
    pub fn take_oracle_receiver(&self) -> Result<mpsc::UnboundedReceiver<OracleRequest>> {
        self.oracle_rx
            .lock()
            .unwrap()
            .take()
            .context("oracle queue already started")
    }

    /// Start the background queue driver on the current Tokio runtime.
    pub fn start_oracle_driver(self: Arc<Self>) -> Result<()> {
        let rx = self.take_oracle_receiver()?;
        tokio::spawn(async move {
            self.drive_oracle_queue(rx).await;
        });
        Ok(())
    }

    /// Synchronous convenience wrapper for non-async callers (synthesizer,
    /// domain discoverer, evolver).  Creates a one-shot Tokio runtime, sends
    /// a single user message, returns the content string.
    pub fn complete_sync(&self, prompt: &str) -> Result<String> {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .context("build tokio runtime for complete_sync")?;
        let req = ChatRequest::new(vec![ChatMessage::user(prompt)]);
        let response = rt.block_on(self.chat(req))?;
        Ok(response.content)
    }

    /// Build an `LlmClient` from `configs/llm.json` if it exists; otherwise
    /// fall back to the default LM Studio local config.
    pub fn from_config_file() -> Result<Self> {
        let path = std::path::Path::new("configs/llm.json");
        let config = if path.exists() {
            let raw = std::fs::read_to_string(path).context("read configs/llm.json")?;
            serde_json::from_str::<LlmConfig>(&raw).context("parse configs/llm.json")?
        } else {
            LlmConfig::lm_studio_local()
        };
        Self::new(config)
    }
}

// ── Tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_points_at_lm_studio() {
        let c = LlmConfig::lm_studio_local();
        assert_eq!(c.provider, "lmstudio");
        assert_eq!(c.base_url, "http://localhost:1234");
        assert_eq!(c.model, "local-model");
        assert!(c.api_key.is_none());
        assert_eq!(c.max_parallel, 4);
    }

    #[test]
    fn chat_message_helpers_set_role() {
        assert_eq!(ChatMessage::system("x").role, "system");
        assert_eq!(ChatMessage::user("x").role, "user");
        assert_eq!(ChatMessage::assistant("x").role, "assistant");
    }

    #[test]
    fn config_serdes_through_json() {
        let c = LlmConfig::lm_studio_local();
        let s = serde_json::to_string(&c).unwrap();
        let back: LlmConfig = serde_json::from_str(&s).unwrap();
        assert_eq!(back.provider, c.provider);
        assert_eq!(back.model, c.model);
        assert_eq!(back.max_parallel, c.max_parallel);
    }

    #[test]
    fn atomic_stats_snapshot_is_consistent() {
        let stats = AtomicLlmStats::default();
        stats.record_success(Some(10), Some(20));
        stats.record_success(Some(5), None);
        stats.record_error();
        let snap = stats.snapshot();
        assert_eq!(snap.total_calls, 3);
        assert_eq!(snap.total_prompt_tokens, 15);
        assert_eq!(snap.total_completion_tokens, 20);
        assert_eq!(snap.total_errors, 1);
    }

    #[test]
    fn stats_serialises_to_json() {
        let snap = LlmStats {
            total_calls: 42,
            total_prompt_tokens: 1000,
            total_completion_tokens: 500,
            total_errors: 2,
        };
        let s = serde_json::to_string(&snap).unwrap();
        assert!(s.contains("42"));
    }

    #[tokio::test]
    async fn ping_fails_gracefully_on_unreachable_endpoint() {
        // Port 59999 almost certainly has nothing listening; ping should error
        // but not panic, and the error message should carry the URL.
        let client = LlmClient::new(LlmConfig {
            provider: "test".into(),
            base_url: "http://127.0.0.1:59999".into(),
            model: "test".into(),
            api_key: None,
            timeout_seconds: 1,
            max_tokens: 10,
            temperature: 0.0,
            max_parallel: 1,
            referer: None,
            app_title: None,
        })
        .unwrap();
        let err = client.ping().await.unwrap_err();
        assert!(format!("{err:#}").contains("127.0.0.1:59999"));
    }

    #[test]
    fn from_env_returns_none_without_api_key() {
        // Don't pollute global env in tests; just assert the no-key branch.
        // (We can't safely set env vars from a parallel test runner.)
        // If somehow OPENROUTER_API_KEY is set in the test env, this is a
        // soft assert: skip rather than fail.
        if std::env::var("OPENROUTER_API_KEY").is_ok() || std::env::var("SARE_LLM_API_KEY").is_ok()
        {
            return;
        }
        assert!(LlmConfig::from_env().is_none());
    }

    #[test]
    fn openrouter_helper_sets_referer_and_title() {
        let c = LlmConfig::openrouter("dummy", "deepseek/deepseek-v3.2-exp");
        assert_eq!(c.provider, "openrouter");
        assert_eq!(c.base_url, "https://openrouter.ai/api");
        assert_eq!(c.model, "deepseek/deepseek-v3.2-exp");
        assert!(c.referer.is_some());
        assert!(c.app_title.is_some());
    }

    #[tokio::test]
    async fn oracle_queue_channel_roundtrip() {
        // Verify the channel plumbing without an actual LLM.
        let (queue, mut rx) = OracleQueue::new();
        let (reply_tx, reply_rx) = tokio::sync::oneshot::channel::<Result<String>>();
        queue
            .tx
            .send(OracleRequest {
                prompt: "hello".into(),
                reply: reply_tx,
            })
            .unwrap();
        let req = rx.recv().await.unwrap();
        assert_eq!(req.prompt, "hello");
        // Simulate the worker replying.
        req.reply.send(Ok("world".into())).unwrap();
        let answer = reply_rx.await.unwrap().unwrap();
        assert_eq!(answer, "world");
    }
}
