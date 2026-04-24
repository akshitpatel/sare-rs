//! Global Workspace — Attention-bid based broadcast system (Baars 1988).
//!
//! Replaces `python/sare/cognition/global_workspace.py`.
//!
//! Modules "bid" for global attention by submitting AttentionBids.
//! The workspace selects the highest-bid module each cycle and broadcasts
//! its content to all subscribers — making it the current "focus of attention."
//!
//! This is the closest we can get to unified consciousness in a symbolic system.
//!
//! Modules: CurriculumGenerator, WorldModel, SelfModel, Homeostasis, GoalSetter

use crate::event_bus::{publish, subscribe};
use chrono::Utc;
use serde_json::Value;
use std::collections::VecDeque;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;
use tokio::time::interval;
use tracing::{debug, info};

/// Default broadcast interval in seconds.
pub const DEFAULT_BROADCAST_INTERVAL_SECS: u64 = 5;

/// Decay half-life in seconds (bids decay to 50% after this time).
pub const BID_DECAY_HALFLIFE_SECS: f64 = 30.0;
pub const RECENT_WINNER_LIMIT: usize = 12;

/// An attention bid submitted by a module.
#[derive(Debug, Clone)]
pub struct AttentionBid {
    /// Module name (e.g., "WorldModel", "CurriculumGenerator").
    pub module: String,
    /// Content being broadcast (arbitrary JSON).
    pub content: Value,
    /// Urgency 0-1 (higher = more urgent).
    pub urgency: f64,
    /// Estimated relevance 0-1 to current system goals.
    pub relevance: f64,
    /// When the bid was submitted.
    pub timestamp: Instant,
}

impl AttentionBid {
    /// Create a new attention bid.
    pub fn new(module: &str, content: Value, urgency: f64, relevance: f64) -> Self {
        Self {
            module: module.to_string(),
            content,
            urgency: urgency.clamp(0.0, 1.0),
            relevance: relevance.clamp(0.0, 1.0),
            timestamp: Instant::now(),
        }
    }

    /// Calculate the bid score with time decay.
    ///
    /// Score = (urgency * 0.6 + relevance * 0.4) * decay
    ///
    /// Decay: 1.0 at t=0, 0.5 at t=30s, minimum 0.1
    pub fn score(&self) -> f64 {
        let age_secs = self.timestamp.elapsed().as_secs_f64();
        let decay = (1.0 - age_secs / BID_DECAY_HALFLIFE_SECS).max(0.1);
        let importance = self.urgency * 0.6 + self.relevance * 0.4;
        importance * decay
    }

    /// Check if the bid has expired (older than 2 minutes).
    pub fn is_expired(&self) -> bool {
        self.timestamp.elapsed() > Duration::from_secs(120)
    }
}

/// Listener callback type for broadcast events.
pub type BroadcastListener = Arc<dyn Fn(&AttentionBid) + Send + Sync>;

/// Global Workspace — Attention-competition system.
///
/// Every BROADCAST_INTERVAL seconds, the highest-scored bid "wins"
/// and its content is broadcast to all registered listeners.
pub struct GlobalWorkspace {
    /// Pending bids from modules.
    bids: RwLock<VecDeque<AttentionBid>>,
    /// Broadcast listeners.
    listeners: RwLock<Vec<BroadcastListener>>,
    /// Interval between broadcasts.
    broadcast_interval: Duration,
    /// Count of broadcasts performed.
    broadcast_count: RwLock<u64>,
    /// Last winner (for metrics).
    last_winner: RwLock<Option<String>>,
    /// Last winning bid (for control integration).
    last_winning_bid: RwLock<Option<AttentionBid>>,
    /// Recent winners for short-term focus history.
    recent_winners: RwLock<VecDeque<AttentionBid>>,
    /// Whether the workspace is active.
    active: RwLock<bool>,
}

impl std::fmt::Debug for GlobalWorkspace {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalWorkspace")
            .field("broadcast_interval", &self.broadcast_interval)
            .finish_non_exhaustive()
    }
}

impl GlobalWorkspace {
    /// Create a new GlobalWorkspace.
    pub fn new() -> Self {
        Self::with_interval(Duration::from_secs(DEFAULT_BROADCAST_INTERVAL_SECS))
    }

    /// Create with custom broadcast interval.
    pub fn with_interval(interval: Duration) -> Self {
        Self {
            bids: RwLock::new(VecDeque::new()),
            listeners: RwLock::new(Vec::new()),
            broadcast_interval: interval,
            broadcast_count: RwLock::new(0),
            last_winner: RwLock::new(None),
            last_winning_bid: RwLock::new(None),
            recent_winners: RwLock::new(VecDeque::with_capacity(RECENT_WINNER_LIMIT)),
            active: RwLock::new(true),
        }
    }

    /// Submit an attention bid from a module.
    ///
    /// Only the most recent bid per module is kept.
    pub async fn submit_bid(&self, module: &str, content: Value, urgency: f64, relevance: f64) {
        let mut bids = self.bids.write().await;

        // Remove existing bid from this module (keep only latest)
        bids.retain(|b| b.module != module);

        // Add new bid
        let bid = AttentionBid::new(module, content, urgency, relevance);
        bids.push_back(bid);

        debug!(
            "Bid submitted: module={}, urgency={}, relevance={}",
            module, urgency, relevance
        );
    }

    /// Register a listener for broadcast events.
    pub async fn register_listener<F>(&self, callback: F)
    where
        F: Fn(&AttentionBid) + Send + Sync + 'static,
    {
        let mut listeners = self.listeners.write().await;
        listeners.push(Arc::new(callback));
        debug!("Registered broadcast listener (total: {})", listeners.len());
    }

    /// Get the current number of pending bids.
    pub async fn bid_count(&self) -> usize {
        let bids = self.bids.read().await;
        bids.len()
    }

    /// Get the current number of listeners.
    pub async fn listener_count(&self) -> usize {
        let listeners = self.listeners.read().await;
        listeners.len()
    }

    /// Get metrics about the workspace.
    pub async fn metrics(&self) -> WorkspaceMetrics {
        let recent_winners = self
            .recent_winners
            .read()
            .await
            .iter()
            .map(|bid| bid.module.clone())
            .collect();
        WorkspaceMetrics {
            bid_count: self.bid_count().await,
            listener_count: self.listener_count().await,
            broadcast_count: *self.broadcast_count.read().await,
            last_winner: self.last_winner.read().await.clone(),
            recent_winners,
            is_active: *self.active.read().await,
        }
    }

    pub async fn select_once(&self) {
        self.perform_broadcast().await;
    }

    pub async fn last_winner(&self) -> Option<AttentionBid> {
        self.last_winning_bid.read().await.clone()
    }

    pub async fn recent_winners(&self) -> Vec<AttentionBid> {
        self.recent_winners.read().await.iter().cloned().collect()
    }

    /// Run the broadcast loop.
    ///
    /// This should be spawned as a background task.
    pub async fn run_broadcast_loop(self: Arc<Self>) {
        let mut ticker = interval(self.broadcast_interval);

        info!(
            "GlobalWorkspace broadcast loop started (interval: {:?})",
            self.broadcast_interval
        );

        loop {
            ticker.tick().await;

            let active = *self.active.read().await;
            if !active {
                debug!("GlobalWorkspace is inactive, skipping broadcast");
                continue;
            }

            self.perform_broadcast().await;
        }
    }

    /// Perform a single broadcast cycle.
    async fn perform_broadcast(&self) {
        let mut bids = self.bids.write().await;

        // Remove expired bids
        let original_count = bids.len();
        bids.retain(|b| !b.is_expired());
        let removed = original_count - bids.len();
        if removed > 0 {
            debug!("Removed {} expired bids", removed);
        }

        if bids.is_empty() {
            debug!("No bids to broadcast");
            return;
        }

        // Find highest-scoring bid
        let winner = bids
            .iter()
            .max_by(|a, b| a.score().partial_cmp(&b.score()).unwrap())
            .cloned();

        if let Some(winner) = winner {
            // Remove winner from bids (it's being consumed)
            bids.retain(|b| b.module != winner.module);

            info!(
                "Broadcasting: module={}, score={:.3}, urgency={:.2}, relevance={:.2}",
                winner.module,
                winner.score(),
                winner.urgency,
                winner.relevance
            );

            // Update metrics
            *self.last_winner.write().await = Some(winner.module.clone());
            *self.last_winning_bid.write().await = Some(winner.clone());
            {
                let mut recent = self.recent_winners.write().await;
                recent.push_front(winner.clone());
                while recent.len() > RECENT_WINNER_LIMIT {
                    recent.pop_back();
                }
            }
            *self.broadcast_count.write().await += 1;

            // Notify listeners
            let listeners = self.listeners.read().await;
            for listener in listeners.iter() {
                let listener = Arc::clone(listener);
                let winner_clone = winner.clone();
                tokio::spawn(async move {
                    listener(&winner_clone);
                });
            }

            // Publish to event bus for wider distribution
            publish(
                "global_workspace_broadcast",
                serde_json::json!({
                    "winner_module": winner.module,
                    "content": winner.content,
                    "score": winner.score(),
                    "timestamp": Utc::now().to_rfc3339(),
                }),
            );
        }
    }

    /// Stop the broadcast loop.
    pub async fn stop(&self) {
        *self.active.write().await = false;
        info!("GlobalWorkspace stopped");
    }

    /// Start (or restart) the broadcast loop.
    pub async fn start(&self) {
        *self.active.write().await = true;
        info!("GlobalWorkspace started");
    }

    /// Wire to the event bus for automatic bid submission.
    ///
    /// This connects the workspace to system events:
    /// - "attention_bid" events → submit_bid()
    /// - "surprise_high" events → auto-bid for WorldModel
    pub async fn wire_to_event_bus(self: Arc<Self>) {
        let ws_clone = Arc::clone(&self);

        // Subscribe to attention_bid events
        subscribe("attention_bid", move |data: &serde_json::Value| {
            let module = data
                .get("module")
                .and_then(|m| m.as_str())
                .map(String::from);
            let content = data.get("content").cloned();
            let urgency = data.get("urgency").and_then(|u| u.as_f64()).unwrap_or(0.5);
            let relevance = data
                .get("relevance")
                .and_then(|r| r.as_f64())
                .unwrap_or(0.5);

            if let (Some(module), Some(content)) = (module, content) {
                let ws = Arc::clone(&ws_clone);
                tokio::spawn(async move {
                    ws.submit_bid(&module, content, urgency, relevance).await;
                });
            }
        })
        .await;

        let ws_clone2 = Arc::clone(&self);

        // Subscribe to surprise_high events for auto-bidding
        subscribe("surprise_high", move |data| {
            if let Some(surprise) = data.get("avg_surprise").and_then(|s| s.as_f64()) {
                if surprise > 2.0 {
                    // High surprise → WorldModel automatically bids
                    let ws = Arc::clone(&ws_clone2);
                    let data_clone = data.clone();

                    tokio::spawn(async move {
                        ws.submit_bid(
                            "WorldModel",
                            data_clone,
                            (surprise / 3.0).min(1.0), // urgency proportional to surprise
                            0.9,                       // high relevance
                        )
                        .await;
                    });
                }
            }
        })
        .await;

        info!("GlobalWorkspace wired to event bus");
    }
}

impl Default for GlobalWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

/// Workspace metrics for monitoring.
#[derive(Debug, Clone)]
pub struct WorkspaceMetrics {
    pub bid_count: usize,
    pub listener_count: usize,
    pub broadcast_count: u64,
    pub last_winner: Option<String>,
    pub recent_winners: Vec<String>,
    pub is_active: bool,
}

/// Convenience type alias for the GlobalWorkspace.
pub type GlobalWorkspaceRef = Arc<GlobalWorkspace>;

/// Initialize and spawn the GlobalWorkspace.
///
/// Returns the workspace handle and spawns the broadcast loop.
pub fn init_global_workspace() -> GlobalWorkspaceRef {
    let ws = Arc::new(GlobalWorkspace::new());
    let ws_clone = Arc::clone(&ws);

    tokio::spawn(async move {
        ws_clone.run_broadcast_loop().await;
    });

    ws
}

/// Initialize with custom broadcast interval.
pub fn init_global_workspace_with_interval(interval: Duration) -> GlobalWorkspaceRef {
    let ws = Arc::new(GlobalWorkspace::with_interval(interval));
    let ws_clone = Arc::clone(&ws);

    tokio::spawn(async move {
        ws_clone.run_broadcast_loop().await;
    });

    ws
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn test_attention_bid_scoring() {
        let bid = AttentionBid::new("Test", json!({}), 1.0, 1.0);

        // Fresh bid should have high score
        let score = bid.score();
        assert!(
            score > 0.9,
            "Fresh bid should have score > 0.9, got {}",
            score
        );

        // Score should decay over time
        tokio::time::sleep(Duration::from_millis(100)).await;
        let later_score = bid.score();
        assert!(
            later_score < score,
            "Score should decay over time: {} -> {}",
            score,
            later_score
        );
    }

    #[tokio::test]
    async fn test_bid_expiration() {
        let bid = AttentionBid::new("Test", json!({}), 0.5, 0.5);
        assert!(!bid.is_expired());

        // Create an old bid manually
        let old_bid = AttentionBid {
            module: "Old".to_string(),
            content: json!({}),
            urgency: 0.5,
            relevance: 0.5,
            timestamp: Instant::now() - Duration::from_secs(125),
        };
        assert!(old_bid.is_expired());
    }

    #[tokio::test]
    async fn test_workspace_bid_submission() {
        let ws = GlobalWorkspace::new();

        ws.submit_bid("Module1", json!({"key": "value1"}), 0.8, 0.9)
            .await;
        ws.submit_bid("Module2", json!({"key": "value2"}), 0.7, 0.8)
            .await;

        assert_eq!(ws.bid_count().await, 2);

        // Submitting again from Module1 should replace the old bid
        ws.submit_bid("Module1", json!({"key": "value3"}), 0.9, 0.95)
            .await;
        assert_eq!(ws.bid_count().await, 2); // Still 2, not 3
    }

    #[tokio::test]
    async fn test_workspace_broadcast() {
        let ws = Arc::new(GlobalWorkspace::with_interval(Duration::from_secs(60)));
        let counter = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&counter);

        // Register listener
        ws.register_listener(move |bid| {
            if bid.module == "TestModule" {
                c.fetch_add(1, Ordering::SeqCst);
            }
        })
        .await;

        // Submit bid
        ws.submit_bid("TestModule", json!({"test": true}), 1.0, 1.0)
            .await;

        // Manually trigger broadcast
        ws.perform_broadcast().await;

        // Wait for async handler
        tokio::time::sleep(Duration::from_millis(50)).await;

        assert_eq!(counter.load(Ordering::SeqCst), 1);
        assert_eq!(ws.metrics().await.broadcast_count, 1);
        assert_eq!(
            ws.metrics().await.last_winner,
            Some("TestModule".to_string())
        );
    }

    #[tokio::test]
    async fn test_highest_score_wins() {
        let ws = Arc::new(GlobalWorkspace::with_interval(Duration::from_secs(60)));
        let winner = Arc::new(std::sync::Mutex::new(String::new()));
        let w = Arc::clone(&winner);

        ws.register_listener(move |bid| {
            let mut w = w.lock().unwrap();
            *w = bid.module.clone();
        })
        .await;

        // Submit multiple bids
        ws.submit_bid("Low", json!({}), 0.1, 0.1).await;
        ws.submit_bid("High", json!({}), 1.0, 1.0).await;
        ws.submit_bid("Medium", json!({}), 0.5, 0.5).await;

        // Manually trigger broadcast
        ws.perform_broadcast().await;
        tokio::time::sleep(Duration::from_millis(50)).await;

        // High should win
        let w = winner.lock().unwrap();
        assert_eq!(*w, "High");
    }

    #[tokio::test]
    async fn test_workspace_stop_start() {
        let ws = GlobalWorkspace::new();

        assert!(ws.metrics().await.is_active);

        ws.stop().await;
        assert!(!ws.metrics().await.is_active);

        ws.start().await;
        assert!(ws.metrics().await.is_active);
    }

    #[tokio::test]
    async fn test_bid_clamping() {
        // Test urgency clamping
        let bid1 = AttentionBid::new("Test", json!({}), 1.5, 0.5);
        assert_eq!(bid1.urgency, 1.0);

        let bid2 = AttentionBid::new("Test", json!({}), -0.5, 0.5);
        assert_eq!(bid2.urgency, 0.0);

        // Test relevance clamping
        let bid3 = AttentionBid::new("Test", json!({}), 0.5, 1.5);
        assert_eq!(bid3.relevance, 1.0);

        let bid4 = AttentionBid::new("Test", json!({}), 0.5, -0.5);
        assert_eq!(bid4.relevance, 0.0);
    }
}
