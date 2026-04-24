//! Event Bus — thread-safe pub/sub system for reactive wiring.
//!
//! Replaces `python/sare/core/event_bus.py`.
//!
//! Provides a singleton, async-aware event bus for decoupled module communication.
//! Events are dispatched asynchronously to avoid blocking the publisher.
//!
//! Usage:
//! ```no_run
//! # use sare_runtime::{init_event_bus, get_event_bus};
//! # use serde_json::json;
//! let _bus = init_event_bus();
//! let bus = get_event_bus();
//! bus.publish("surprise_high", json!({"avg_surprise": 2.5}));
//! ```

use serde_json::Value;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::{mpsc, RwLock};
use tracing::{debug, error};

/// Event handler trait — can be implemented by any closure or struct.
pub trait EventHandler: Send + Sync {
    fn handle(&self, data: &Value);
}

impl<F> EventHandler for F
where
    F: Fn(&Value) + Send + Sync,
{
    fn handle(&self, data: &Value) {
        (self)(data);
    }
}

/// Internal event message for dispatch.
#[derive(Debug, Clone)]
struct EventMessage {
    event: String,
    data: Value,
}

/// EventBus — async-aware pub/sub event system.
///
/// Handlers are called asynchronously to avoid blocking the publisher.
/// Each handler runs in its own task, and failures are isolated.
pub struct EventBus {
    /// Map of event names to their handlers (wrapped in Arc for sharing).
    handlers: RwLock<HashMap<String, Vec<Arc<dyn EventHandler>>>>,
    /// Channel for async event dispatch.
    sender: mpsc::UnboundedSender<EventMessage>,
}

impl std::fmt::Debug for EventBus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EventBus").finish_non_exhaustive()
    }
}

impl EventBus {
    /// Create a new EventBus with async dispatch.
    fn new() -> (Self, mpsc::UnboundedReceiver<EventMessage>) {
        let (sender, receiver) = mpsc::unbounded_channel();
        (
            Self {
                handlers: RwLock::new(HashMap::new()),
                sender,
            },
            receiver,
        )
    }

    /// Subscribe a handler to an event.
    ///
    /// The handler will be called whenever the event is published.
    /// Handlers are called asynchronously and failures are logged but don't propagate.
    pub async fn subscribe<H>(&self, event: &str, handler: H)
    where
        H: EventHandler + 'static,
    {
        let mut handlers = self.handlers.write().await;
        handlers
            .entry(event.to_string())
            .or_default()
            .push(Arc::new(handler));
        debug!("Subscribed handler to event: {}", event);
    }

    /// Publish an event with optional data.
    ///
    /// The event is dispatched asynchronously to all subscribed handlers.
    /// Returns immediately; handlers execute in background tasks.
    pub fn publish(&self, event: &str, data: Value) {
        let msg = EventMessage {
            event: event.to_string(),
            data,
        };
        let _ = self.sender.send(msg);
        debug!("Published event: {}", event);
    }

    /// Dispatch loop that runs in a background task.
    ///
    /// This should be spawned once at system startup.
    async fn dispatch_loop(self: Arc<Self>, mut receiver: mpsc::UnboundedReceiver<EventMessage>) {
        while let Some(msg) = receiver.recv().await {
            let handlers = self.handlers.read().await;
            if let Some(handlers_for_event) = handlers.get(&msg.event) {
                for handler in handlers_for_event {
                    let handler = Arc::clone(handler);
                    let data = msg.data.clone();
                    let event_name = msg.event.clone();

                    tokio::spawn(async move {
                        // Run handler in a blocking task pool
                        match tokio::task::spawn_blocking(move || handler.handle(&data)).await {
                            Ok(_) => debug!("Handler completed for event: {}", event_name),
                            Err(e) => {
                                error!("Handler panicked for event {}: {}", event_name, e);
                            }
                        }
                    });
                }
            }
        }
        debug!("EventBus dispatch loop terminated");
    }

    /// Get the number of subscribers for an event.
    pub async fn subscriber_count(&self, event: &str) -> usize {
        let handlers = self.handlers.read().await;
        handlers.get(event).map(|v| v.len()).unwrap_or(0)
    }
}

/// Global singleton EventBus instance.
static GLOBAL_EVENT_BUS: std::sync::OnceLock<Arc<EventBus>> = std::sync::OnceLock::new();

/// Initialize the global EventBus.
///
/// Must be called once at system startup before any event operations.
/// Spawns the background dispatch task.
pub fn init_event_bus() -> Arc<EventBus> {
    let (bus, receiver) = EventBus::new();
    let bus = Arc::new(bus);

    // Spawn dispatch loop
    let bus_clone = Arc::clone(&bus);
    tokio::spawn(async move {
        bus_clone.dispatch_loop(receiver).await;
    });

    GLOBAL_EVENT_BUS
        .set(Arc::clone(&bus))
        .expect("EventBus already initialized");

    bus
}

/// Get the global EventBus singleton.
///
/// Panics if `init_event_bus()` hasn't been called.
pub fn get_event_bus() -> Arc<EventBus> {
    GLOBAL_EVENT_BUS
        .get()
        .expect("EventBus not initialized - call init_event_bus() first")
        .clone()
}

/// Convenience function to publish to the global event bus.
/// No-ops silently if the bus has not been initialized (e.g., in unit tests).
pub fn publish(event: &str, data: Value) {
    if let Some(bus) = GLOBAL_EVENT_BUS.get() {
        bus.publish(event, data);
    }
}

/// Convenience function to subscribe to the global event bus.
pub async fn subscribe<F>(event: &str, handler: F)
where
    F: Fn(&Value) + Send + Sync + 'static,
{
    get_event_bus().subscribe(event, handler).await;
}

/// Common event types used throughout SARE-RS.
pub mod events {
    use serde_json::{json, Value};

    /// Create a surprise_high event payload.
    pub fn surprise_high(avg_surprise: f64, domain: &str, expression: &str) -> Value {
        json!({
            "avg_surprise": avg_surprise,
            "domain": domain,
            "expression": expression,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create an attention_bid event payload.
    pub fn attention_bid(module: &str, content: Value, urgency: f64, relevance: f64) -> Value {
        json!({
            "module": module,
            "content": content,
            "urgency": urgency.clamp(0.0, 1.0),
            "relevance": relevance.clamp(0.0, 1.0),
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a solve_complete event payload.
    pub fn solve_complete(
        domain: &str,
        solved: bool,
        delta: f64,
        transforms: Vec<String>,
    ) -> Value {
        json!({
            "domain": domain,
            "solved": solved,
            "delta": delta,
            "transforms": transforms,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a concept_formed event payload.
    pub fn concept_formed(concept: &str, examples: Vec<String>) -> Value {
        json!({
            "concept": concept,
            "examples": examples,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a rule_promoted event payload.
    pub fn rule_promoted(rule: &str, confidence: f64) -> Value {
        json!({
            "rule": rule,
            "confidence": confidence,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create an abstraction_candidate event payload.
    pub fn abstraction_candidate(
        abstraction_id: &str,
        domain: &str,
        kind: &str,
        salience: f64,
        payload: Value,
    ) -> Value {
        json!({
            "abstraction_id": abstraction_id,
            "domain": domain,
            "kind": kind,
            "salience": salience.clamp(0.0, 1.0),
            "payload": payload,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a transfer_opportunity event payload.
    pub fn transfer_opportunity(
        opportunity_id: &str,
        abstraction_id: &str,
        source_domain: &str,
        target_domain: &str,
        confidence: f64,
        payload: Value,
    ) -> Value {
        json!({
            "transfer_opportunity_id": opportunity_id,
            "abstraction_id": abstraction_id,
            "source_domain": source_domain,
            "target_domain": target_domain,
            "confidence": confidence.clamp(0.0, 1.0),
            "payload": payload,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a prediction_gap event payload.
    pub fn prediction_gap(
        domain: &str,
        source_kind: &str,
        expression: &str,
        surprise: f64,
        payload: Value,
    ) -> Value {
        json!({
            "domain": domain,
            "source_kind": source_kind,
            "expression": expression,
            "surprise": surprise,
            "payload": payload,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a replay_hotspot event payload.
    pub fn replay_hotspot(
        domain: &str,
        expression: &str,
        repeat_count: usize,
        salience: f64,
    ) -> Value {
        json!({
            "domain": domain,
            "expression": expression,
            "repeat_count": repeat_count,
            "salience": salience.clamp(0.0, 1.0),
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }

    /// Create a frontier_pressure event payload.
    pub fn frontier_pressure(domain: &str, pending: usize, salience: f64, payload: Value) -> Value {
        json!({
            "domain": domain,
            "pending": pending,
            "salience": salience.clamp(0.0, 1.0),
            "payload": payload,
            "timestamp": chrono::Utc::now().to_rfc3339(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[tokio::test]
    async fn test_event_bus_basic() {
        let (bus, receiver) = EventBus::new();
        let bus = Arc::new(bus);

        // Spawn dispatch loop
        let bus_clone = Arc::clone(&bus);
        tokio::spawn(async move {
            bus_clone.dispatch_loop(receiver).await;
        });

        let counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&counter);

        // Subscribe
        bus.subscribe("test_event", move |data: &Value| {
            if let Some(val) = data.get("value") {
                if val.as_i64() == Some(42) {
                    counter_clone.fetch_add(1, Ordering::SeqCst);
                }
            }
        })
        .await;

        // Publish
        bus.publish("test_event", json!({"value": 42}));

        // Wait for handler
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        assert_eq!(counter.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_multiple_handlers() {
        let (bus, receiver) = EventBus::new();
        let bus = Arc::new(bus);

        let bus_clone = Arc::clone(&bus);
        tokio::spawn(async move {
            bus_clone.dispatch_loop(receiver).await;
        });

        let counter1 = Arc::new(AtomicUsize::new(0));
        let counter2 = Arc::new(AtomicUsize::new(0));
        let c1 = Arc::clone(&counter1);
        let c2 = Arc::clone(&counter2);

        bus.subscribe("multi", move |_data: &Value| {
            c1.fetch_add(1, Ordering::SeqCst);
        })
        .await;

        bus.subscribe("multi", move |_data: &Value| {
            c2.fetch_add(1, Ordering::SeqCst);
        })
        .await;

        bus.publish("multi", json!({}));
        tokio::time::sleep(tokio::time::Duration::from_millis(100)).await;

        assert_eq!(counter1.load(Ordering::SeqCst), 1);
        assert_eq!(counter2.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_handler_isolation() {
        let (bus, receiver) = EventBus::new();
        let bus = Arc::new(bus);

        let bus_clone = Arc::clone(&bus);
        tokio::spawn(async move {
            bus_clone.dispatch_loop(receiver).await;
        });

        let success_counter = Arc::new(AtomicUsize::new(0));
        let s = Arc::clone(&success_counter);

        // One handler panics, another succeeds
        bus.subscribe("isolation", move |_data: &Value| {
            panic!("This handler should be isolated");
        })
        .await;

        bus.subscribe("isolation", move |_data: &Value| {
            s.fetch_add(1, Ordering::SeqCst);
        })
        .await;

        bus.publish("isolation", json!({}));
        tokio::time::sleep(tokio::time::Duration::from_millis(200)).await;

        // Successful handler should still run despite panic in first
        assert_eq!(success_counter.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn test_event_helpers() {
        let surprise = events::surprise_high(2.5, "arithmetic", "2 + 2");
        assert_eq!(surprise["avg_surprise"], 2.5);
        assert_eq!(surprise["domain"], "arithmetic");

        let bid = events::attention_bid("WorldModel", json!({"task": "test"}), 0.8, 0.9);
        assert_eq!(bid["module"], "WorldModel");
        assert_eq!(bid["urgency"], 0.8);
        assert_eq!(bid["relevance"], 0.9);

        let solve =
            events::solve_complete("logic", true, -3.0, vec!["double_negation".to_string()]);
        assert_eq!(solve["solved"], true);
        assert_eq!(solve["delta"], -3.0);
    }

    #[tokio::test]
    async fn test_subscriber_count() {
        let (bus, receiver) = EventBus::new();
        let bus = Arc::new(bus);

        let bus_clone = Arc::clone(&bus);
        tokio::spawn(async move {
            bus_clone.dispatch_loop(receiver).await;
        });

        assert_eq!(bus.subscriber_count("count_test").await, 0);

        bus.subscribe("count_test", |_data: &Value| {}).await;
        assert_eq!(bus.subscriber_count("count_test").await, 1);

        bus.subscribe("count_test", |_data: &Value| {}).await;
        assert_eq!(bus.subscriber_count("count_test").await, 2);
    }
}
