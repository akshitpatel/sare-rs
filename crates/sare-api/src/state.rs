//! Shared application state, handed to every route as `State<ApiState>`.

use parking_lot::Mutex;
use sare_memory::Db;
use std::sync::Arc;

/// Shared handle to the live SARE DB plus process metadata.
///
/// `Db` wraps a single `rusqlite::Connection`, which is `Send` but not `Sync`,
/// so we gate access with a `parking_lot::Mutex`. Most API queries are short
/// (<20 ms on our 122 MB DB), so contention on the mutex is acceptable for
/// now. If we need read concurrency later, swap to a connection pool.
#[derive(Clone)]
pub struct ApiState {
    pub db: Arc<Mutex<Db>>,
    pub daemon_pid: Arc<Mutex<Option<u32>>>,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub version: &'static str,
}

impl ApiState {
    pub fn new(db: Db) -> Self {
        Self {
            db: Arc::new(Mutex::new(db)),
            daemon_pid: Arc::new(Mutex::new(None)),
            started_at: chrono::Utc::now(),
            version: env!("CARGO_PKG_VERSION"),
        }
    }
}
