//! Typed HTTP API for SARE-RS. Built on `axum` + `tokio`.
//!
//! Replaces `python/sare/interface/web.py`. The API is read-heavy: most
//! endpoints query the SQLite database populated by `sare-ingest` and the
//! runtime. Writes go through dedicated endpoints (TBD in later phases).
//!
//! Run it from `sare-cli serve --port 8081 [--db data/sare.db]`.

pub mod routes;
pub mod server;
pub mod state;

#[doc(hidden)]
pub mod solve; // kept for back-compat with earlier scaffold

pub use server::{serve, ServeConfig};
pub use state::ApiState;
