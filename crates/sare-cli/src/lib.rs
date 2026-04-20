//! Reusable pieces of the `sare-cli` binary — exposed as a library so
//! integration tests (and other crates) can exercise them without spawning
//! the binary.

pub mod parity;

pub use parity::{run_parity, ParityCase, ParityOutcome, ParityReport, ParitySuite};
