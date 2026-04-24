//! Repositories — typed, narrow APIs over the SQLite schema.
//!
//! Each repository owns its prepared statements and hides SQL from callers.
//! Keep one repository per logical entity, not per table — e.g.
//! `WorldModelRepo` spans `facts + causal_links + schemas + beliefs`.

pub mod abstractions;
pub mod autobiographical;
pub mod concept_formation;
pub mod corpus_progress;
pub mod episodes;
pub mod forgetting_curve;
pub mod learned_transforms;
pub mod learning;
pub mod world_model;

pub use abstractions::*;
pub use autobiographical::*;
pub use concept_formation::*;
pub use corpus_progress::*;
pub use episodes::*;
pub use forgetting_curve::*;
pub use learned_transforms::*;
pub use learning::*;
pub use world_model::*;
