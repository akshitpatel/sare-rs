//! Rule induction primitives — Phase 1a.
//!
//! This module gives the system a way to *invent* rewrite rules from
//! solved episode pairs, without an LLM. The key primitive is
//! Plotkin-style anti-unification (least general generalisation, LGG)
//! over the typed trees that `sare_core::Graph` represents.
//!
//! The output is a [`Pattern`] — a recursive, minimal representation of
//! "what two trees have in common, with pattern variables at the
//! positions where they disagree". A pattern can later be:
//!   - matched against a fresh `Graph` (used to be Phase 1c's `Transform`),
//!   - rendered for audit logs / promotion proposals,
//!   - serialised as part of a learned rule.
//!
//! No persistence and no `Transform` impl live here — those belong in the
//! runtime crate. This module is the pure, testable kernel.

pub mod anti_unify;
pub mod induced_transform;
pub mod matcher;

pub use anti_unify::{anti_unify, AntiUnifier, Pattern, PatternRender};
pub use induced_transform::InducedTransform;
pub use matcher::{apply_pattern_rewrite, find_matches, MATCH_ROOT_KEY};
