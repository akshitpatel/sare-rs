# SARE-RS Documentation Index

This folder tracks the Rust rewrite of SARE-HX and serves as the working documentation set for architecture, progress, module ownership, and major decisions.

## Documents

- `full-rewrite-plan.md`
  Master source of truth for the full Rust rewrite strategy, phase order, crate boundaries, storage redesign, and cutover plan.

- `architecture-map.md`
  Verified map of the current SARE-HX architecture and the source specification for the rewrite.

- `development-tracker.md`
  High-level rewrite progress, milestone status, next steps, and session log.

- `module-status.md`
  Module-family tracking from current Python/C++ subsystems into target Rust crates.

- `decision-log.md`
  Stable rewrite decisions and constraints so the project does not drift over time.

- `developmental-curriculum.md`
  Developer guide for the staged learning progression module, including API reference, usage patterns, and plain-language limits around genuine learning, honesty, and AGI claims.

## How to use this folder

- Start with `full-rewrite-plan.md` for the overall rewrite direction and execution sequence.
- Update `development-tracker.md` after every meaningful implementation session.
- Update `module-status.md` when a subsystem is scoped, started, or completed.
- Add a new item to `decision-log.md` whenever an architectural choice should become stable project policy.
- Treat `architecture-map.md` as the reference for what exists today, not as the target architecture.

## Current rewrite direction

- Greenfield Rust rewrite in `sare-rs/`
- Current SARE repo is the behavior/reference source
- One canonical Rust core replaces the Python + C++ split
- Database-backed state replaces JSON-driven runtime coupling
