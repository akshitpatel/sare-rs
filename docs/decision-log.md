# SARE-RS Decision Log

This document records stable architectural decisions for the Rust rewrite.

## Decision 001

### Title
Greenfield rewrite in a separate `sare-rs/` folder

### Status
Accepted

### Reason
The current Python/C++ runtime is too entangled to evolve safely by incremental in-place migration. The old repo is the reference implementation and migration source, not the final runtime base.

## Decision 002

### Title
Parity core, redesigned runtime

### Status
Accepted

### Reason
The rewrite should preserve the main solver and learning behaviors while replacing the current runtime topology, file coupling, and monolithic orchestration shape.

## Decision 003

### Title
Database-backed state replaces JSON as the runtime source of truth

### Status
Accepted

### Reason
Current runtime state, memory, telemetry, and coordination are spread across a large number of JSON/JSONL files. This is unsuitable as the long-term architecture for the Rust rewrite.

## Decision 004

### Title
One canonical Rust core replaces the Python engine plus C++ core split

### Status
Accepted

### Reason
Maintaining parallel core implementations increases drift, complexity, and test burden. The rewrite should converge on one symbolic substrate in Rust.

## Decision 005

### Title
Adapters are temporary, not the final architecture

### Status
Accepted

### Reason
Importers, compatibility layers, and external-worker boundaries may be used to accelerate migration, but the target system must not depend permanently on the old runtime.

## Decision 006

### Title
Current Python learning/runtime truth is the rewrite source of parity

### Status
Accepted

### Reason
The Rust rewrite must be judged against the current Python SARE behavior that
actually runs overnight: runtime heartbeat truth, learning audit/dashboard
surfaces, canonical transfer accounting, transform rescue, acquisition/reuse,
grounded summaries, and retention summaries. Symbolic solver parity alone is
necessary but not sufficient.

## Next decision candidates

- database choice for first production-ready persistence layer
- async runtime and service model
- API framework selection
- benchmark/parity contract format
- strategy for LLM-backed modules and external workers
