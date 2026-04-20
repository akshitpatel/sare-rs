# SARE-RS Full Rewrite Plan

This document is the complete master plan for rewriting SARE-HX into a new Rust codebase in `sare-rs/`, preserving core behavioral ideas while redesigning runtime architecture, persistence, and operational boundaries.

## Executive summary

The target is a **greenfield Rust rewrite** of SARE-HX in a separate folder.

The rewrite should:

- preserve the main solver and learning ideas
- replace the Python + C++ split with one canonical Rust implementation
- replace JSON-driven runtime coupling with a typed persistence layer
- replace the current daemon/web/brain coupling with explicit runtime and API boundaries
- use the existing repository as the behavior reference and migration source, not as a permanent runtime dependency

## Rewrite directive

### New folder, not in-place migration

The new system lives in `sare-rs/`.

The current SARE repo remains:

- the behavioral reference
- the import/migration source
- the parity-testing source

It should not remain a required runtime dependency once the rewrite is complete.

### Parity core, redesigned runtime

The goal is **same SARE ideas, not same implementation shape**.

Preserve:

- graph-native symbolic reasoning
- transforms and search
- energy-based solve evaluation
- memory-guided solving and learning loops
- reflection, abstraction, and curriculum concepts

Parity means the **current Python SARE runtime and learning behavior**, not
only symbolic-equivalence on curated solver fixtures. Rust is not considered
"ported" until it can reproduce the current system's runtime truth surfaces:

- truthful daemon/runtime status
- canonical transfer accounting
- acquisition and artifact reuse reporting
- transform rescue and weak-domain lift summaries
- learning audit / dashboard payloads

Redesign:

- runtime orchestration
- persistence ownership
- daemon/web coordination
- process boundaries
- module lifecycle boot logic
- observability and telemetry flow

### Database-backed state

The rewrite should move durable state, coordination, and telemetry into a typed storage layer.

JSON should remain only where it is useful as:

- fixture/interchange format
- import/export format
- optional snapshot/export format

## Verified current architecture baseline

The current live repository was checked directly.

### Scope verified

- **Python application modules**: `228`
- **C/C++ core files**: `79`
- **Config files**: `7`
- **`data/memory` JSON/JSONL-like artifacts**: `101`

### Current runtime surfaces

#### Daemon runtime

- `learn_daemon.py`
- boots `sare.brain.Brain`
- writes heartbeat, run markers, and PID state into `data/memory/*`

#### Web/API runtime

- `python/sare/interface/web.py`
- serves HTTP via `http.server`
- reads daemon PID/heartbeat files directly
- reads persisted stats from `data/memory/*`
- calls into `Brain.solve()`

#### Brain orchestrator

- `python/sare/brain.py`
- central lifecycle, boot, event wiring, state loading, and module coordination

#### Core engine

- `python/sare/engine.py`
- `core/*` through `core/bindings/pybind_module.cpp`

### Current architectural problems

- **duplicate core semantics** across Python and C++
- **monolithic orchestration** concentrated in `brain.py`
- **operational coupling** in `web.py`
- **file-based runtime coordination** between daemon and web
- **JSON used as config, IPC, database, telemetry store, and cache simultaneously**

## Current architectural facts that shape the rewrite

### Most central current modules

- `sare.engine`
- `sare.memory.world_model`
- `sare.interface.llm_bridge`
- `sare.sare_bindings`
- `sare.knowledge.commonsense`

### Highest-risk files to avoid porting directly

- `python/sare/brain.py`
- `python/sare/engine.py`
- `python/sare/interface/web.py`
- persistence-heavy modules under `python/sare/memory/*`

### Key rule for the rewrite

Do **not** reproduce:

- a Rust version of `brain.py`
- a Rust version of `web.py`
- a Rust version of JSON-as-database

## Recommended target architecture

## Rust workspace layout

- `sare-rs/`
  - `Cargo.toml`
  - `crates/`
    - `sare-core`
    - `sare-memory`
    - `sare-runtime`
    - `sare-api`
    - `sare-cli`
    - `sare-ingest`
  - `docs/`

## Crate responsibilities

### `sare-core`

Own the canonical symbolic substrate:

- graph
- node/edge identity
- graph diff and snapshot
- transforms and transform registry
- energy model interfaces and defaults
- beam search and MCTS
- verification
- reflection primitives
- pure causal/counterfactual algorithms

### `sare-memory`

Own all persistent state:

- database schema and migrations
- repositories
- episodic memory
- strategy memory
- world model persistence
- concept graph persistence
- knowledge graph persistence
- runtime status tables
- telemetry tables
- snapshot import/export

### `sare-runtime`

Own runtime orchestration:

- brain replacement
- scheduler
- event bus
- learning cycles
- curriculum control
- daemon ownership
- role separation
- background services
- runtime telemetry production

### `sare-api`

Own typed network interfaces:

- solve API
- inspect/debug API
- runtime status API
- memory query API
- dashboard-facing DTOs

### `sare-cli`

Own operational tooling:

- daemon start/stop/status
- benchmark execution
- replay/import commands
- local solve/test commands

### `sare-ingest`

Own migration and import pipelines:

- JSON/JSONL import
- knowledge ingestion
- dataset normalization
- current-repo migration tools
- parity fixture generation

## Module-family mapping into Rust

| Current family | Current size | Target owner |
|---|---:|---|
| `(root)` | 5 | `sare-core`, `sare-runtime` |
| `agent` | 9 | `sare-runtime` |
| `benchmarks` | 5 | `sare-cli` |
| `causal` | 6 | `sare-core`, `sare-runtime` |
| `cognition` | 14 | `sare-runtime` |
| `concept` | 5 | `sare-memory`, `sare-runtime` |
| `core` | 3 | `sare-core`, `sare-runtime` |
| `curiosity` | 9 | `sare-runtime` |
| `curriculum` | 3 | `sare-runtime` |
| `energy` | 1 | `sare-core` |
| `execution` | 2 | `sare-runtime` or isolated worker |
| `heuristics` | 7 | `sare-core` with optional worker boundary |
| `interface` | 9 | `sare-api`, `sare-cli` |
| `knowledge` | 10 | `sare-ingest`, `sare-memory` |
| `language` | 3 | `sare-runtime` |
| `learning` | 25 | `sare-runtime` |
| `memory` | 27 | `sare-memory` |
| `meta` | 28 | `sare-runtime` |
| `neuro` | 7 | `sare-runtime` with possible deferred adapters |
| `perception` | 8 | `sare-runtime`, `sare-ingest` |
| `reasoning` | 2 | `sare-core` |
| `reflection` | 3 | `sare-core`, `sare-runtime` |
| `search` | 5 | `sare-core` |
| `social` | 3 | `sare-runtime` |
| `transfer` | 3 | `sare-runtime` |
| `transforms` | 8 | `sare-core` |
| `world` | 11 | `sare-runtime`, `sare-memory` |

## JSON replacement strategy

### Human-edited configuration

Use:

- `TOML`

Replace current examples like:

- `configs/llm.json`
- `configs/acquisition_flags.json`
- `configs/knowledge_seeds.json`

### Durable mutable state

Use:

- `SQLite` in WAL mode

Replace current examples like:

- `world_model_v2.json`
- `daemon_heartbeat.json`
- `brain_state.json`
- `autonomous_trainer_stats.json`

### Append-only events and traces

Use:

- `SQLite` tables for live runtime use
- optional `Parquet` export for offline analytics

Replace current examples like:

- `episodes.jsonl`
- `frontier.jsonl`
- `learning_examples.jsonl`
- `plan_traces.jsonl`

### Portable snapshots

Use:

- `CBOR` or `MessagePack`

For:

- graph snapshots
- portable memory exports
- structured offline state transfers

### Fixtures and interchange

Keep:

- `JSON`
- `JSONL`

For:

- benchmarks
- dataset fixtures
- public interchange formats

## Persistence redesign targets

The Rust rewrite should explicitly model these categories:

### Runtime state

- runtime role
- daemon status
- heartbeat
- active runs
- build/version info
- subsystem health

### Memory state

- episodic memory
- strategy memory
- world model
- concept graph
- knowledge graph
- working memory snapshots
- autobiographical state

### Telemetry and learning history

- solve episodes
- learning cycles
- benchmark history
- trainer stats
- scorecards
- reflection/promotion events
- failure/retry traces

## Master rewrite principles

### One canonical core implementation

Rust replaces both:

- the Python core substrate
- the C++ core substrate

### Typed contracts first

Freeze and define:

- solve result DTOs
- event payloads
- runtime status payloads
- memory schema models
- benchmark result formats

before building higher layers.

### Compatibility is temporary

Adapters, importers, and bridges are allowed, but they must be removable.

### Storage first, not web first

The rewrite should fix persistence and runtime state boundaries before rebuilding the dashboard/API experience.

## Full phased rewrite roadmap

### Phase 0 — Reference architecture and parity contract

Deliverables:

- architecture map
- rewrite master plan
- crate ownership map
- parity contract definition
- list of authoritative current behaviors

Output examples:

- `docs/architecture-map.md`
- `docs/full-rewrite-plan.md`
- benchmark parity checklist

### Phase 1 — Rust workspace bootstrap

Build:

- Cargo workspace
- initial crates
- shared formatting/lint rules
- common error/result patterns
- common config loading
- test harness shell

Exit criteria:

- workspace builds
- all crates compile
- basic CI/lint shape exists locally

### Phase 2 — Core symbolic substrate

Implement in Rust:

- graph model
- graph diff/snapshot
- typed transforms
- energy interfaces
- beam search
- MCTS
- verification primitives
- canonical solve result models

Exit criteria:

- core unit tests pass
- representative parity tests exist against current SARE behavior
- no dependency on Python/C++ core for these features

### Phase 3 — Persistence and schema layer

Implement:

- DB schema
- migrations
- repositories
- runtime status tables
- episode/event storage
- world model storage
- strategy and concept storage
- snapshot export/import models

Exit criteria:

- runtime state no longer needs JSON blobs conceptually
- import path from current `data/memory/*` exists for key artifacts

### Phase 4 — Runtime/orchestrator replacement

Implement:

- orchestrator service
- event bus
- lifecycle management
- daemon scheduler
- learning-cycle execution shell
- role-based runtime separation

Exit criteria:

- daemon can boot from Rust runtime shell
- runtime state comes from Rust services + DB
- no file-based heartbeat coupling required

### Phase 5 — API and dashboard backend

Implement:

- typed API routes
- solve endpoint
- inspect/debug endpoint
- runtime status endpoint
- memory query endpoints
- dashboard DTO layer

Exit criteria:

- API behavior is explicit and typed
- web status/control no longer inspects ad-hoc files

### Phase 6 — Importers and migration tooling

Implement:

- JSON importers
- episode/log importers
- world model importers
- benchmark fixture importers
- migration verification tools

Exit criteria:

- old state can be imported for validation or bootstrapping
- importers are separate from the runtime core

### Phase 7 — Benchmark parity and cutover

Run:

- benchmark comparisons
- solver parity checks
- memory behavior checks
- API parity checks where useful
- runtime observability checks

Exit criteria:

- acceptable parity on core solver behavior
- acceptable parity or improvement in runtime observability
- operational flows can move to `sare-rs`

## Detailed execution order

### First Rust targets to build

1. `sare-core::graph`
2. `sare-core::energy`
3. `sare-core::transforms`
4. `sare-core::search`
5. `sare-memory::schema`
6. `sare-memory::runtime_state`
7. `sare-runtime::orchestrator`
8. `sare-api::solve`

### Modules to delay or isolate behind adapters

- `interface/llm_bridge.py`
- `learning/llm_transform_synthesizer.py`
- MLX-specific heuristic modules
- rapidly changing self-improvement code
- backup/synthesized code ecosystems

## Parity contract

The rewrite should define “same SARE” using explicit checks.

### Core behavior parity

- graph construction semantics
- transform applicability and application
- energy scoring consistency
- beam-search output behavior on representative problems
- MCTS behavior on representative problems

### Learning/runtime parity

- canonical solve result fields
- event production and lifecycle states
- memory-guided warm-start behavior where retained
- benchmark runner result shape

### Operational parity

- daemon status visibility
- runtime role separation
- inspect/debug capability
- dashboard/backend observable status

## Biggest migration risks

### Porting monoliths without redesign

This would recreate `brain.py` and `web.py` in Rust and defeat the purpose of the rewrite.

### Semantic drift in the core

Without parity tests, the new graph/search/transform substrate may silently diverge.

### Over-porting fast-changing research code too early

This would slow delivery of the stable substrate.

### Treating JSON import formats as permanent runtime models

This would preserve current state fragility under a new language.

## Success criteria

The rewrite is successful when:

- there is one canonical Rust implementation of core plus runtime
- durable state uses a typed persistence layer instead of JSON sprawl
- daemon/web/runtime boundaries are explicit and testable
- the new system does not depend permanently on the old Python/C++ runtime
- core solver behavior reaches measured parity or improvement
- observability and runtime state are better than the current file-coupled system

## Documentation set for ongoing tracking

This plan should be used alongside:

- `architecture-map.md`
- `development-tracker.md`
- `module-status.md`
- `decision-log.md`

## Immediate next implementation step

Build the Rust workspace scaffold and create the initial crates:

- `sare-core`
- `sare-memory`
- `sare-runtime`
- `sare-api`
- `sare-cli`
- `sare-ingest`
