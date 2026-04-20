# SARE-RS Development Tracker

This document tracks active rewrite progress from the current SARE-HX codebase into the new Rust workspace.

Primary plan document: `full-rewrite-plan.md`

## Overall status

| Area | Status | Notes |
|---|---|---|
| Current architecture inventory | Complete | Verified and documented in `architecture-map.md` |
| Rust workspace scaffold | Complete | Workspace and six initial crates created; `cargo check` passes |
| Core graph model | In progress | Graph API implemented in `sare-core`; unit tests pass |
| Energy model | In progress | Weighted evaluator implemented in `sare-core`; unit tests pass |
| Transform system | In progress | 17 built-in transforms in `sare-core::transforms` split into `algebra` and `logic` submodules: add/mul identities + zero annihilation, sub/div self-ops, **arithmetic constant folding (+, −, ×)**, double-negation, idempotent AND/OR (with structural subtree equality, not shallow label match), identity/annihilation AND/OR with true/false, **De Morgan over AND and OR** |
| Expression parser | In progress | `sare-core::parser` — recursive-descent for `+ - * / ^ = and or not ->` with precedence, parens, booleans. Parser → BeamSearch end-to-end tests green |
| Search engine | In progress | BeamSearch + MCTS (UCB1) + `AttentionScorer` trait live in `sare-core::search`. Parity test asserts both find the same final graph size across 3 identity problems |
| Persistence layer | In progress | v1-v4 migrations live: core import schema + runtime/learning truth tables + durable learning-task queue + task-result context. WAL on. `EpisodesRepo`, `WorldModelRepo`, and `LearningRepo` are live |
| Import/migration tooling | In progress | `sare-ingest` imports **world_model_v2.json (25 MB)**, **episodes.jsonl (59 MB, 235K rows)**, **commonsense.json (43 MB, 603K unique facts)**. All idempotent, all verified on live data |
| Runtime orchestrator | In progress | `sare-runtime::orchestrator` now owns boot status, heartbeat/snapshots, typed learn cycles, transfer/rescue attribution, weak-domain acquisition seeding, task-queue execution, and transfer-suite / held-out task handling. Still not a full Python `brain.py` replacement |
| LLM bridge | In progress | `sare-runtime::llm_bridge` — OpenAI-compatible chat client on `reqwest` with `ping` + `chat`, config loadable from JSON. Targets LM Studio / DeepSeek / OpenAI-compatible endpoints |
| HTTP/API layer | In progress | axum routes now include runtime heartbeat, learning live/audit/dashboard, task-queue inspection, transfer-suite summaries, and `POST /api/solve`. The API is now a first learning-truth surface, not only a DB inspection layer |
| Parity harness | In progress | `benchmarks/parity/identities.json` — 64 frozen problems covering every built-in transform + compound chains (arithmetic fold sequences, `(A and true) or false → A`). `sare-cli parity <fixture>` + integration test. Current score: **64/64 passing in 1.1 ms**. Any regression fails CI |

## Current phase

### Phase 0: Rewrite specification from live architecture

Completed:

- verified live runtime entry points
- counted Python/C++ module surfaces
- documented subsystem ownership targets
- documented storage sprawl and runtime coupling
- created the first architecture reference artifact

## Immediate next milestones

### Milestone 1: Workspace bootstrap

- create Cargo workspace
- create initial crates:
  - `sare-core`
  - `sare-memory`
  - `sare-runtime`
  - `sare-api`
  - `sare-cli`
  - `sare-ingest`
- add shared lint/format/test settings

### Milestone 2: Core symbolic substrate

- define canonical graph model
- define node/edge IDs and typed attributes
- define graph diff/snapshot model
- define initial energy interfaces
- define transform traits and registry structure

### Milestone 3: Runtime state redesign

- define runtime status schema
- define heartbeat/run marker replacement
- define persistence schema for episodes, strategies, and world state

### Milestone 4: Learning parity ladder

- runtime parity
  - truthful heartbeat / run markers
  - one typed learn cycle with algorithm selection and tracking snapshots
- transfer parity
  - canonical transfer ledger
  - transfer-linked solve reporting
- acquisition/reuse parity
  - artifact storage, verification, reuse counters, weak-domain prioritization
  - first weak-domain acquisition planner should seed dataset/book suggestions directly into durable state
- learning-surface parity
  - audit / live / dashboard payloads exposing the same truth categories as Python

## Active risks

- `brain.py` is too large to port directly without reproducing the monolith
- `engine.py` and C++ bindings overlap and need one canonical Rust replacement
- `web.py` mixes UI, API, runtime control, and file inspection
- current JSON persistence is broad and inconsistent, so import strategy must be explicit
- the Rust rewrite can look "ahead" of reality if symbolic parity is mistaken for learning parity
- transfer/reuse/runtime-truth parity must be tracked separately from search/solver progress

## Session log

### Session 1

- created `architecture-map.md`
- created `full-rewrite-plan.md`
- verified current repo structure instead of relying only on static docs
- mapped major subsystem families into target Rust crate ownership
- confirmed `data/memory` persistence sprawl is large enough to justify storage-first redesign
- created the `sare-rs` Rust workspace and six initial crates
- added compile-ready placeholder modules for core, memory, runtime, api, cli, and ingest
- ran `cargo check` successfully for the full workspace
- replaced the placeholder `sare-core` graph with a typed graph API
- added graph invariants, ID-aware insertion, adjacency tracking, and snapshot conversion
- ran `cargo test -p sare-core` successfully with 5 graph tests passing
- replaced the placeholder `sare-core` energy type with a compositional evaluator
- added weighted syntax, complexity, redundancy, uncertainty, and domain-aware scoring
- ran `cargo test -p sare-core` successfully with 10 total tests passing
- replaced the placeholder `sare-core` transform module with a real transform framework
- added a transform registry and initial algebra simplification transforms
- ran `cargo test -p sare-core` successfully with 14 total tests passing

### Session 2 — Persistence + world-model importer

- added `rusqlite` (bundled, WAL) and `rusqlite_migration` to the workspace
- wrote `v001_initial.sql` — 19 tables, including `facts`, `causal_links`, `schemas`, `beliefs`, `analogies`, `episodes`, `frontier`, `quarantine`, `solves`, `commonsense_facts` (+ FTS5 virtual table and triggers), `runtime_state`, `kv_state`, `kg_triples`, `concept_nodes`/`edges`, `causal_nodes`/`causal_links_hier`, `trainer_stats`, `algorithm_selector_winrates`, `transfers`, `composite_rules`, `learning_monitor`
- added `sare_memory::Db` — opens WAL mode, runs migrations, `integrity_check()` + `applied_version()`; in-memory constructor for tests
- added `EpisodesRepo` with single + bulk insert (tx-based), `count`, `recent_failures`; 3 tests
- added `WorldModelRepo` spanning `facts + causal_links + schemas + beliefs`, with upsert-on-conflict semantics and a `report()` aggregate; 4 tests
- added `sare_ingest::import_world_model` — parses the live `world_model_v2.json` format (floats-since-epoch timestamps, nested `facts: {domain: [..]}`, keyed `causal_links`/`beliefs`/`schemas` dicts) and idempotently upserts into SQLite; 5 tests
- extended `sare-cli` with `init-db`, `db-info`, and `import world-model` subcommands plus `tracing` logging
- **live verification:** imported `/Users/akshitpatel/sare/data/memory/world_model_v2.json` (25 MB) → 33 MB SQLite DB in 2.7 s cold / 1.0 s warm, 66,786 records (49,322 facts + 944 causal + 15,152 beliefs + 1,368 schemas), 0 skipped, counts stable across re-runs (idempotent)
- ran `cargo test --workspace` successfully with **32 total tests passing** (17 core, 10 memory, 5 ingest)

### Session 3 — episodes.jsonl importer

- added `sare_ingest::import_episodes_jsonl` — line-by-line BufReader streaming (59 MB file, never loaded whole), batch size 5000, fallback to per-row inserts when a batch collides on re-run
- deterministic UUID v5 per `(line_index, problem_id)` using a fixed namespace constant so re-imports are absorbed by the `UNIQUE(uuid)` constraint
- fast cheap domain inference heuristic (algebra / arithmetic / logic / unknown) since the Python jsonl schema has no explicit domain field
- added `sare import episodes <jsonl> [db]` CLI subcommand, refactored shared report-printer
- added 6 new unit tests (38 total across the workspace)
- **live verification:** imported `/Users/akshitpatel/sare/data/memory/episodes.jsonl` (59 MB, 235,851 rows) → **5.3 s cold at 44.5 K rows/sec**; re-import completed in 2.3 s with 0 new rows inserted (idempotent)
- combined `world_model + episodes` into one 122 MB SQLite DB with 235,851 episodes + 49,322 facts + 944 causal + 15,152 beliefs + 1,368 schemas; indexed queries (domain-filtered failures, top-confidence facts, causal lookups) all return in <20 ms
- `cargo clippy --workspace --all-targets -- -D warnings` clean

### Session 4 — Search finish (BeamSearch + MCTS) + HTTP API

- `sare-core::search` extended with:
  - `AttentionScorer` trait (+ `NoAttention` no-op impl) so search ranking can combine raw energy with an injected policy (mirrors the Python `attention_beam` hook)
  - `BeamSearch::search_with_attention(...)` alongside `search(...)`
  - `MctsSearch` — UCB1 tree search with lazy child expansion, `[0,1]` reward normalised against the root's initial energy, configurable `mcts_iterations` + `mcts_ucb_c`
  - `SearchConfig` extended with `mcts_iterations`, `mcts_ucb_c`, `max_matches_per_transform`
  - 9 new tests (26 total in `sare-core`): beam/mcts identity problems, terminal graph, UCB1 math, reward normalisation, zero-budget gates, attention-scorer hook verification, and a BeamSearch-vs-MCTS parity test asserting both converge to the same graph node count on 3 identity problems
- `sare-api` built on `axum` + `tokio` + `tower-http`:
  - `ApiState { db: Arc<Mutex<Db>>, started_at, version }` shared via `State<_>`
  - routes: `/`, `/api/health[?deep=true]`, `/api/world`, `/api/world/facts?domain=&limit=`, `/api/episodes/stats`, `/api/episodes/failures?domain=&limit=`, `/api/db/info`
  - `ApiError` wrapper folds `anyhow::Error` into JSON 500s with tracing
  - 8 route tests using `tower::ServiceExt::oneshot` against in-memory seeded DBs
- `sare-cli serve [--port N] [--db PATH]` wraps a `tokio::runtime` around `sare_api::serve`
- **live verification on the 122 MB real DB** (235,851 episodes + 66,786 world-model rows):
  | endpoint | latency (warm, avg 100 iters) |
  |---|---|
  | `/api/health` | **< 1 ms** |
  | `/api/health?deep=true` | 10.7 ms (integrity_check) |
  | `/api/world` | < 1 ms |
  | `/api/db/info` | < 1 ms |
  | `/api/episodes/stats` | 1.1 ms (GROUP BY on 235k rows) |
  | `/api/world/facts?domain=algebra&limit=50` | < 1 ms |
  | `/nope` (404) | < 1 ms |
- workspace totals: **55 tests passing** (26 core, 10 memory, 11 ingest, 8 api), `cargo clippy --workspace --all-targets -- -D warnings` clean

### Session 5 — Transforms expanded, parser, /api/solve, orchestrator, LLM bridge, commonsense

- **`sare-core::transforms` refactored** into `algebra` + `logic` submodules (12 built-in transforms):
  - algebra: `add_zero_elim`, `mul_one_elim`, `mul_zero_elim`, `sub_self_zero`, `div_self_one`
  - logic: `double_negation`, `and_self_idempotent`, `or_self_idempotent`, `and_true_identity`, `or_false_identity`, `and_false_annihilation`, `or_true_annihilation`
- **`sare-core::parser`** — recursive-descent for `+ - * / ^ = -> and or not ~ ¬ ∧ ∨` with precedence + parens + boolean constants; 9 tests including end-to-end parser → BeamSearch convergence
- **`sare-runtime::solver::SolveLoop`** replaces the inner `brain.py::run_batch` loop: parse → BeamSearch → persist `episodes` row → bump `runtime_state.last_cycle`. Typed `LearnCycleReport { stats, per_item }`
- **`sare-runtime::llm_bridge`** — OpenAI-compatible `reqwest` client with `LlmConfig` (provider, base_url, model, api_key, timeout, max_tokens, temperature), `ChatMessage` / `ChatRequest` / `ChatResponse`, `chat()` + `ping()`. Defaults to LM Studio local
- **`sare-api::solve` — POST /api/solve** — parses JSON body, runs BeamSearch, optionally records an episode, returns `{solved, steps, expansions, elapsed_seconds, initial_energy, final_energy, transforms_applied, final_expression, domain, recorded_uuid}`
- **`sare-ingest::commonsense`** — imports `commonsense.json` (`forward` map) into `commonsense_facts` + FTS5; 10k-row batches with `INSERT OR IGNORE` for natural dedupe
- **`sare-cli`** new subcommands: `run-batch EXPR...`, `import commonsense JSON`
- **live verification**:
  - `run-batch "x + 0" "y * 1" "not not A" "a and a" "true or B" "garbage @@@"` — 5 solved + 1 parse-error correctly captured, 5 episodes persisted
  - `import commonsense` on live 43 MB / 611,659 triples → **603,781 unique facts in 18 s** (7,878 duplicates absorbed by UNIQUE); FTS5 queries return <25 ms on 603K rows
  - `POST /api/solve {"expression":"not not A"}` → solved=true via `double_negation`, final_expression="A", episode persisted with UUID
  - `/api/episodes/stats` reflects the new solves without restart
- **workspace totals: 90 tests passing** (47 core, 10 memory, 15 ingest, 14 api+runtime-llm, 4 runtime-solver); `cargo clippy --workspace --all-targets -- -D warnings` clean

### Session 6 — Parity harness

- **`benchmarks/parity/identities.json`** — 42-problem frozen fixture covering every built-in transform (add/mul/sub/div identities, double-negation, idempotent AND/OR, AND/OR with true/false, compound cases, solver-is-noop cases). Written in ~150 lines of self-documenting JSON
- **`sare-cli::parity`** — loads a suite, runs each case through `parse → BeamSearch`, diffs against `{expected_solved, expected_final_nodes, expected_transforms_contains}`, returns typed `ParityReport { total, passed, failed, cases[], total_elapsed_ms }` with `all_passed()` helper
- **`sare-cli parity <fixture.json> [-v]`** — CLI command; exit code 0 iff every case passes; `-v` prints per-case pass/fail, default mode prints only failures + headline
- **`crates/sare-cli/tests/parity.rs`** — integration test that runs the real fixture; any regression now fails `cargo test`
- **`sare-cli` converted to lib + bin layout** so the integration test and future crates can reuse the parity runner without spawning the binary
- **live verification**: `sare-cli parity benchmarks/parity/identities.json` → `total=42 passed=42 failed=0 elapsed=0.3ms`
- **workspace totals: 94 tests passing** (+3 parity unit + 1 parity integration); `cargo clippy --workspace --all-targets -- -D warnings` clean

### Session 7 — Arithmetic constant folding + De Morgan + structural-equality bug fix

- **Arithmetic constant folding**: `AddConstants`, `SubConstants`, `MulConstants` — numeric-only binary ops with canonical integer labels (`2 + 3 → 5`, not `5.0`). Operand ordering preserved via lhs/rhs edge relationships (matters for subtraction & division). Rejects non-numeric labels and mixed variable/constant operands
- **De Morgan**: `DeMorganAnd` (`~(A ∧ B) → ~A ∨ ~B`) and `DeMorganOr` (dual). Repurpose in-place: outer-not becomes dual op, inner-op becomes left-not, add new right-not
- **Structural subtree equality fix**: `identity_op_same_operands` used to compare only `(kind, label)` at the top level. That meant `~A or ~B` matched `or_self_idempotent` (both children are `operator/"not"`) and collapsed to `~A`, losing B. Replaced with `subtrees_structurally_equal` — recursive structural equality over sorted `(relationship, child-subtree)` pairs. This was a real correctness bug that parity surfaced immediately
- **Parity fixture grew 42 → 64** cases: 16 arithmetic folds (including 4-deep chains like `((1+2)+3)+4 → 10`, mixed precedence like `(5+5)*(2+2) → 40`), 6 De Morgan / idempotent-compound cases
- Added 2 regression tests: `subtrees_structurally_equal_catches_different_children` + `subtrees_structurally_equal_matches_same_shape`
- **Workspace totals: 104 tests passing** (55 core, 10 memory, 15 ingest, 14 api, 6 runtime, 4 cli); `cargo clippy --workspace --all-targets -- -D warnings` clean
- Parity: **64/64 passing in 1.1 ms**

### Session 8 — Runtime truth, transfer ledger, weak-domain planner, task queue

- added `v002_learning_runtime.sql` and `v003_task_queue.sql`:
  - runtime runs + heartbeats
  - learning snapshots
  - richer transfer ledger + aggregate transfer stats
  - acquisition artifacts + reuse counters
  - rescue stats
  - grounded / retention summaries
  - durable `learning_tasks` queue
- added `LearningRepo` covering runtime truth, transfer stats, artifacts, rescue rows, snapshots, and task queue operations
- upgraded `SolveLoop` so solves now report:
  - `algorithm_used`
  - `transfer_outcome`
  - `rescue_source`
- upgraded `Orchestrator` so it now:
  - writes run markers and heartbeats
  - emits learning live/audit/dashboard payloads
  - seeds weak-domain acquisition suggestions into durable artifact state
  - turns suggestions into held-out learning tasks
  - runs a task-queue cycle for daemon-style execution
  - attributes successful solves back to verified artifacts
- expanded `sare-api` with:
  - `GET /api/runtime/heartbeat`
  - `GET /api/learning/live`
  - `GET /api/learning/audit`
  - `GET /api/intelligence/learning-dashboard`
  - `GET /api/learning/tasks`
- expanded `sare-cli` with a minimal `daemon` command that runs the durable learning loop against the queue
- updated rewrite docs so parity explicitly means current Python runtime/learning behavior, not symbolic-only parity
- **workspace verification:** `cargo test --workspace --quiet` passes after the runtime/API/task-queue slice

### Session 9 — Task results, held-out context, transfer-suite summaries

- added `v004_task_results.sql` so `learning_tasks` now carry:
  - `suite_name`
  - `attempts`
  - `successes`
  - `last_result_json`
- extended `LearningTask` and `LearningRepo` with durable task-result accounting and queue queries
- extended `SolveItem` / `LearnItemReport` so runtime solves retain:
  - source kind
  - artifact key
  - held-out flag
  - suite name
- upgraded the orchestrator so task-queue execution now:
  - preserves held-out context through the solve loop
  - records per-task results back into SQLite
  - marks held-out transfer-backed solves as verified transfer outcomes
  - attributes artifact reuse to the exact artifact that generated the task
- added transfer-suite task generation for:
  - `logic -> reasoning`
  - `science -> technology`
  - `mathematics -> word_problems`
- expanded the API with `GET /api/learning/transfer-suites`
- **workspace verification:** `cargo test --workspace --quiet` passes after the held-out/transfer-suite slice

### Session 10 — Broker reprioritization + retention-review seeding

- added broker-aware task reprioritization in `LearningRepo`
  - pending/failed tasks are now re-scored using weak-domain boosts, held-out boosts, source reuse, and recent task reliability instead of staying effectively FIFO
- extended the runtime acquisition planner with retention-review task generation from recent solved episodes
- upgraded the orchestrator so it now:
  - seeds retention-review tasks from recent successful weak-domain episodes
  - reprioritizes the durable task queue before each daemon-style cycle
  - sorts acquisition recommendations using observed source reuse / zero-reuse penalties instead of static defaults
- added focused regressions for:
  - retention-task generation
  - queue reprioritization preferring verified/reused weak-domain work
  - orchestrator retention-task seeding after successful solves
- **workspace verification:** `cargo test --workspace --quiet` passes after the broker/retention slice

### Session 11 — Grounded-review seeding + explicit reuse/rescue surfaces

- extended `SolveLoop` so persisted episodes now carry:
  - `source_kind`
  - `artifact_key`
  - `suite_name`
  - `heldout`
- extended the runtime acquisition planner with grounded-review task generation from recent failed weak-domain episodes
- upgraded the orchestrator so it now:
  - seeds grounded-review tasks from persisted recent failures
  - prefers task-derived grounded/retention summaries when available instead of always falling back to raw solve-loop rates
- expanded `LearningRepo` with task-derived:
  - `grounded_review_summary()`
  - `retention_review_summary()`
- expanded the API with dedicated learning-truth routes:
  - `GET /api/learning/source-reuse`
  - `GET /api/learning/rescue`
  - `GET /api/learning/overnight-delta`
- added focused regressions for:
  - grounded-task generation
  - grounded/retention task-derived summaries
  - grounded-review seeding from persisted failures
  - new API route shapes
- **workspace verification:** `cargo test --workspace --quiet` passes after the grounded/reuse-surface slice

### Session 12 — Curriculum broker + runtime intelligence stack

- added new runtime modules:
  - `curriculum.rs`
  - `cognition.rs`
  - `reflection.rs`
  - `meta.rs`
  - `world.rs`
  - `agent.rs`
  - `social.rs`
- upgraded the orchestrator so it now:
  - routes task generation through `CurriculumBroker`
  - attaches runtime intelligence summaries built from:
    - world-model retrieval context
    - macro/reflection suggestions
    - weakness detection
    - lightweight world rollout
    - agent proposals + social consensus
  - exposes curriculum and intelligence in live/audit/dashboard payloads
- extended `EpisodesRepo` with grouped failure counts to drive weakness detection
- expanded the API with:
  - `GET /api/learning/curriculum`
  - `GET /api/runtime/intelligence`
- added focused regressions for:
  - curriculum cold-start fallback generation
  - cognition fact clustering
  - reflection macro suggestion extraction
  - weakness ranking
  - world rollout
  - agent/social consensus
  - new API route shapes
- **workspace verification:** `cargo test --workspace --quiet` passes after the curriculum/cognition/meta slice

## Update rule

After each implementation session, add:

- what was built
- what changed in status
- what the next blocker or next target is
