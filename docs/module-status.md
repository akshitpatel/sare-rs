# SARE-RS Module Status

This document tracks how current SARE-HX subsystem families map into the Rust rewrite and what their implementation status is.

## Status legend

- `reference` — current repo analyzed and kept as source reference
- `planned` — target Rust ownership identified
- `in_progress` — implementation has started in `sare-rs`
- `done` — initial Rust rewrite exists
- `deferred` — intentionally delayed or kept behind an adapter boundary

## Module-family status

| Current family | Current size | Target Rust owner | Status | Notes |
|---|---:|---|---|---|
| `(root)` | 5 | `sare-core`, `sare-runtime` | in_progress | `sare-core` graph implementation has started |
| `agent` | 9 | `sare-runtime` | in_progress | Minimal `AgentSociety` proposal layer is live and feeds runtime intelligence summaries; true multi-agent execution is still incomplete |
| `benchmarks` | 5 | `sare-cli` | planned | Needed for parity measurement |
| `causal` | 6 | `sare-core`, `sare-runtime` | in_progress | Early cognition/runtime retrieval loop is live via world-model fact clustering; deeper counterfactual/abductive algorithms are still missing |
| `cognition` | 14 | `sare-runtime` | in_progress | `CognitionEngine` now builds domain retrieval contexts from persisted world-model facts and feeds runtime intelligence summaries |
| `concept` | 5 | `sare-memory`, `sare-runtime` | planned | Concept graph + planning |
| `core` | 3 | `sare-core`, `sare-runtime` | planned | Event bus and bridge concepts |
| `curiosity` | 9 | `sare-runtime` | in_progress | `CurriculumBroker` now plans cycle work across retention, grounded review, transfer verification, and weak-domain repair lanes |
| `curriculum` | 3 | `sare-runtime` | planned | Developmental control logic |
| `energy` | 1 | `sare-core` | planned | Scoring and energy extensions |
| `execution` | 2 | `sare-runtime` | deferred | Likely sandbox boundary |
| `heuristics` | 7 | `sare-core` | planned | MLX-specific paths likely optional |
| `interface` | 9 | `sare-api`, `sare-cli` | in_progress | Runtime heartbeat, learning live/audit/dashboard, task-queue inspection, transfer-suite summaries, dedicated source-reuse / rescue / overnight-delta endpoints, and a minimal daemon command are now live. Full parity still requires richer control/runtime ops and UI-level breadth |
| `knowledge` | 10 | `sare-ingest`, `sare-memory` | planned | Prefer import/offline ownership |
| `language` | 3 | `sare-runtime` | planned | Grounding and parser integration |
| `learning` | 25 | `sare-runtime` | in_progress | Runtime snapshots, weak-domain rescue summaries, transfer/reuse reporting, dashboard-facing learning truth, minimal weak-domain acquisition planning, a durable learning-task queue, held-out transfer-suite handling, broker-aware queue reprioritization, retention-review task seeding, grounded-review seeding from persisted failures, and task-derived grounded/retention summaries are now live. Full broker/allocation parity is still incomplete |
| `memory` | 27 | `sare-memory` | in_progress | `Db` + `EpisodesRepo` + `WorldModelRepo` live; SQLite v1 schema with 19 tables + FTS5; world_model JSON importer verified on live 25 MB file |
| `meta` | 28 | `sare-runtime` | planned | Monitoring/control remains materially incomplete until runtime truth, audit, dashboard, and overnight tracking are fully ported |
| `neuro` | 7 | `sare-runtime` | deferred | Keep narrow until substrate is stable |
| `perception` | 8 | `sare-runtime`, `sare-ingest` | planned | Online vs offline split |
| `reasoning` | 2 | `sare-core` | planned | Small algorithmic surface |
| `reflection` | 3 | `sare-core`, `sare-runtime` | in_progress | `ReflectionEngine` now derives macro suggestions from successful transform chains; synthesized transforms are not yet executable rules |
| `search` | 5 | `sare-core` | in_progress | BeamSearch + MCTS (UCB1) + AttentionScorer trait live in `sare-core::search`; beam/mcts parity test passes on 3 identity problems |
| `social` | 3 | `sare-runtime` | in_progress | `SocialCoordinator` now forms simple consensus from agent proposals and feeds runtime intelligence summaries |
| `transfer` | 3 | `sare-runtime` | in_progress | Canonical transfer-ledger schema and runtime-linked transfer reporting are now part of the active port; verification and suite parity are still incomplete |
| `transforms` | 8 | `sare-core` | planned | Canonical rule system |
| `world` | 11 | `sare-runtime`, `sare-memory` | in_progress | `WorldSimulator` now provides lightweight rollout summaries for focus tasks; full embodied state and causal simulation are still missing |

## First implementation targets

### Core-first sequence

1. `graph`
2. `energy`
3. `transforms`
4. `search`
5. `runtime_state`
6. `orchestrator`
7. `solve_api`

## Tracking rule

When a Rust crate gains real code for a family, update that family from `planned` to `in_progress` and link the relevant crate path.
