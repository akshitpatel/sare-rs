# SARE-RS port audit — observations (Composer)

**Date:** 2026-04-18  
**Method:** Systematic cross-check of `docs/review.md` and `docs/full-port-orchestrator.md` against the current tree under `crates/`, `Cargo.toml`, and `/Users/akshitpatel/sare/python/sare/`. Full line-by-line review of every file is not practical; this report uses representative reads, `wc -l`, `find`, and targeted search for TODO/stub markers.

---

## 1. Executive verdict on `docs/review.md`

**Directionally correct:** The symbolic substrate (graph, parser, transforms, energy, beam/MCTS search) is the most complete layer; most Python-scale cognition (LLM orchestration, rich world model behavior, meta/self-improve loops, MLX heuristics) is still thin or absent in Rust.

**Several rows are factually wrong or stale** (see §3). After corrections, the qualitative conclusion still holds: **Rust is not a full replacement** for the combined C++ + Python system described in the original `sare` README.

---

## 2. Verified metrics (replacing stale numbers in `docs/review.md`)

| Claim in `docs/review.md` | Actual (this audit) |
|---------------------------|---------------------|
| “48 files across 4 crates” | **63** `*.rs` files under `crates/`; **6** workspace members in root `Cargo.toml` (`sare-core`, `sare-memory`, `sare-runtime`, `sare-api`, `sare-cli`, `sare-ingest`) |
| “67 modules (~50,000+ lines)” in `python/sare/` | **`228`** Python files under `python/sare/`; **`110,809`** total lines (`find` + `wc`) — the old module/line counts are **incorrect** |
| `brain.py` “10,545 lines” | **`10,544`** lines — negligible rounding error |
| `general_solver.py` “3,071” | **`3,070`** — same |
| `autonomous_trainer.py` “1,300” | **`1,299`** — same |

Line counts for Rust files cited in the old table were checked with `wc -l` (2026-04-18):

| File | Old review | Measured |
|------|------------|----------|
| `sare-runtime/src/solver.rs` | 410 | **409** |
| `sare-runtime/src/trainer.rs` | 124 | **123** |
| `sare-runtime/src/curriculum.rs` | 162 | **161** |
| `sare-runtime/src/acquisition.rs` | 285 | **284** |
| `sare-api/src/server.rs` | 442 | **441** |

These small deltas are normal drift; the **qualitative** “Python ≫ Rust” comparison stands.

---

## 3. Specific corrections to `docs/review.md`

### 3.1 `brain.py` → Rust “Missing”

The review states there is **no** Rust equivalent and lists `sare-runtime/src/orchestrator.rs` as if absent.

**Correction:** `orchestrator.rs` exists and is **~695 lines** (not trivial). It wires `SolveLoop`, `AcquisitionPlanner`, `CurriculumBroker`, `CognitionEngine`, runtime `ReflectionEngine`, `MetaEngine`, `WorldSimulator`, `AgentSociety`, `SocialCoordinator`, DB heartbeats, learn cycles, and snapshots. That **is** a brain-shaped orchestration slice, explicitly documented in `solver.rs` as replacing parts of `brain.py::run_batch()` / daemon hot paths.

**Updated assessment:** not “0% / missing”, but **partial orchestrator** — still far from `brain.py` scope (no dopamine, no monolithic event bus parity, no full module lifecycle), but the old row overstates the gap.

### 3.2 `knowledge/commonsense.py` → “Not ported”

**Correction:** There is **no** full port of `commonsense.py` (ConceptNet-style augmentation, semantic query API in Python).

There **is** `sare-ingest/src/commonsense.rs` (~222 lines) that imports `commonsense.json` into `commonsense_facts` with batching and documentation of the on-disk JSON shape. That is **ingest/persistence**, not behavioral parity.

**Updated assessment:** **Partial (data path only)**.

### 3.3 Reflection “0% ported” / `reflection_engine.rs` “stub”

Two different engines share the name pattern:

- **`sare-core/src/reflection/reflection_engine.rs`** (~229 lines): graph diff (`ReflectionDiff`), `AbstractRule`, structural comparison — **real logic**, not an empty stub.
- **`sare-runtime/src/reflection.rs`**: `ReflectionEngine` with **`macro_suggestions`** from recent successful episodes (transform-chain counting) and unit tests.

**Correction:** What remains largely unported is **`reflection/py_reflection.py`**-style **async LLM oracle** and rich causal induction from traces. Saying **“0% reflection”** is misleading; **non-LLM / structural / episode-mining reflection exists**.

### 3.4 `causal/counterfactual_reasoner.py` → “`counterfactual.rs` (stub)”

**Correction:** `sare-core/src/causal/counterfactual.rs` (~115 lines) implements `CounterfactualSimulator` with `simulate` / `compare_interventions` using `InterventionEngine` and an energy/score closure. That is **substantive** compared to a placeholder.

Parity with the **full Python reasoner** (800-line-class behaviors) is still unproven; the old label **“stub”** undersells the Rust core.

### 3.5 Wrong Python path in the “NOT PORTED” table

The review lists `creativity/creativity_engine.py`. Under `python/sare/`, the file found is **`neuro/creativity_engine.py`**. The review table should fix the path for traceability.

### 3.6 `learning/learning_policy.py` → “Not ported”

**Correction:** `sare-runtime/src/learning.rs` defines **`LearningStrategy`** and **`LearningPolicy`** traits (`allocate_sources`, etc.). This is a **skeletal type boundary**, not the Python adaptive policy implementation.

**Updated assessment:** **Scaffold / trait layer**, not “nothing”.

---

## 4. Corrections to `docs/full-port-orchestrator.md`

That document claims multiple C++-aligned primitives “have not reached Rust yet,” including:

- `abstraction/macro_builder.cpp` & `trace_miner.cpp`
- `causal/counterfactual.cpp` & `intervention.cpp`
- `verification/verification.cpp`

**Correction:** Rust already contains **`sare-core/src/abstraction/`** (`trace_miner.rs`, `macro_builder.rs`), **`sare-core/src/causal/`** (`counterfactual.rs`, `intervention.rs`), and **`sare-core/src/verification/mod.rs`** (e.g. `SyntaxChecker`, `StaticAnalyzer`). The orchestrator doc reads like an **older snapshot** and should be refreshed so planning targets **depth/parity/ wiring** instead of “file does not exist.”

**Still accurate:** **Plasticity** (`module_generator`, `sandbox_runner`, `pruning_manager` in C++) has **no** obvious Rust counterpart under `crates/` (search for `plasticity` only hits docs). That gap remains real.

**Parity claim “104/104”:** Not re-run in this audit session; treat as **claims to verify in CI** when touching solver/schema.

---

## 5. Items the original review did not mention (worth tracking)

- **`sare-runtime/src/llm_bridge.rs`**: OpenAI-compatible HTTP client and config — adapter surface for future LLM features; not equivalent to wiring all Python LLM call sites.
- **`sare-core/src/reasoning/fol_reasoner.rs`**: First-order reasoning slice; absent from the old module matrix.
- **`sare-runtime/src/predictive_engine.rs`**: Surprise / prediction-error style structures; related Python cognition may be only partially mirrored.

---

## 6. Implementation plan vs code

`docs/full-port-orchestrator.md` is a sensible **sequenced** plan (finish core abstractions → causal/reflection depth → brokers → concept graph → meta monitoring). **Action for maintainers:** reconcile Step 1–2 with the **already-present** Rust modules so work items describe **behavioral parity and tests**, not greenfield file creation.

`docs/review.md` Phase 1–4 priorities remain **reasonable**; the main fix is treating **orchestrator + partial reflection + causal core** as existing scaffolding rather than empty space.

---

## 7. Test / hygiene observation

`cargo test --workspace` fails **`sare-api`** assertions that expect **`schema_version == 4`** while `sare-memory` defines **`CURRENT_SCHEMA_VERSION = 6`** (`schema.rs`). The product code is consistent with v6; the **tests are stale**. Updating expected schema in `server.rs` tests (or deriving expected version from `CURRENT_SCHEMA_VERSION`) is a small maintenance fix unrelated to “feature ported?” but it affects **merge confidence**.

---

## 8. Revised completion estimate (qualitative)

Numeric “20–25%” is undefinable without a weighted feature checklist. With the corrections above:

- **Core symbolic engine:** still the strongest band (**high**).
- **Orchestration + API + SQLite + ingest:** **medium** — real code paths, not only stubs.
- **LLM-heavy / MLX / full Python cognitive parity:** still **low**.

So: **same strategic picture as `docs/review.md`, with orchestration and several core modules more advanced than the old wording implied**, and **two internal docs need factual sync** (`review.md` metrics and paths; `full-port-orchestrator.md` C++-parity list).

---

## 9. Suggested follow-ups (documentation only)

1. Regenerate the executive table in `docs/review.md` with **228 files / ~111k lines** for `python/sare/`, **63 Rust sources / 6 crates**, and corrected rows for **orchestrator**, **commonsense**, **reflection**, **counterfactual**, **creativity path**, **learning policy trait**.  
2. Update `docs/full-port-orchestrator.md` §2.1 to distinguish **“exists, needs parity depth”** vs **“absent”** (plasticity still absent).  
3. Fix API tests to expect schema **6** (or import the constant) so CI reflects reality.

---

*Auditor label: Composer (Cursor agent). This file is an independent observation log; it does not modify `docs/review.md` unless the team chooses to merge these corrections there.*
