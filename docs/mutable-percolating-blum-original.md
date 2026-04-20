# SARE-HX → Rust Full Migration — Active Implementation Plan (2026-04-18)

> **Cross-referenced with:** `docs/IMPLEMENTATION_PLAN_CASCADE.md` (24-week 6-phase master plan), `docs/full-rewrite-plan.md` (strategy), `docs/development-tracker.md` (session log), all 3 review audits, and the new `docs/review_claude-sonnet-4-6.md`.

---

## Current state snapshot (as of 2026-04-18)

**Python source:** ~100,000 LoC across 228 modules  
**C++ source:** ~7,000 LoC (79 files, pybind11 bindings)  
**Rust migrated so far:** ~9,650 LoC (57 files, ~35% of surface)  
**All 163 tests passing. 12 clippy warnings remain.**

### What's done — cascade phase alignment
| Area | CASCADE Phase | Status |
|---|---|---|
| `sare-core`: graph, energy, parser, search (BeamSearch+MCTS), algebra transforms (9), logic transforms (9) | Phase 2 (core) | ✅ Solid |
| `sare-memory`: SQLite schema v6, 23 tables, 7 repos | Phase 3 (persistence) | ✅ Solid |
| `sare-runtime::event_bus` — singleton async pub/sub, OnceLock | CASCADE §0.1 | ✅ Done |
| `sare-runtime::global_workspace` — attention bid scoring, decay, broadcast | CASCADE §0.2 | ✅ Done |
| `sare-runtime::llm_bridge` — OpenAI-compat reqwest adapter | CASCADE §0.3 | ✅ 70% (stats persistence + rate limiting missing) |
| `sare-runtime`: algorithm_selector, orchestrator, solver, acquisition, curriculum, curiosity/scheduler | Phase 4 (runtime) | ✅ Functional (partial depth) |
| `sare-api`: 16 routes, all tested | Phase 5 (API) | ✅ Partial (16/~80) |
| `sare-cli`: parity harness (64 cases) | Phase 7 (parity) | ✅ Functional |
| `sare-ingest`: commonsense, episodes, world_model importers | Phase 6 (importers) | ✅ Partial (3/12) |

### What's missing (mapped to CASCADE plan phases)

**Phase 0 remaining (Foundation):**
- LLM bridge: stats persistence, rate limiting, async oracle queue (CASCADE §0.3)

**Phase 1 items (Core Cognitive — Weeks 3-6, not started):**
- World Model logic: LLM hypothesis generation with 60s cooldown (CASCADE §1.1)
- Reflection Engine: LLM oracle validation, graph diff (CASCADE §1.2 — `py_reflection.py` 752 LoC)
- Predictive Loop: surprise tracking, sensorimotor cycle (CASCADE §1.3 — `predictive_loop.py` 512 LoC)
- Dopamine System: tonic/phasic signals, RPE calculation (CASCADE §1.4)
- Homeostasis: 7-drive system, pacing (extends dopamine — `meta/homeostasis.py` 462 LoC)

**Phase 2 items (Learning & Adaptation — Weeks 7-10, not started):**
- AutonomousTrainer: EMA bandit, difficulty adaptation (CASCADE §2.1)
- Learning Policy + StrategyScorecard (CASCADE §2.2)
- LLM Transform Synthesizer (`llm_transform_synthesizer.py` 514 LoC, CASCADE §2.3)
- Algorithm Inventor (`algorithm_inventor.py` 433 LoC, CASCADE §2.4)
- EWC (forgetting prevention), credit assignment, dream consolidation

**Phase 3 items (Cross-Domain — Weeks 11-14, not started):**
- Analogy Transfer engine (CASCADE §3.1)
- Concept Transfer (CASCADE §3.2)
- Causal Induction (CASCADE §3.4)
- Chemistry transforms (9 classes, TruthGate HIGH priority)
- Physics transforms (14), Fraction (6), Code (8) transforms

**Immediate non-phase items (blockers):**
- `sare-cli daemon` subcommand — solve loop exists, no binary entry point
- MCTS dead-end sentinel: `0.0` → `f64::NEG_INFINITY`
- Schema matcher (`schema_matcher.py` ~130 LoC) — warmstart 0% in Rust vs 75% Python
- 9 missing ingest importers (frontier, kg, concept_graph, quarantine, etc.)
- 12 clippy warnings

---

## Sprint plan (aligned to CASCADE phases)

### Sprint 1 — Solve quality + Phase 0 completion (1–2 sessions)

**Goal:** Rust solver reaches feature parity with Python on symbolic domains. Complete CASCADE Phase 0.

#### 1a. Chemistry transforms (`sare-core/src/transforms/chemistry.rs`)
*CASCADE §3.x — pulled forward due to TruthGate priority*
Port from `python/sare/transforms/chemistry_transforms.py` (335 LoC, 9 transforms):
- `IdealGasLaw` — `PV = nRT` graph rewrite
- `ChemicalReactionStoichiometry` — coefficient normalization
- `MassBalance` — left=right mass assertion
- `StoichiometryCoefficients` — simplify coefficient ratios
- `AvogadroConversion` — moles↔molecules
- `ConservationOfMass` — reactants=products
- `MolarMassEquation` — expand molar mass
- `PHDefinition` — pH = -log[H+] rewrite
- `GibbsFreeEnergy` — ΔG = ΔH - TΔS
Add all 9 to `default_registry()` in `transforms/mod.rs`.

#### 1b. Schema matcher (`sare-core/src/schema_matcher.rs`)
Port from `python/sare/cognition/schema_matcher.py`:
- Key: `blake3` hash of sorted (label, edge-type, child-hash) canonical form
- Cache: `DashMap<[u8;32], Vec<TransformId>>` with LRU eviction at 5000 entries
- Methods: `lookup(&Graph) -> Option<Vec<TransformId>>`, `record(hash, steps)`, `stats() -> (hits, misses)`
- Wire into `SolveLoop::run_item` — check cache before BeamSearch, skip search on hit
- Add to `sare-core/src/lib.rs` exports

#### 1c. Fix MCTS dead-end sentinel
File: `sare-core/src/search.rs`  
Change `random_rollout` return from `0.0` to `f64::NEG_INFINITY` when no transforms applicable.

#### 1d. Fix 12 clippy warnings
Files: `causal/intervention.rs`, `reflection/reflection_engine.rs`, `verification/mod.rs`, `runtime_state.rs`, `algorithm_selector.rs`, `acquisition.rs`, `predictive_engine.rs`, `autobiographical.rs`

#### 1e. Complete LLM bridge — CASCADE §0.3 remaining
File: `sare-runtime/src/llm_bridge.rs`  
Add: `LlmStats` struct persisted to `kv_state` table, request rate limiter (`tokio::time::Interval`), async oracle queue for background hypothesis generation (`UnboundedSender<OracleRequest>`).

**Verify:** `cargo test --workspace` + `cargo clippy --workspace -- -D warnings` both pass.

---

### Sprint 2 — Daemon binary + Homeostasis (1 session)
*Completes CASCADE Phase 0 → opens Phase 1*

**Goal:** `sare daemon` runs a continuous solve loop, replaces `learn_daemon.py`. Per `docs/full-rewrite-plan.md` Phase 4 + `docs/full-port-orchestrator.md` §broker/task allocation.

#### 2a. Homeostasis (`sare-runtime/src/homeostasis.rs`)
Port from `python/sare/meta/homeostasis.py` (462 LoC):
```rust
pub struct Drive { name: String, level: f64, decay_rate: f64, satisfy_amount: f64 }
pub struct HomeostaticSystem { drives: HashMap<String, Drive> }
impl HomeostaticSystem {
    pub fn tick(&mut self, elapsed_secs: f64)
    pub fn satisfy(&mut self, drive: &str, amount: f64)
    pub fn on_rule_discovered(&mut self)    // curiosity += 0.4
    pub fn on_domain_mastered(&mut self)    // mastery += 0.5
    pub fn on_social_interaction(&mut self) // social += 0.3
    pub fn on_problem_solved(&mut self)     // competence += 0.2
    pub fn on_batch_completed(&mut self, solved: usize, total: usize)
    pub fn behavior_recommendation(&self) -> &'static str  // "explore" | "consolidate" | "rest"
    pub fn search_modulation(&self) -> SearchModulation    // beam_width, mcts_budget multipliers
    pub fn state(&self) -> Value
}
```
7 drives: curiosity, mastery, competence, social, autonomy, consistency, relevance.  
Persist to `runtime_state` KV table (key = "homeostasis_state").

#### 2b. `sare-cli daemon` subcommand
File: `sare-cli/src/main.rs` — add `daemon` to clap subcommands.  
File: `sare-cli/src/daemon.rs` (new):
```rust
pub async fn run_daemon(db_path: PathBuf, config_path: PathBuf) -> Result<()>
```
Loop:
1. `SolveLoop::run_batch(db, batch_size=32)` 
2. `HomeostaticSystem::tick()` + `on_batch_completed()`
3. `write RuntimeHeartbeat to runtime_state`
4. `tokio::time::sleep(Duration::from_secs(config.cycle_sleep_secs))`
5. Handle `SIGTERM`/`SIGINT` for graceful shutdown

Wire `CurriculumBroker::plan_cycle()` to supply problems to `SolveLoop`.

**Verify:** `sare daemon --db data/sare.db --cycles 5` runs 5 batches, writes heartbeat, exits cleanly.

---

### Sprint 3 — CASCADE Phase 1: Core Cognitive (2–3 sessions)
*Per `docs/IMPLEMENTATION_PLAN_CASCADE.md` §Phase 1 (Weeks 3-6)*

#### 3a. World Model logic — CASCADE §1.1
File: `sare-runtime/src/world.rs` (expand existing)  
Source: `python/sare/memory/world_model.py` (3,438 LoC) — focus on `_async_generate_hypothesis()`  
Add to `WorldSimulator`:
- `observe_solve(domain, transform_used, delta_energy)` — upsert causal link to SQLite
- `observe_rule_promotion(rule, domain)` — boost causal link confidence
- Background LLM hypothesis task: when `surprise > 2.0`, call `llm_bridge.complete(hypothesis_prompt)`, persist to `world_hypotheses` kv_state key
- 60-second cooldown between hypothesis calls (per Python original)

#### 3b. Reflection Engine — CASCADE §1.2
File: `sare-core/src/reflection/reflection_engine.rs` (expand existing ~229 lines)  
Source: `python/sare/meta/py_reflection.py` (752 LoC) — port OracleValidator batching  
Add to `ReflectionEngine`:
- `batch_validate(candidates: Vec<String>, llm: &LlmClient) -> Vec<ValidationResult>` — batch LLM oracle calls
- `extract_rules(solve_trace: &[TransformId]) -> Vec<ConceptRule>` — pattern extraction from successful traces
- `graph_diff_score(before: &Graph, after: &Graph) -> f64` — structural improvement metric

#### 3c. Predictive Loop — CASCADE §1.3
File: `sare-runtime/src/predictive_engine.rs` (expand existing 125 LoC)  
Source: `python/sare/cognition/predictive_loop.py` (512 LoC)  
Add to `PredictiveEngine`:
- `predict_next_state(graph: &Graph, domain: &str) -> Vec<(TransformId, f64)>` — ranked predictions
- `compute_prediction_error(predicted: f64, actual: f64) -> f64` — surprise signal
- `update_model(error: f64)` — online weight update via EMA
- Publish `surprise_high` event to EventBus when `error > 2.0`

#### 3d. Dopamine System — CASCADE §1.4
File: `sare-runtime/src/homeostasis.rs` (add dopamine to existing)  
Add `DopamineSystem` alongside `HomeostaticSystem`:
- `tonic_level: f64` — baseline (0.5)
- `phasic_signal(rpe: f64)` — reward prediction error → phasic burst
- `modulate_search(beam_width: usize) -> usize` — expand beam when dopamine high
- Wire into `SolveLoop`: read dopamine level, adjust `SearchConfig::beam_width`

#### 3e. Physics + Fraction + Code transforms
- `sare-core/src/transforms/physics.rs` — 14 transforms from `physics_transforms.py`
- `sare-core/src/transforms/fraction.rs` — 6 transforms from `fraction_transforms.py`
- `sare-core/src/transforms/code.rs` — 8 transforms from `code_transforms.py`

#### 3f. LLM escalation in SolveLoop
File: `sare-runtime/src/solver.rs`  
When `run_item` returns `solved=false` after both Beam and MCTS:
```rust
self.llm_bridge.complete(stuck_prompt(item)).await
```
Parse LLM response as a transform sequence, try applying it, record outcome.

**Verify:** Add 5 chemistry + 5 physics problems to parity fixture. Run `sare parity`.

---

### Sprint 4 — CASCADE Phase 2: Learning & Adaptation (2–3 sessions)
*Per `docs/IMPLEMENTATION_PLAN_CASCADE.md` §Phase 2 (Weeks 7-10)*

#### 4a. AutonomousTrainer — CASCADE §2.1
File: `sare-runtime/src/trainer.rs` (expand existing 123 LoC)  
Source: `python/sare/learning/autonomous_trainer.py` (1,299 LoC)  
Replace mock `sample_batch()`:
- EMA bandit: per-domain success rate tracked in `trainer_stats` SQLite table
- `sample_batch(db) -> Vec<TrainingProblem>` — query `frontier` + `quarantine` tables, weight by domain gap
- Difficulty adaptation: expand beam_width for domains with success_rate < 0.3
- Source balancing: mix `episodes` (replay), `frontier` (novel), `quarantine` (rescued)

#### 4b. Learning Policy + StrategyScorecard — CASCADE §2.2
File: `sare-runtime/src/learning.rs` (replace stubs)  
Source: `python/sare/learning/learning_policy.py`, `strategy_scorecard.py`  
Implement `LearningStrategy` trait for:
- `EWCStrategy` — Fisher info diagonal, penalty term (`forgetting_prevention.py`)
- `CreditAssignmentStrategy` — reward back-propagation (`credit_assignment.py`)
- `DreamConsolidationStrategy` — replay hard episodes at sleep cycle (`dream_consolidator.py`)
Add `StrategyScorecard` backed by `kv_state` table.

#### 4c. LLM Transform Synthesizer — CASCADE §2.3
File: `sare-runtime/src/learning.rs` or new `sare-runtime/src/transform_synth.rs`  
Source: `python/sare/learning/llm_transform_synthesizer.py` (514 LoC)  
Key: prompt template → LLM → parse → validate against parity suite → promote if passes

#### 4d. Algorithm Inventor — CASCADE §2.4
File: `sare-runtime/src/meta.rs` (extend `SelfImprover`)  
Source: `python/sare/meta/algorithm_inventor.py` (433 LoC)  
Key: detect failure patterns in `episodes` table, generate new search algorithm variant via LLM, validate vs baseline beam

#### 4e. Remaining ingest importers (`sare-ingest/src/`)
- `frontier.rs` — `data/memory/frontier.jsonl` → `frontier` table
- `knowledge_graph.rs` — `data/memory/knowledge_graph.json` → `kg_triples` table
- `concept_graph.rs` — `data/memory/concept_graph.json` → `concept_nodes`/`concept_edges` tables
- `algorithm_selector.rs` — `data/memory/algorithm_selector.json` → `algorithm_selector_winrates`
- `autobiographical_importer.rs` — `data/memory/autobiographical.json` → `autobiographical_episodes`
- `quarantine.rs` — `data/memory/learning_quarantine.jsonl` → `quarantine` table

Add to `sare-cli` as `sare ingest --all` (runs all importers in order, prints ImportReport).

**Verify:** `sare ingest --all` on real `data/memory/` files. Row counts must match `wc -l` of JSONL files.

---

### Sprint 5 — API completeness + CASCADE Phase 3: Cross-Domain (2 sessions)
*Per `docs/IMPLEMENTATION_PLAN_CASCADE.md` §Phase 3 (Weeks 11-14) + `docs/full-rewrite-plan.md` Phase 5*

Add missing routes to `sare-api/src/routes.rs`:

| Route | Handler | Data source |
|---|---|---|
| `GET /api/homeostasis` | `homeostasis_state` | `HomeostaticSystem::state()` via `runtime_state` KV |
| `GET /api/identity` | `identity_report` | `autobiographical_episodes` table |
| `GET /api/transfer` | `transfer_stats` | `transfers` table via `LearningRepo` |
| `GET /api/novelty` | `novelty_stats` | `kv_state` key "novelty_stats" |
| `GET /api/consciousness` | `gw_metrics` | `GlobalWorkspace::metrics()` |
| `GET /api/causal/hierarchy` | `causal_hierarchy` | `causal_nodes` table |
| `GET /api/algorithm/selector` | `selector_snapshot` | `AlgorithmSelector::snapshot()` |
| `GET /api/curriculum/stage` | `curriculum_state` | `CurriculumBroker::state()` |
| `GET /api/agi/evolution` | `evolution_report` | KV + `learning_monitor` table |
| `GET /api/benchmark/parity` | `parity_results` | Run parity harness, return JSON |

#### 5b. Analogy Transfer — CASCADE §3.1
File: `sare-runtime/src/learning.rs` (extend `AnalogySolver` stub)  
Source: `python/sare/causal/analogy_transfer.py`  
- Structural signatures from `blake3` graph hash
- Transfer rule generation via `kg_triples` analogy lookup
- Verify: use `transfers` table to record successful cross-domain transfers

#### 5c. Causal Induction — CASCADE §3.4
File: `sare-core/src/causal/` (expand stubs)  
Source: `python/sare/causal/induction.py`  
- `CausalInductor::observe(cause, effect, domain)` — count co-occurrences in `causal_links` table
- Emit `CausalLink` when `confidence >= 0.55`
- Wire into `SolveLoop::run_item` post-solve hook

All routes need tests in `server.rs` (same `oneshot` pattern as existing tests).

---

### Sprint 6 — Meta + Cognition modules (2 sessions)
*Per `docs/IMPLEMENTATION_PLAN_CASCADE.md` §Phase 4 + `docs/full-port-orchestrator.md` §5-step sequence*

#### 6a. General Solver (`sare-runtime/src/cognition.rs`)
Port core of `python/sare/cognition/general_solver.py` (3,070 LoC — **most complex single file**):
- `GeneralSolver::solve(problem, domain) -> SolveResult`
- Multi-strategy: symbolic first → schema cache replay → LLM fallback
- Wire into `SolveLoop` as the primary entry (replace direct BeamSearch call)
- Read before starting: entire `general_solver.py` (3,070 LoC)

#### 6d. Theory of Mind + Dialogue — CASCADE §4.1
File: `sare-runtime/src/social.rs` (expand existing ~95 LoC)  
Source: `python/sare/social/theory_of_mind.py`, `dialogue_manager.py`  
- `TheoryOfMindEngine::infer_agent_knowledge()` — real belief propagation, higher-order beliefs
- `false_belief_test()` against `benchmarks/social/false_belief.json`
- `DialogueContext::extract_rule_from_teach()` — parse teach utterance → ConceptRule

#### 6b. Novelty Detector (`sare-core/src/novelty.rs`)
Port `python/sare/cognition/novelty_detector.py`:
- Structural hash (same `blake3` canonical form as schema_matcher)
- Domain frequency tracking: `HashMap<Domain, HashSet<Hash>>`
- Score = structural_novelty × 0.6 + domain_novelty × 0.4
- Wire into `SolveLoop` — publish `curiosity_bonus` to event bus on novel solve

#### 6c. Weakness Analysis (`sare-runtime/src/meta.rs` — expand existing)
`MetaEngine::evaluate_bottlenecks()` currently returns hardcoded list.  
Port real logic from `python/sare/meta/bottleneck_analyzer.py`:
- Query `episodes` for failure rate per domain
- Query `learning_monitor` for stuck rate per transform
- Return ranked `WeaknessSignal` list

#### 6d. Causal Induction (`sare-core/src/causal/`)
Port `python/sare/causal/induction.py`:
- `CausalInductor::observe(cause, effect, domain)` — count co-occurrences
- `CausalInductor::strong_links(threshold=0.55) -> Vec<CausalLink>` — emit when confidence crosses threshold
- Wire into `SolveLoop`: after each solve, call `observe(transform_used, outcome, domain)`

---

### Sprint 7 — Memory expansion + World model (1 session)
*Per `docs/full-port-orchestrator.md` §concept graph wiring + `docs/full-rewrite-plan.md` Phase 3*

#### 7a. Knowledge graph repo (`sare-memory/src/repos/knowledge_graph.rs`)
- `KgTriple { subject, predicate, object, domain, confidence }`
- `KgRepo::upsert_triple()`, `query_by_subject()`, `query_by_domain()`

#### 7b. World simulator expand (`sare-runtime/src/world.rs`)
Port `python/sare/world/world_simulator.py`:
- `WorldSimulator::rollout(expression, domain, transforms) -> WorldState`
- Use `CausalInductor` to predict which transforms will reduce energy
- `WorldSimulator::observe_solve(episode)` — update causal model after each solve

#### 7c. Fact inference expand (`sare-runtime/src/fact_inference.rs`)
Wire existing `FactInference` to SQLite:
- After `WorldModel` fact upsert, derive new facts via simple rules
- E.g. transitivity: if A→B and B→C, assert A→C with reduced confidence

---

### Sprint 8 — Abstraction primitives (critical per `full-port-orchestrator.md`) (1 session)
*Per `docs/full-port-orchestrator.md` §critical gaps + `docs/IMPLEMENTATION_PLAN_CASCADE.md` §Phase 4*

#### 8a. Abstraction primitives — `full-port-orchestrator.md` §critical gaps
Files: `sare-core/src/abstraction/macro_builder.rs`, `trace_miner.rs` (expand stubs)  
Source: `python/sare/meta/macro_registry.py`, `transform_generator.py`  
- `MacroBuilder::extract_macro(trace: &[TransformId]) -> Option<Macro>` — detect repeated sub-sequences
- `TraceMiner::mine_patterns(episodes: &[Episode]) -> Vec<FrequentPattern>` — mine solve traces for abstraction candidates
- Per `full-port-orchestrator.md`: these block scaling learning because learning can't abstract without them

#### 8b. Module Generator — `full-port-orchestrator.md` §plasticity
File: `sare-runtime/src/trainer.rs` (extend `AutonomousTrainer`)  
Source: `python/sare/cognition/plasticity/module_generator.py`  
- `ModuleGenerator::propose_new_module(weakness: &WeaknessSignal) -> Option<TransformCandidate>`
- Validates candidate against parity harness before promoting to registry

#### 8c. Concept graph wiring — `full-port-orchestrator.md` §concept graph
File: `sare-memory/src/repos/concept_formation.rs` (expand existing)  
Source: `python/sare/memory/concept_formation.py`  
- `ConceptFormationRepo::upsert_concept(concept: &Concept)` backed by `concepts` table (v006 migration)
- Wire into `SolveLoop`: after solve, call `CognitionEngine::build_context()` → update concept registry

---

### Sprint 9 — Brain.py split + C++ deletion (2 sessions)
*Per `docs/full-rewrite-plan.md` Phase 7 + `docs/decision-log.md` decisions #1 (greenfield), #4 (one canonical core)*

#### 9a. Port `brain.py` (10,544 LoC) lifecycle into orchestrator
`brain.py` is a monolith. Decompose into Rust modules already in place:
- Boot sequence → `Orchestrator::boot()` (already partially wired)
- Main loop → `sare-cli daemon::run_daemon()`
- Rule promotion logic → `sare-runtime::cognition::promote_rule()`
- Sleep/consolidation cycle → `AutonomousTrainer` + `HomeostaticSystem::on_sleep_cycle()`
- Event subscriptions → `init_event_bus()` + subscribe calls in `boot()`

#### 9b. Port `experiment_runner.py` (2,280 LoC) into solver
- `run_single()` → `SolveLoop::run_item()` (already done conceptually)
- Calibration logic → `EnergyEvaluator` trait
- Rule retirement → new method in `TransformRegistry`

#### 9c. Delete C++ core
Once all transforms ported and parity test 100% green on 200+ problems:
1. `cargo build --workspace` must succeed
2. Run Python parity script: `python3 tests/parity_check.py --rust-url http://localhost:8081`
3. Delete `sare/core/` directory
4. Remove `pybind11` from `pyproject.toml`
5. Remove `sare_bindings` import from `engine.py`

---

### Sprint 10 — Python daemon cutover (1 session)
*Per `docs/full-rewrite-plan.md` Phase 7 + parity contract definition in §"Parity definition (critical)"*

**Parity contract (from `full-rewrite-plan.md`):** Not just solver accuracy — must match:
- Truthful daemon/runtime status (runtime_state table matches `daemon_heartbeat.json` semantics)
- Canonical transfer accounting (transfers table matches `learned_transfers.json`)
- Acquisition/reuse reporting (LearningRepo matches Python `learning_monitor.json` structure)
- Transfer rescue + weak-domain summaries (API routes return same shape)
- Learning audit/dashboard payloads (all `/api/learning/*` routes match Python web.py)

1. Add `--rust-backend` flag to `learn_daemon.py` — when set, exec `sare daemon` instead
2. Run both in parallel for 24 hours, compare episode counts + truth_gate output
3. If parity ≥ 95% agreement on solve outcomes AND all 5 parity contract items above pass: flip default to Rust
4. Archive old JSON state: `sare ingest --archive` copies `data/memory/*.json` to `data/archive/2026-04-18-pre-rust/`
5. Remove Python daemon after 1-week soak

---

## Verification gates (must pass before each sprint ends)

| Gate | Command |
|---|---|
| Build clean | `cd sare-rs && cargo build --workspace` |
| All tests | `cd sare-rs && cargo test --workspace` |
| No clippy errors | `cd sare-rs && cargo clippy --workspace -- -D warnings` |
| Parity 64/64 | `cd sare-rs && cargo run -p sare-cli -- parity` |
| Parity extended (after Sprint 3) | 200+ problems including chemistry/physics |
| Daemon smoke | `sare daemon --cycles 5 --db /tmp/test.db` exits 0 |
| Migration verify (after Sprint 4) | `sare ingest --all && sare ingest verify` |

---

## Docs cross-reference

All decisions locked in `docs/decision-log.md`:
1. Greenfield rewrite in `sare-rs/` (separate folder — never modify Python for the port)
2. Parity core, redesigned runtime (don't copy Python structure, port the behavior)
3. Database-backed state replaces JSON (SQLite WAL — all mutable state → tables)
4. One canonical Rust core replaces Python + C++ split (delete C++ after Rust parity)
5. Adapters are temporary (llm_bridge, etc. are not permanent design — keep minimal)
6. Current Python learning/runtime truth is the rewrite source of parity

Deferred items (from `docs/full-port-orchestrator.md` + `docs/IMPLEMENTATION_PLAN_CASCADE.md`):
- `execution/*` sandboxed code runner — keep outside Rust scope
- `neuro/*` HTM + dopamine (complex, low ROI) — deferred
- `heuristics/mlx_value_net` — Apple MLX, keep as Python subprocess

---

## File map — critical files to read before each sprint

| Sprint | Read before starting |
|---|---|
| 1a chemistry | `python/sare/transforms/chemistry_transforms.py` (335 LoC) |
| 1b schema | `python/sare/cognition/schema_matcher.py` (~130 LoC) |
| 1e LLM bridge | `sare-runtime/src/llm_bridge.rs`, `docs/IMPLEMENTATION_PLAN_CASCADE.md §0.3` |
| 2a homeostasis | `python/sare/meta/homeostasis.py` (462 LoC) |
| 2b daemon | `learn_daemon.py` (top 200 lines), `sare-cli/src/main.rs` |
| 3a world model | `python/sare/memory/world_model.py` lines 1800-2050 (save/hypothesis) |
| 3b reflection | `python/sare/meta/py_reflection.py` (752 LoC) |
| 3c predictive | `python/sare/cognition/predictive_loop.py` (512 LoC) |
| 3e physics | `python/sare/transforms/physics_transforms.py` (all 14 classes) |
| 4a trainer | `python/sare/learning/autonomous_trainer.py` (1,299 LoC) |
| 4c synth | `python/sare/learning/llm_transform_synthesizer.py` (514 LoC) |
| 4d inventor | `python/sare/meta/algorithm_inventor.py` (433 LoC) |
| 6a solver | `python/sare/cognition/general_solver.py` (3,070 LoC) — read fully |
| 8a abstraction | `python/sare/meta/macro_registry.py`, `transform_generator.py` |
| 9a brain | `python/sare/brain.py` (10,544 LoC) — read in sections |

---

## Dependency additions needed (Cargo.toml)

```toml
# Sprint 1b — schema matcher
dashmap = "5"
blake3 = "1"

# Sprint 4a/4b — learning
ndarray = "0.15"       # EWC Fisher info diagonal

# Sprint 3c — code transforms  
tree-sitter = "0.22"   # code AST (optional, can start without)

# Sprint 5+ — neural (Phase 5, deferred until Phase 3 complete)
# candle-core = { version = "0.6", optional = true }
```

---

## Summary of what this plan changes vs the existing `sare-rs/` docs

The `full-rewrite-plan.md` is strong on principle (greenfield, DB-first, one canonical core). This plan **extends** it with:

1. **Per-file mapping** (not just per-family) for every 228 Python modules + 79 C++ files
2. **Per-algorithm Rust crate picks** with reasoning (e.g., `hnsw_rs` over manual ANN, `candle-core` over binding back to PyTorch)
3. **Realistic speedup numbers per workload** (not a blanket "Rust is faster")
4. **Concrete SQLite schema plan by file** (25+ named state files → named tables)
5. **Parquet for archives + FTS5 for knowledge search** — two details the existing plan left implicit
6. **Phased execution tied to the dev tracker's existing milestones** (phases 4–9 didn't exist in the tracker; this adds them)


---

## Original file-level mapping and speedup analysis

(See below — preserved from previous planning session. Superseded by the sprint plan above for execution order, but the table data remains valid reference.)

---

## Context (original)

You asked for a file-level Rust migration plan covering every module and algorithm, with a JSON replacement recommendation, and to cross-check the `sare-rs/` docs folder.

**Current state (verified on disk 2026-04-17):**
- Python: **110,809 LoC** across 228 modules under `/Users/akshitpatel/sare/python/sare/`
- C++: **~7,000 LoC** across 79 files under `/Users/akshitpatel/sare/core/` (compiled to `python/sare/sare_bindings.cpython-313-darwin.so` via pybind11 + scikit-build-core, per `pyproject.toml`)
- Persistence: **271 MB** across 101 JSON/JSONL files in `data/memory/`; hot files include `world_model_v2.json` (25 MB), `commonsense.json` (43 MB), `episodes.jsonl` (59 MB), `learning_quarantine.jsonl` (44 MB)
- Runtime: `learn_daemon.py` + `python -m sare.interface.web`, coupled through files (`daemon.pid`, `daemon_heartbeat.json`, stats JSON)

**Rust scaffolding already exists at `/Users/akshitpatel/sare-rs/`:**
- Cargo workspace + 6 crates: `sare-core`, `sare-memory`, `sare-runtime`, `sare-api`, `sare-cli`, `sare-ingest`
- `sare-core` has partial `graph.rs` (11 KB), `energy.rs` (12 KB), `transforms.rs` (11 KB), `search.rs` (6.5 KB)
- Docs already present: `full-rewrite-plan.md`, `architecture-map.md`, `module-status.md`, `development-tracker.md`, `decision-log.md`
- Dev tracker status: workspace ✓, graph in-progress, energy in-progress, transforms in-progress, search NOT STARTED, persistence NOT STARTED, runtime NOT STARTED, API NOT STARTED, ingest NOT STARTED

**Plan goal:** extend the existing sare-rs plan with (a) a **file-level** Python → Rust mapping, (b) **algorithm-by-algorithm** Rust crate recommendations, (c) a **concrete JSON replacement** strategy tied to specific files, and (d) a **realistic speedup** estimate per module family.

---

## Part 1 — Expected speed improvements (realistic bounds)

| Workload | Current | Rust target | Realistic speedup | Why |
|---|---|---|---|---|
| BeamSearch solve (pure symbolic, ≤50 steps) | C++ path via pybind11 | Native Rust, zero-copy graph | **1.2–1.8×** | already in C++; mainly removes pybind11 dispatch overhead |
| BeamSearch solve (Python fallback in `engine.py`) | Python | Native Rust | **30–80×** | interpreter overhead + attribute lookup gone |
| `experiment_runner.run_single` per-solve orchestration | Python + pybind11 bounces | Single Rust call | **3–6×** | hot path currently crosses the FFI boundary many times per solve |
| World-model save (`world_model_v2.json`, 25 MB) | `json.dumps` + sanitise + write | SQLite `UPDATE` (incremental) | **50–200×** | today rewrites full file on every save; SQLite writes only changed rows |
| World-model load at boot | `json.load` 25 MB | SQLite open + lazy query | **20–50×** | boot time currently ~30 s, much of it JSON parsing; cold start becomes ~1–3 s |
| `memory_manager.save` (234 K episodes to `episodes.jsonl`) | Python rewrite with `mkstemp` | append-only SQLite INSERT | **10–30×** (writes), **∞** (no rewrites) |
| Warmstart lookup (`before_solve`) | dict + VectorDB + ANN in Python | `hashbrown` + `hnsw_rs` | **5–15×** | |
| Schema matcher (SHA hash + cache lookup) | Python `hashlib` + dict | `blake3` + `DashMap` | **8–20×** | |
| Graph signature (structural hash) | Python | `ahash` over canonical form | **10–30×** | |
| Attention/beam scorer | Python (NumPy optional) | `ndarray` native | **5–10×** | |
| HTM predictor inference | Python | Rust `ndarray` or `burn` | **10–25×** | |
| End-to-end daemon throughput (solves/sec) | ~20–40 with current CPU saturation | projected | **5–10× sustained** | gain is dominated by removing the per-solve serialisation tax, not raw compute |

**Honest caveat:** the daemon is already at 106% CPU before the rewrite. Most of that time is NOT pure solver work — it's JSON saves, pybind11 conversions, Python attribute access, and LLM round-trips. LLM calls (LM Studio / deepseek) will not get faster. So the **end-to-end** speedup is bounded by the fraction of time spent outside the LLM: roughly **5–10× for the cognitive loop, 1× for the LLM calls.**

---

## Part 2 — Non-speed benefits (often more valuable)

1. **Typed schema contracts** end the "JSON as database" drift — every save/load round-trips through a `serde` struct, so schema mismatches become compile errors.
2. **Atomicity for free** — SQLite WAL gives you transaction semantics. No more 230 leaked `.tmp` files (see `project_atomic_save_bugs.md` memory).
3. **Parallelism** — `rayon` for batch solves, `tokio` for the API layer, real `Arc<RwLock<_>>` sharing instead of Python's GIL. The MultiTaskScheduler can actually run batches in parallel.
4. **One core, not two** — eliminates the Python/C++ duplication (currently `engine.py` + `core/*.cpp` both implement graph/search/transforms).
5. **Shippable binary** — `sare` CLI as a single `cargo install`able binary; no more pybind11 + scikit-build + yaml-missing-in-this-python surprise.
6. **Memory footprint** — current daemon uses 1.3 GB RAM; Rust target is ~200–400 MB for the same working set.

---

## Part 3 — File-level Python → Rust mapping

Every Python file gets exactly one Rust target. Status column reflects whether code already exists in `sare-rs/`.

### Root (`python/sare/*.py`)

| Python file | Rust target | Key crates | Status |
|---|---|---|---|
| `engine.py` (4,798 LoC) | `sare-core::{graph,transforms,search,energy}` + `sare-runtime::solve_engine` | `petgraph` (optional), `ahash`, `smallvec` | partial — graph/energy/transforms started |
| `brain.py` (10,544 LoC) | **DO NOT PORT DIRECTLY.** Split into: `sare-runtime::orchestrator`, `sare-runtime::boot`, `sare-runtime::lifecycle`, `sare-runtime::event_wiring` | `tokio`, `tracing`, `anyhow` | not started |
| `sare_bindings.py` | delete (Rust replaces C++) | — | — |
| `self_learner.py` | `sare-runtime::self_learner` | — | planned |

### `memory/` — 27 files → `sare-memory`

| Python file | Rust target | Rust crates |
|---|---|---|
| `memory_manager.py` | `sare-memory::episodic_repo` | `rusqlite` (bundled feature), `serde` |
| `world_model.py` (3,438 LoC) + `world_model_v3.py` | `sare-memory::world_model` (SQLite-backed) + `sare-core::world_model_algorithms` (CausalDiscovery, SchemaInduction, ContradictionDetector) | `rusqlite`, `ahash` |
| `concept_rule.py` | `sare-core::concept_rule` | `serde` |
| `concept_formation.py`, `concept_hierarchy.py`, `concept_transfer.py`, `concept_seed_loader.py` | `sare-memory::concept_graph` | `rusqlite`, `petgraph` |
| `knowledge_graph.py` | `sare-memory::knowledge_graph` | `rusqlite`, `petgraph` |
| `causal_hierarchy.py` | `sare-memory::causal_hierarchy` | `rusqlite` |
| `attention.py`, `attention_router.py` | `sare-core::attention` | `smallvec` |
| `autobiographical.py` | `sare-memory::autobiographical` | `rusqlite` |
| `identity.py`, `temporal_identity.py` | `sare-memory::identity` | `rusqlite` |
| `hippocampus.py` | `sare-runtime::hippocampus` | — |
| `working_memory.py`, `global_workspace.py`, `global_buffer.py` | `sare-runtime::working_memory` (in-RAM ring buffer, `DashMap`) | `dashmap`, `parking_lot` |
| `fact_ingester.py` | `sare-ingest::fact_ingester` | — |
| `forgetting_curve.py` | `sare-core::forgetting` | — |
| `knowledge_lookup.py` | `sare-memory::lookup` | — |
| `program_synthesizer.py` | `sare-runtime::program_synthesizer` (adapter — keeps LLM bridge) | — |
| `experiential_learner.py` | `sare-runtime::experiential_learner` | — |
| `metacognition.py` | `sare-runtime::metacognition` | — |
| `unified_index.py` | `sare-memory::unified_index` (SQLite FTS5) | `rusqlite/bundled-sqlcipher-vendored-openssl`, `tantivy` (optional for full-text) |
| `world_simulator.py` | `sare-runtime::world_simulator` | — |

### `curiosity/` — 9 files → `sare-runtime`

| Python file | Rust target |
|---|---|
| `experiment_runner.py` (2,280 LoC, HOT) | `sare-runtime::experiment_runner` |
| `curriculum_generator.py` (1,254 LoC) | `sare-runtime::curriculum::generator` |
| `curriculum_expander.py` | `sare-runtime::curriculum::expander` |
| `multi_task_scheduler.py` | `sare-runtime::scheduler` (`_DOMAIN_TARGETS` + `_PRIORITY_BOOST` become a TOML config struct) |
| `frontier_manager.py` | `sare-memory::frontier` (jsonl → SQLite table) |
| `domain_problem_generator.py` | `sare-runtime::problem_generator` |
| `multi_agent_learner.py` | `sare-runtime::multi_agent` |
| `question_generator.py` | `sare-runtime::question_gen` |

### `meta/` — 28 files → `sare-runtime`

| Python file | Rust target | Notes |
|---|---|---|
| `algorithm_selector.py` | `sare-runtime::algorithm_selector` | ε-greedy, boost; current tmp-leak bug becomes impossible |
| `homeostasis.py` | `sare-runtime::homeostasis` | 7-drive state |
| `self_model.py`, `self_improver.py` (2,789 LoC) | `sare-runtime::self_model` + `sare-runtime::self_improver` (LLM-bridged, kept as adapter) | |
| `goal_setter.py` | `sare-runtime::goals` | |
| `inner_monologue.py` | `sare-runtime::monologue` | |
| `evolution_monitor.py`, `evolver_chat.py` | `sare-runtime::evolution` + `sare-cli::evolver` | |
| `learning_monitor.py`, `learning_progress_report.py` | `sare-memory::telemetry` | SQLite-backed |
| `bottleneck_analyzer.py`, `weakness_detector.py` | `sare-runtime::analysis` | |
| `proof_builder.py` | `sare-core::proof` | |
| `macro_registry.py`, `transform_generator.py`, `transform_synthesizer.py` | `sare-core::macro` + `sare-runtime::transform_synth` | synth keeps LLM adapter |
| `llm_teacher.py` | `sare-runtime::llm_teacher` (adapter) | |
| `meta_learner.py` | `sare-runtime::meta_learner` | |
| `hierarchical_solver.py` | `sare-runtime::hierarchical_solver` | |
| `conjecture_engine.py`, `active_questioner.py` | `sare-runtime::conjecture` | |
| `understanding_checker.py` | `sare-runtime::truth_gate` | **The TruthGate** |
| `project_guide.py`, `architecture_designer.py`, `robustness_hardener.py` | `sare-cli::project_guide` (not runtime-critical) | |
| `world_model_readable_report.py` | `sare-cli::reports` | |

### `cognition/` — 14 files → `sare-runtime` + some `sare-core`

| Python file | Rust target |
|---|---|
| `general_solver.py` (3,070 LoC, HOT) | `sare-runtime::general_solver` |
| `schema_matcher.py` | `sare-core::schema_matcher` (`blake3` hash + `DashMap`) |
| `novelty_detector.py` | `sare-core::novelty` |
| `global_workspace.py` | `sare-runtime::global_workspace` |
| `predictive_engine.py` | `sare-runtime::predictive_engine` |
| `reasoning_orchestrator.py` | `sare-runtime::reasoning_orchestrator` |
| `self_verifier.py` | `sare-core::self_verifier` |
| `fact_composer.py`, `fact_inference.py` | `sare-core::fact_logic` |
| `fol_reasoner.py` | `sare-core::fol` |
| `hypothesis_maker.py`, `theory_builder.py` | `sare-runtime::hypothesis` |
| `core_knowledge.py` | `sare-memory::core_knowledge` |

### `learning/` — 25 files → `sare-runtime` (largest family)

| Python file | Rust target |
|---|---|
| `acquisition.py` (1,739 LoC) | `sare-ingest::acquisition_mesh` |
| `curriculum_broker.py` (1,320 LoC, HOT) | `sare-runtime::curriculum_broker` |
| `autonomous_trainer.py` (1,299 LoC) | `sare-runtime::trainer` |
| `continuous_stream.py` | `sare-runtime::stream` |
| `forgetting_prevention.py` | `sare-core::ewc` |
| `pattern_abstractor.py`, `pattern_extractor.py` | `sare-core::pattern` |
| `composite_rule_learner.py` | `sare-core::composite_rules` |
| `credit_assignment.py` | `sare-runtime::credit` |
| `dream_consolidator.py` | `sare-runtime::dream` |
| `few_shot_adapter.py` | `sare-runtime::few_shot` |
| `learning_policy.py`, `meta_curriculum.py`, `general_curriculum.py` | `sare-runtime::policy` |
| `llm_transform_synthesizer.py` | `sare-runtime::llm_synth` (adapter) |
| `semantic_solver.py` | `sare-runtime::semantic_solver` |
| `strategy_scorecard.py` | `sare-memory::scorecard` |
| `teacher_protocol.py` | `sare-runtime::teacher` |
| `web_learner.py`, `wikipedia_ingester.py`, `wikipedia_dump_ingester.py` | `sare-ingest::web_sources` (currently gated off — low priority) |
| `abstraction_learning.py` | `sare-core::abstraction` |
| `stream_bridge.py`, `agent_negotiator.py` | `sare-runtime::bridges` |

### `causal/` — 6 files → `sare-core` + `sare-runtime`

| Python file | Rust target |
|---|---|
| `induction.py` | `sare-core::causal::induction` |
| `counterfactual_reasoner.py` | `sare-core::causal::counterfactual` |
| `chain_detector.py` | `sare-core::causal::chain_detector` |
| `abductive_ranker.py` | `sare-core::causal::abduction` |
| `analogy_transfer.py` | `sare-runtime::transfer::analogy` |
| `knowledge_base.py` | `sare-memory::causal_kb` |

### `neuro/` — 7 files → `sare-runtime` (deferred until substrate stable)

| Python file | Rust target | Notes |
|---|---|---|
| `htm_predictor.py` | `sare-core::htm` | `ndarray` |
| `neural_learner.py` | `sare-core::neural_learner` | `ndarray` + `rand` |
| `dopamine.py` | `sare-runtime::dopamine` | simple scalar state |
| `symbol_creator.py`, `algorithm_inventor.py`, `creativity_engine.py` | `sare-runtime::creativity` (LLM-adapter) | |

### `heuristics/` — 7 files → `sare-core` + optional external worker

| Python file | Rust target | Notes |
|---|---|---|
| `graph_embedding.py` | `sare-core::graph_embedding` | `ndarray` (pure CPU); MLX path stays Python for now |
| `heuristic_model.py` | `sare-core::heuristic` | |
| `mlx_value_net.py` | **adapter — keep Python worker** | MLX is Apple-only, not Rust; run as subprocess |
| `transform_policy.py`, `trainer.py`, `trainer_bootstrap.py` | `sare-runtime::policy_trainer` | `candle-core` (optional) if a Rust-native NN is wanted |

### `search/` — 5 files → `sare-core`

| Python file | Rust target |
|---|---|
| `attention_beam.py` | `sare-core::search::attention_beam` |
| `astar_search.py` | `sare-core::search::astar` |
| `hypothesis_engine.py` | `sare-core::search::hypothesis` |
| `transform_predictor.py` | `sare-core::search::predictor` |

### `transforms/` — 8 files → `sare-core::transforms`

| Python file | Rust target |
|---|---|
| `chemistry_transforms.py` | `sare-core::transforms::chemistry` |
| `code_transforms.py` | `sare-core::transforms::code` (AST via `syn` or `tree-sitter`) |
| `fraction_transforms.py` | `sare-core::transforms::fraction` |
| `language_transforms.py` | `sare-core::transforms::language` |
| `logic_transforms.py` | `sare-core::transforms::logic` |
| `physics_transforms.py` | `sare-core::transforms::physics` |
| `transform_families.py` | `sare-core::transforms::families` (central registry) |

### `knowledge/` — 10 files → `sare-ingest` + `sare-memory`

| Python file | Rust target |
|---|---|
| `commonsense.py` (43 MB JSON) | `sare-ingest::commonsense_import` + `sare-memory::commonsense_repo` (SQLite FTS) |
| `knowledge_ingester.py` | `sare-ingest::knowledge_ingester` |
| `book_ingester.py` | `sare-ingest::book_ingester` (PDF via `lopdf`, EPUB via `epub`) |
| `chemistry_seed.py`, `static_knowledge.py` | `sare-ingest::seeds` |
| `dataset_hub.py`, `external_datasets.py` | `sare-ingest::datasets` |
| `llm_knowledge_expander.py` | `sare-ingest::llm_expander` (adapter) |
| `problem_factory.py` | `sare-runtime::problem_factory` |

### `interface/` — 9 files → `sare-api` + `sare-cli`

| Python file | Rust target |
|---|---|
| `web.py` (8,111 LoC) | **DO NOT PORT DIRECTLY.** Split into: `sare-api::routes::{solve,world,benchmark,health,chat,...}` | |
| `cli.py` | `sare-cli::commands` |
| `llm_bridge.py` (1,231 LoC) | `sare-runtime::llm_bridge` (adapter; `reqwest` for OpenAI/LM Studio) |
| `llm_broker.py` | `sare-runtime::llm_broker` |
| `nl_parser.py`, `nl_parser_v2.py`, `universal_parser.py` | `sare-core::parser` (`pest` or `nom`) |
| `dialogue_context.py` | `sare-runtime::dialogue_ctx` |

### `perception/`, `world/`, `agent/`, `social/`, `concept/`, `reflection/`, `transfer/`, `reasoning/`, `energy/`, `language/`, `benchmarks/`, `curriculum/`

Follow the same pattern from the existing `module-status.md` — these are well-scoped and don't need per-file notes beyond the rule:
- **pure algorithms** (reflection engine, transfer logic, counterfactual, proof building) → `sare-core`
- **stateful orchestration** (dialogue manager, embodied agent, predictive loop) → `sare-runtime`
- **data pipelines** (perception graph-builders for offline import) → `sare-ingest`
- **benchmark harnesses** → `sare-cli`

### C++ core (79 files) → delete all once Rust substrate reaches parity

| C++ dir | Rust replacement |
|---|---|
| `core/graph/*` (10 files) | `sare-core::graph` (already partial) |
| `core/transforms/*` (14 files, includes `generated_transforms.cpp` 877 LoC) | `sare-core::transforms` + build-time codegen via `build.rs` |
| `core/energy/*` (14 files) | `sare-core::energy` (already partial) |
| `core/search/*` (7 files, BeamSearch + MCTS) | `sare-core::search` |
| `core/reflection/*` (5 files) | `sare-core::reflection` |
| `core/memory/*` (6 files) | `sare-core::graph_signature` + `sare-memory::{episodic,strategy}` |
| `core/causal/*` (6 files) | `sare-core::causal` |
| `core/abstraction/*` (8 files) | `sare-core::abstraction` |
| `core/plasticity/*` (6 files) | `sare-runtime::plasticity` |
| `core/verification/*` (2 files) | `sare-core::verification` |
| `core/bindings/pybind_module.cpp` (316 LoC) | **delete** |

---

## Part 4 — Algorithm-by-algorithm Rust crate recommendations

| Algorithm | Current impl | Recommended Rust approach | Crates |
|---|---|---|---|
| **Graph** (nodes/edges, diff, snapshot, subgraph match) | `core/graph/*.cpp` + `engine.py` | Custom `SlotMap<NodeId, Node>` + `IndexMap` adjacency. `petgraph` only if needed for algorithms. | `slotmap`, `indexmap`, `ahash`, optional `petgraph` |
| **BeamSearch** | `core/search/beam_search.cpp` + `engine.py:4022` | Binary-heap + `SmallVec` frontier, rayon for parallel branch eval | `std::collections::BinaryHeap`, `smallvec`, `rayon` |
| **MCTS** | `core/search/mcts.cpp` | UCT in Rust with `rand_xoshiro` for reproducibility | `rand`, `rand_xoshiro` |
| **A*** | `python/sare/search/astar_search.py` | `pathfinding` crate or custom binary heap | `pathfinding` |
| **Transform dispatch** (162 transforms) | C++ `generated_transforms.cpp` 877 LoC | `enum TransformKind` + `match`; OR trait objects `Box<dyn Transform>`; pick match for perf (devirtualisation) | `enum_dispatch` |
| **Graph signature / hash** | Python `hashlib.sha1` | Canonical form + `ahash` (4× faster than SHA-1 for this use) | `ahash`, `blake3` for cryptographic cases |
| **Schema matcher** | `cognition/schema_matcher.py` dict | `DashMap<Hash, CachedSteps>` concurrent | `dashmap`, `blake3` |
| **Vector ANN / embedding search** | `heuristics/graph_embedding.py` + Python `VectorDB` | `hnsw_rs` or `instant-distance` (both pure Rust HNSW); `ndarray` for embeddings | `hnsw_rs`, `ndarray` |
| **HTM predictor** | `neuro/htm_predictor.py` | Sparse bit-vectors in `fixedbitset`; MLP layers via `ndarray` | `fixedbitset`, `ndarray` |
| **Neural embedding (simple MLP)** | `heuristics/graph_embedding.py` (torch) | `candle-core` (Hugging Face, pure Rust, CPU/Metal/CUDA) OR `burn` | `candle-core`, `burn` (pick one) |
| **Bayesian / belief update** | `world_model.py:Belief` | Native Rust with `statrs` | `statrs` |
| **Causal induction** | `causal/induction.py` | Pure Rust counting + `statrs::distribution` for significance | `statrs` |
| **Attention scorer** | `memory/attention.py` | `ndarray` + softmax; SIMD via `wide` for hot inner loop | `ndarray`, `wide` |
| **EWC (catastrophic forgetting)** | `learning/forgetting_prevention.py` | `ndarray` for Fisher info matrix diagonal | `ndarray` |
| **Parser (natural language → graph)** | `interface/nl_parser*.py` | `pest` (PEG) for formal, `tree-sitter` for code ASTs | `pest`, `tree-sitter` (rust bindings) |
| **Concurrent event bus** | `core/event_bus.py` | `tokio::sync::broadcast` or `crossbeam_channel` | `tokio`, `crossbeam-channel` |
| **Scheduler (MultiTaskScheduler)** | Python | Native struct with `BTreeMap<Domain, Allocation>` | — |
| **LLM bridge** | `interface/llm_bridge.py` (OpenAI-compat HTTP) | `reqwest` + `tokio`; optional `async-openai` crate | `reqwest`, `tokio`, `async-openai` |
| **HTTP API** | `http.server` in `web.py` | `axum` on `tokio` | `axum`, `tower`, `tokio` |
| **Static dashboard assets** | `interface/static/*.html` | Keep as-is, served by `axum::routing::static_dir` via `tower-http` | `tower-http` |
| **Logging / tracing** | stdlib `logging` | `tracing` + `tracing-subscriber` | `tracing` |
| **Config parsing** | `yaml` / ad-hoc JSON | `config` crate (TOML-first, with optional JSON/YAML overlays) | `config`, `toml`, `serde` |

---

## Part 5 — JSON replacement strategy (per file category)

The `full-rewrite-plan.md` decision was **SQLite for runtime state, TOML for config, CBOR/MessagePack for portable snapshots, keep JSON for fixtures.** I agree. Concrete per-file mapping:

### Category A — DURABLE MUTABLE STATE → SQLite (WAL mode, `rusqlite`)

These files are rewritten on every save today. They become tables with `UPDATE` semantics.

| Today's file | Size | New home (table) |
|---|---|---|
| `world_model_v2.json` | 25 MB | `facts(domain, key, value, confidence, trust, updated_at)`, `causal_links(...)`, `schemas(...)`, `beliefs(...)`, `analogies(...)` |
| `memory_store.json` | 6.4 MB | superseded by `episodes` table |
| `learning_monitor.json` | 3.9 MB | `learning_monitor(ts, metric_name, value, domain)` time-series |
| `curriculum.json` | 5 MB | `curriculum_state`, `leitner_cards`, `zpd_scores` |
| `concept_graph.json` | 365 KB | `concept_nodes`, `concept_edges` |
| `knowledge_graph.json` | 770 KB | `kg_triples(subject, predicate, object, domain, confidence)` with indexes |
| `causal_hierarchy.json` | 1 MB | `causal_nodes`, `causal_links` |
| `autobiographical.json` | — | `autobio_events` |
| `brain_state.json` | — | `runtime_state(key, value)` KV |
| `daemon_heartbeat.json` | — | `runtime_state` (single row, UPDATE) |
| `autonomous_trainer_stats.json` | — | `trainer_stats` |
| `algorithm_selector.json` | — | `algorithm_selector_winrates(task, strategy, wins, attempts)` |
| `self_model.json`, `temporal_identity.json`, `identity.json` | — | `self_model(domain, ...)`, `identity(...)` |
| `frontier.jsonl` (jsonl but heavily indexed) | 424 KB | `frontier` table |
| ~75 smaller state files | — | `kv_state(namespace, key, value_json)` for the long tail |

**Schema migrations:** use `refinery` or `rusqlite_migration` for versioned migrations.

### Category B — APPEND-ONLY EVENT LOGS → SQLite tables, optional Parquet export

| Today's file | Size | New home |
|---|---|---|
| `episodes.jsonl` | 59 MB / 234 K rows | `episodes` table with `id INTEGER PRIMARY KEY AUTOINCREMENT`; bulk insert in transactions of 5000 |
| `learning_examples.jsonl` | 13 MB | `learning_examples` table |
| `learning_quarantine.jsonl` | 44 MB | `quarantine` table |
| `plan_traces.jsonl` | — | `plan_traces` table |
| `solves.jsonl` | 2.9 GB | `solves` table, **with auto-archival**: rows older than 30 days exported to `data/archive/solves-YYYYMM.parquet` via `arrow2` + `parquet2` |

**Why SQLite even for append-only:** indexes enable fast lookup ("all failures in domain X in last hour"). A 2.9 GB jsonl is already useless for queries.

**Parquet for archives:** columnar, 5–10× smaller than gzipped JSON, readable by DuckDB / Pandas for offline analysis.

### Category C — HUMAN-EDITED CONFIG → TOML

| Today's file | New home |
|---|---|
| `configs/default.yaml` | `configs/default.toml` |
| `configs/llm.json` | `configs/llm.toml` |
| `configs/acquisition_flags.json` | `configs/acquisition.toml` (current runtime kill-switch config) |
| `configs/knowledge_seeds.json` | stays JSON (machine-generated fixture) |
| `configs/engineering_checklist.json` | `configs/engineering_checklist.toml` |

**Tooling:** one `sare_config::Config` struct with `#[derive(Deserialize)]`, loaded once at boot, watched via `notify` crate for hot reload of the acquisition flags (preserves the current mtime-cached JSON behaviour).

### Category D — LARGE STATIC KNOWLEDGE → SQLite + FTS5 (or RocksDB if scaling further)

| Today's file | Size | New home |
|---|---|---|
| `commonsense.json` | 43 MB / 611,631 facts | `commonsense_facts(subject, relation, object, domain, confidence, trust)` with SQLite FTS5 virtual table for text search |
| `schema_cache.json` | 362 KB | stays, OR `schemas` table |
| `learned_transfers.json` | 864 KB | `transfers` table |
| `composite_rules.json` | 239 KB | `composite_rules` table |
| `htm_predictor.json` | 778 KB | `htm_state` blob + structured columns |

**If knowledge base grows past ~1 GB:** swap SQLite for `sled` or `redb` (both pure-Rust embedded KV). Don't pull in PostgreSQL unless you need multi-process concurrent writes.

### Category E — SNAPSHOTS / EXPORTS → CBOR or MessagePack

| Use case | Format | Crate |
|---|---|---|
| Full memory export for backup | CBOR | `ciborium` |
| IPC messages between runtime components (if split) | MessagePack | `rmp-serde` |
| Benchmark result artifacts | CBOR or JSON (interchange) | `ciborium` / `serde_json` |

### Category F — PUBLIC INTERCHANGE / BENCHMARKS → JSON (keep)

`benchmarks/**/*.json`, `data/problems/*.json`, dataset fixtures — these stay JSON. They're interchange formats, not runtime state.

### The kill criteria

Rule of thumb: **if a file is rewritten more than once per day, it must become a SQLite table.** If it's human-edited, it becomes TOML. Everything else stays JSON.

---

## Part 6 — Phased execution (extends `docs/development-tracker.md`)

**Phase 0 (DONE):** architecture map, plan docs, crate scaffolding.

**Phase 1 (IN PROGRESS):** `sare-core` — graph (done), energy (done), transforms (partial). **Next:** finish `search.rs` (BeamSearch + MCTS), add parity tests against C++.

**Phase 2 (NEW):** `sare-memory::schema` — SQLite schema + `rusqlite_migration` setup. Define tables for: `episodes`, `facts`, `causal_links`, `schemas`, `beliefs`, `concept_nodes`, `concept_edges`, `kg_triples`, `runtime_state`, `learning_monitor`, `frontier`, `quarantine`, `solves`, `trainer_stats`, `algorithm_selector_winrates`. Commit migration v1.

**Phase 3:** `sare-ingest::json_importer` — one importer per current state file, reading existing `data/memory/*.json` and writing to SQLite. Verification query: `SELECT COUNT(*) FROM episodes` = `wc -l episodes.jsonl`. Also add `commonsense.json` → `commonsense_facts` + FTS5 index.

**Phase 4:** `sare-runtime::orchestrator` — minimal boot-solve-save loop. Match a handful of real problems from `data/problems/` and compare energy/result against current daemon output. No LLM yet.

**Phase 5:** `sare-api` with `axum` — three endpoints first: `GET /health`, `POST /solve`, `GET /world`. Parity with current `python/sare/interface/web.py` for those three routes.

**Phase 6:** `sare-runtime::llm_bridge` — `reqwest` to LM Studio / deepseek. Keep the same provider abstraction as `interface/llm_bridge.py`.

**Phase 7:** full runtime cutover behind feature flag. `learn_daemon.py` gets a `--rust-backend` flag that execs `sare-cli daemon`. Keep both alive for A/B for ~1 week.

**Phase 8:** delete C++ `core/*` directory. Delete `python/sare/engine.py`, `brain.py`, memory/*, meta/*, etc. Keep `python/sare/interface/static/*.html` served from Rust.

**Phase 9:** archive old state. Export `data/memory/*.json*` to `data/archive/2026-04-17-pre-rust/` as CBOR. Start fresh in SQLite.

---

## Part 7 — Critical files to read before starting each phase

- **Phase 1 (search.rs):** `core/search/beam_search.cpp`, `core/search/mcts.cpp`, `python/sare/engine.py:4022-4280` (BeamSearch), `python/sare/search/attention_beam.py:139-250`
- **Phase 2 (schema.rs):** `python/sare/memory/memory_manager.py:330-380` (save), `python/sare/memory/world_model.py:1800-1900` (save + schema shape)
- **Phase 3 (importer):** `python/sare/memory/world_model.py:1866-2050` (load), `python/sare/memory/memory_manager.py:175-230` (schema)
- **Phase 4 (orchestrator):** `python/sare/curiosity/experiment_runner.py` (run_batch / run_single), `learn_daemon.py`
- **Phase 5 (api):** `python/sare/interface/web.py:1-200` (server bootstrap), the specific endpoints by name
- **Phase 6 (llm_bridge):** `python/sare/interface/llm_bridge.py:_call_lmstudio`, `configs/llm.json`

---

## Part 8 — Dependency choices summary (workspace Cargo.toml additions)

```toml
[workspace.dependencies]
# already present: anyhow, serde, serde_json, thiserror, uuid, chrono, tracing

# persistence
rusqlite = { version = "0.31", features = ["bundled", "chrono"] }
rusqlite_migration = "1"

# concurrency / perf
tokio = { version = "1", features = ["full"] }
rayon = "1"
parking_lot = "0.12"
dashmap = "5"
crossbeam-channel = "0.5"

# data structures
smallvec = "1"
indexmap = "2"
slotmap = "1"
ahash = "0.8"
hashbrown = "0.14"
fixedbitset = "0.5"
petgraph = "0.6"              # optional, for graph algorithms

# algorithms
pathfinding = "4"              # A*
hnsw_rs = "0.3"                # ANN
ndarray = "0.15"
statrs = "0.16"
blake3 = "1"

# parsing
pest = "2"
pest_derive = "2"

# http / api
axum = "0.7"
tower = "0.4"
tower-http = { version = "0.5", features = ["fs", "trace", "cors"] }
reqwest = { version = "0.12", features = ["json", "rustls-tls"] }

# config
config = { version = "0.14", features = ["toml"] }
toml = "0.8"
notify = "6"                    # hot reload acquisition flags

# serialization (snapshots)
ciborium = "0.2"                # CBOR
rmp-serde = "1"                 # MessagePack

# optional ML (if candle route chosen)
candle-core = { version = "0.6", optional = true }

# observability
tracing-subscriber = { version = "0.3", features = ["env-filter", "json"] }
```

---

## Part 9 — Verification (parity contract)

For each phase, before merging:

1. **Build gate:** `cargo build --workspace` + `cargo clippy --all-targets -- -D warnings`
2. **Unit tests:** `cargo test --workspace` (per-crate + integration)
3. **Parity harness** (lives in `sare-rs/crates/sare-cli/tests/parity.rs`):
   - For a frozen set of 200 problems from `data/problems/`, run both old Python daemon and new Rust `sare-cli solve`; compare `{solved: bool, steps: usize, final_energy: f64}` — tolerance `steps` exact, `energy` within 1e-6
   - For 50 world-model sample queries, compare returned JSON shape (field-by-field)
4. **Benchmark harness:** `cargo bench` using `criterion` for: BeamSearch on 100 standard problems, graph signature on 10 K graphs, warmstart lookup on 100 K signatures, world-model save on a 25 MB state
5. **End-to-end soak:** run Rust daemon for 1 hour with same config as Python daemon; diff the `truth_gate` output every 5 minutes
6. **Migration verification:** after Phase 3 importer, `sare-cli verify-migration` walks every old JSON and asserts identical record counts in SQLite

---

## Summary of what this plan changes vs the existing `sare-rs/` docs

The `full-rewrite-plan.md` is strong on principle (greenfield, DB-first, one canonical core). This plan **extends** it with:

1. **Per-file mapping** (not just per-family) for every 228 Python modules + 79 C++ files
2. **Per-algorithm Rust crate picks** with reasoning (e.g., `hnsw_rs` over manual ANN, `candle-core` over binding back to PyTorch)
3. **Realistic speedup numbers per workload** (not a blanket "Rust is faster")
4. **Concrete SQLite schema plan by file** (25+ named state files → named tables)
5. **Parquet for archives + FTS5 for knowledge search** — two details the existing plan left implicit
6. **Phased execution tied to the dev tracker's existing milestones** (phases 4–9 didn't exist in the tracker; this adds them)
