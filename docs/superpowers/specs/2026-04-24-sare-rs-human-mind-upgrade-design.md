# SARE-RS Human-Mind Upgrade — Design Spec

**Date:** 2026-04-24
**Scope:** Structural upgrade (1-3 months)
**Resources assumed:** Small team, GPU available, generous LLM budget
**Evaluation stance:** New AGI-direction benchmarks + ablation-based validation
**Representation strategy:** Per-family embedding spaces with learned cross-family alignment

---

## 1. Motivation

Prior analysis of the codebase established that SARE-RS is a well-architected symbolic learning scaffold, but most of its "learning" is one of:

- **Sophisticated bookkeeping** (confidence = `0.2 + support_count * 0.05`; "latent memory" is a bag-of-words index; working memory rebuilds from the DB on every call)
- **LLM wrapping** (generation, interpretation, and much of reasoning outsourced to the oracle)
- **Architectural scaffolding for empty loops** (`batch_validate()` returns the prior unchanged; `episodes_to_trace()` is explicitly a stub; composite rules are two hardcoded biology constants)

The only genuinely-learning component is `RuleInducer` — anti-unification over symbolic expression graphs. It is real, it works, and it is restricted to one domain (algebra/logic). The single highest-leverage design move is to close broken feedback loops and generalize the one working learning mechanism beyond its current domain, supported by real learned representations and a real cognitive session loop.

This spec describes seven coordinated changes that together make SARE-RS measurably closer to a human mind: it learns from experience, its confidence means something, its working memory persists within a reasoning session, it reasons toward goals rather than off the cuff, and it knows *why* its reasoning fails — not just *that* it failed.

## 2. Goals and non-goals

### Goals

- Close the validation feedback loop so beliefs actually update from outcomes.
- Replace keyword/TF-IDF "latent" retrieval with genuinely learned per-family embedding spaces that update from experience.
- Extend the working rule-induction mechanism beyond symbolic algebra to factual and causal triples.
- Replace 1990s-style string-split information extraction with LLM-structured typed extraction.
- Make working memory a persistent activation store within a session (decay, interference, binding, spreading activation).
- Add real goal-directed reasoning (means-ends analysis with replanning) instead of goal weights that only nudge the curriculum.
- Add metacognitive failure attribution so the system knows which step in its reasoning went wrong.
- Prove each mechanism is load-bearing via ablation infrastructure and AGI-direction benchmarks.

### Non-goals

- Not a from-scratch rewrite. Existing SQLite schema is preserved; migrations are additive.
- Not a replacement for the LLM oracle. The oracle remains available; we're constraining how much work it does, and measuring the gap between "with oracle" and "without oracle" as the primary public metric of learning.
- Not a full multi-modal system. Adding vision, audio, or robotics is out of scope.
- Not a meta-policy learner. Learning the curriculum weights themselves (package C from brainstorming) is deferred — it depends on Phase 1 foundations landing cleanly first.

## 3. Architecture overview

### 3.1 Work items and dependency ordering

```
  (1) Validation loop + calibrated confidence ─┐
  (4) LLM-structured extraction                ─┤ Phase 1 (wks 1-3)
  (5) Persistent working memory skeleton       ─┘
                        │
                        ▼
  (2) Per-family encoders + cross-family align ─┐
  (3) Extend rule_inducer to triples           ─┤ Phase 2 (wks 4-8)
  (6) Goal-directed reasoning                  ─┘
                        │
                        ▼
  (7) Metacognitive trace modeling             ─── Phase 3 (wks 9-12)
```

Phase 1 fixes the ground-truth signal (validation + calibrated confidence + typed extraction) that all downstream learning depends on, and installs the working-memory skeleton that Phase 3's traces need. Phase 2 builds the learning substrate (embeddings, extended induction, planner). Phase 3 layers metacognition on top.

### 3.2 Crates and modules affected

- **New crate `sare-learning`** — GPU/ML code (encoders, alignment modules, contrastive training loop, replay buffer). Isolated from `sare-runtime` so symbolic reasoning stays lean. Uses `candle_core` / `candle_nn` for Rust-native training.
- **New crate `sare-eval`** — AGI-direction benchmarks. Separate from `sare-runtime/src/eval_harness.rs` (which remains for regression testing).
- **New module `sare-runtime/src/traces.rs`** — structured reasoning traces.
- **New module `sare-runtime/src/goals.rs`** — goal stack, means-ends analysis, replanning. Distinct from the existing `goal_setter.rs`, which is narrower in scope and gets renamed `curriculum_weights.rs` to reflect its actual function.
- **Rewritten `sare-runtime/src/latent_memory.rs`** — thin client over `sare-learning` encoders. Bag-of-words prototype implementation deleted.
- **Rewritten parts of `sare-runtime/src/working_memory.rs`** — becomes a two-layer store: in-process session cache over DB fallback.
- **Rewritten parts of `sare-runtime/src/reflection.rs`** — `batch_validate()` becomes async with real oracle resolution; `episodes_to_trace()` deleted in favor of the new `traces.rs`.
- **Rewritten parts of `sare-ingest/src/candidate_graph.rs`** — string-split path becomes a feature-flagged fallback; LLM-structured extraction is the primary path.
- **Additive SQLite migrations** — new tables for oracle requests, calibration bins, validation outcomes, working-memory sessions, encoder checkpoints, induced rules, traces, WM snapshots, and failure attributions. Full migration list and phase ordering in §11. No backward-incompatible changes.

---

## 4. Phase 1 — Foundations (weeks 1-3)

### 4.1 Validation loop redesign

**Problem.** `reflection.rs::batch_validate()` returns `prior_confidence` unchanged synchronously. The oracle call is fire-and-forget. Nothing ever updates from validation outcomes.

**Design.**

- `OracleClient` becomes request/response with persisted futures. Each validation request receives a `request_id` and is stored in a new `oracle_requests` table with fields: `(request_id, status ∈ {pending, resolved, failed}, request_payload, response_payload, created_at, resolved_at)`.
- `batch_validate()` becomes async and awaits oracle resolution, or returns a `ValidationHandle` the caller awaits. The synchronous stub path is removed entirely.
- A separate `OracleReconciler` worker drains resolved requests → applies belief updates → writes trace entries (new `validation_outcomes` table: `item_id, predicted_confidence, oracle_verdict, delta, checkpoint_id, recorded_at`).
- `ReflectionEngine::extract_and_promote()` stops calling `episodes_to_trace()`. It now reads actual trace entries persisted by the solver (Phase 3 delivers the full trace format; Phase 1 writes the minimal structure needed for validation outcomes).

### 4.2 Calibrated confidence

**Problem.** `confidence = 0.2 + support_count * 0.05` (and equivalent formulas elsewhere) is citation-counting, not a probability. Stated confidence does not predict empirical accuracy.

**Design.**

- New table `calibration_bins(domain, item_kind, predicate, bucket_low, bucket_high, n_predictions, n_correct, last_updated)`.
- Each validation outcome increments the appropriate bin.
- The current formula output is renamed `raw_score`. A new field `calibrated_confidence` is derived by isotonic regression per `(domain, item_kind)` slice. Isotonic fit runs nightly in the reflection worker. Bins with fewer than 30 samples fall back to a global prior.
- Consumers (curriculum, working memory, analogy, planner) read `calibrated_confidence`, not `raw_score`.
- Reliability diagrams (stated vs empirical accuracy per decile) become a first-class dashboard metric and one of the AGI-direction benchmarks (§7).

### 4.3 LLM-structured extraction

**Problem.** `CandidateGraph::from_chunks` splits text on `" because "`, `" is "`, `" leads to "`, etc. Brittle, hardcoded confidence, cannot handle arbitrary phrasing.

**Design.**

- New module `sare-ingest/src/structured_extractor.rs`. Takes a text chunk and prompts the LLM with a strict JSON schema: `{facts: [{subject, predicate, object, polarity, confidence}], causal: [{cause, mechanism, effect, confidence}], concepts: [{term, definition, representation_family}], counterexamples: [...]}`.
- LLM output is validated against the schema via serde. Malformed output is logged and rejected, never coerced.
- The old regex/string-split path remains as a feature-flagged fallback (`EXTRACTOR=regex_fallback`) for offline/no-LLM runs and reproducibility in unit tests. Not deleted.
- Confidence per extracted item comes from the LLM's stated confidence. Over time it gets calibrated against empirical outcomes (plumbing installed in Phase 1, loop closes in Phase 3 when traces land).
- Prompt caching on chunk boundaries: same chunk + same schema version = no re-call. Schema versioning is explicit so cache invalidation is clean.

### 4.4 Persistent working-memory skeleton

**Problem.** `working_memory.rs::build_snapshot()` rebuilds from the DB every call. No session continuity, decay, or interference.

**Design (Phase 1 installs skeleton; Phase 2 wires spreading activation once encoders exist).**

- New in-process `WorkingMemorySession` struct: `HashMap<ItemId, Activation>` where `Activation { last_accessed_at, activation_level, source_chain, bindings: HashMap<Role, ItemId> }`.
- **Decay:** exponential with configurable half-life (default 60s of reasoning-time, not wall-clock).
- **Capacity:** soft cap of 12 items; when exceeded, eviction is activation-weighted random (not strictly lowest-first — this models empirical working-memory noisiness). The cap is configurable per session.
- **Interference:** accessing an item boosts its activation but slightly dampens semantic neighbors. (Phase 1 uses a placeholder "nothing dampened" stub; Phase 2 fills this in once encoder neighborhoods exist.)
- `build_snapshot()` becomes two layers: the session cache on top, DB fallback below. Items already in session return without DB hit. DB retrieval triggers insertion into session with fresh activation.
- New table `working_memory_sessions(session_id, started_at, ended_at, summary_json)` — sessions persist between runs for long-running daemons, recovered on startup.

---

## 5. Phase 2 — Representations and reasoning layer (weeks 4-8)

### 5.1 Per-family encoders

Four encoders, one per representation family. Each produces a **384-dim** vector (matches MiniLM native, skipping a projection layer on textual).

| Family | Encoder | Input → Output |
|---|---|---|
| **Textual** | Fine-tuned MiniLM (unfrozen last 2 layers + projection head) | Raw text → 384-dim |
| **Symbolic** | Tree-LSTM over the `Graph` AST from `solver.rs` | Expression tree → 384-dim |
| **Causal** | Triple encoder: `[cause_emb ; mechanism_emb ; effect_emb]` → MLP → 384-dim, where each component re-uses the textual encoder | Causal triple → 384-dim |
| **Procedural** | Small Transformer over transform-chain tokens from episode solving | `[t₁, t₂, ..., tₙ]` → 384-dim |

Implemented in `sare-learning` crate using `candle_core` / `candle_nn`. Inference on CPU (sub-ms after model load). Training on GPU, nightly batch.

### 5.2 Cross-family alignment

Alignment is a separate learned module, not a single fused space. This preserves the structural role system that `analogy.rs` already depends on.

- Alignment modules: `align_textual_to_symbolic`, `align_textual_to_causal`, `align_symbolic_to_causal`, etc. Each is a small MLP (input 384 → hidden 512 → output 384). Only the pairs that matter get modules; procedural↔causal alignment is deferred until there's evidence it's needed.
- **Training objective:** contrastive loss. Positive pair = LLM labels two items as "expressing the same abstraction." Negative pairs = random same-family and cross-family items, plus hard negatives from items flagged `split_candidate` or `contradicts` in the belief graph.
- Alignment is unidirectional and composable. Crossing families is always explicit — you never accidentally mix spaces.

### 5.3 Self-distillation training signal

The most dangerous zone for circularity. Designed to prevent it:

- **Teacher label:** the LLM is asked, for pairs of (episode, episode) or (fact, fact), "do these express the same underlying abstraction? answer yes/no + abstraction description." This is the positive-pair label.
- **Teacher calibration check:** a held-out set of ~500 human-labeled pairs (annotated by the team during Phase 1) measures LLM labeling accuracy. If the LLM is <80% accurate on these, alignment training is suppressed until the prompt is fixed. We never blindly trust the teacher.
- **Hard negatives:** items flagged `split_candidate` or `contradicts` in the belief graph, plus random same-family items.
- **Experience replay buffer:** rolling window of the last N `(pair, label, embeddings-at-time-of-labeling)` tuples. Nightly training pass uses the buffer. Older pairs are periodically re-labeled to catch concept drift.

### 5.4 Training cadence and deployment

- **Inference online** on CPU.
- **Training nightly** on GPU, batches of ~10k pairs from the replay buffer.
- Each trained checkpoint gets a hash stored in `encoder_checkpoints` table. Embeddings are stored alongside their encoder-version. On checkpoint promotion, the full embedding index is rebuilt.
- **Promotion gate:** a new checkpoint is only promoted if it does not regress on AGI-direction benchmarks (§7). Ablation discipline enforced here.

### 5.5 Replacing `latent_memory.rs`

- Old `LatentMemory` (bag-of-words prototypes) is deleted.
- New `LatentMemory` is a thin client: takes a query, routes it through the appropriate encoder, does approximate nearest-neighbor search (HNSW index) in the per-family space, optionally returns cross-family neighbors via the alignment modules.
- `LatentPrototype` survives as a compatibility surface; its fields are computed on-the-fly from cluster centroids in encoder space.
- Ablation: `LATENT_MEMORY_MODE ∈ {neural, keyword, off}` — compare neural-learned vs the old keyword index vs nothing at all.

### 5.6 Downstream consequences

- `analogy.rs::classify_role` stops being a 36-entry lookup — structural roles emerge from clustering in symbolic-encoder space, with human-readable labels attached via LLM self-distillation.
- `working_memory.rs` spreading activation now has a real semantic neighborhood to spread through (Phase 1's interference stub gets filled in).
- `cognition.rs::build_context` stops being frequency histograms and becomes neighborhood queries in encoder space.

### 5.7 Persistent working memory (full version)

Phase 1 built the skeleton. Phase 2 completes it:

- **Spreading activation via encoder neighbors.** When an item's activation crosses a threshold, its top-k nearest neighbors in the appropriate per-family space receive a fractional boost (default 0.15 × source activation, k=5). This is the mechanism that makes "thinking about X" pull related concepts into reach.
- **Binding.** Items hold role-bindings as `HashMap<Role, ItemId>`. Roles are strings, interpretation is per-context. (Typed role structs may follow later if lint-time safety becomes valuable.)
- **Session boundaries.** Default session = one top-level goal's lifetime. Sub-goals share the parent's session. Cross-session persistence only via the compressed summary, never via live activations. Explicit session API: `WorkingMemorySession::start(goal) / .commit() / .abandon()`.

### 5.8 Extending `rule_inducer` beyond symbolic algebra

Anti-unification generalizes cleanly beyond expression graphs.

- **Triple patterns:** `(subject_pattern, predicate, object_pattern)` with variables. Anti-unifying `(cat, is_a, mammal)` and `(dog, is_a, mammal)` yields `(?X, is_a, mammal)`.
- **Causal patterns:** `(cause_pattern, mechanism, effect_pattern)` with variables. Mechanism substitution allowed when two mechanisms are close in encoder space (encoder-defined mechanism families, e.g., "absorbs" ≈ "captures").
- Pipeline mirrors the symbolic rule inducer: cluster by structural similarity → anti-unify within clusters → self-test against original items → eval-gate against held-out validation set → promote only if non-regressive.
- **Where induced rules live.** `fact_inference.rs::rules()` stops being a hardcoded `Vec<CompositeRule>` and reads from a new `induced_rules` table. The two biology rules become bootstrap rules (seeded on first run, `source=seed`) and get superseded naturally as real rules are induced from ingested knowledge.
- Ablation: `INDUCED_RULES ∈ {on, seed_only, off}` — turn off to confirm induced rules are actually contributing.

### 5.9 Goal-directed reasoning

Existing `goal_setter.rs` only weights curriculum. Rename it `curriculum_weights.rs` (narrower function). Introduce new `goals.rs` module for real goal-directed reasoning.

**Data types:**
- `Goal { id, description, target_state, parent_goal_id, status, created_at, deadline }`
- `Plan { goal_id, steps: Vec<Step>, current_step_idx, failures }`
- `Step { operator, preconditions, expected_postcondition, status }`

**Means-ends analysis.** For each goal, the planner computes the gap between current state and target state, then searches for operators (induced rules, symbolic transforms, queries, `query_oracle`) whose postconditions reduce that gap. Classic STRIPS-style, operators pulled from the induced rule library + symbolic transform library + a controlled `query_oracle` operator.

**Replanning.** When a step fails:
1. Try alternative operators for the same step.
2. If none, backtrack to the nearest choice point.
3. If exhausted, mark the goal `failed_need_new_abstraction`. This is surfaced to `LearningDirector` as a signal — the director decides whether to spawn a curriculum task (not the planner, to avoid runaway task generation).

**LLM role, explicit.** The LLM is one operator (`query_oracle`) among many. It is not the planner. It may be consulted to generate candidate decompositions when the planner is stuck, but those suggestions must be validated by the planner's own precondition/postcondition checks before execution.

**Budget.**
- Depth limit: 5 levels before invoking `query_oracle`. Configurable.
- Oracle budget per top-level goal: 3 calls max by default. `ORACLE_AVAILABILITY=budgeted` is the default runtime mode; `ORACLE_AVAILABILITY=always` is for development and benchmarks only.

**Binding to working memory.** Goal-directed reasoning runs inside a WM session. Every step's inputs/outputs are activated items. The goal itself is activated throughout (prevents goal-neglect).

**Ablation:** `GOAL_PLANNER ∈ {means_ends, oracle_only, off}`.

---

## 6. Phase 3 — Metacognition (weeks 9-12)

The system moves from "tracks *that* it fails" to "tracks *why* it fails."

### 6.1 Structured reasoning traces

Replaces `ReflectionEngine::episodes_to_trace()` (the stub).

**Design: `sare-runtime/src/traces.rs`.**

```
Trace {
  episode_id,
  goal_id,
  steps: Vec<TraceStep>,
  working_memory_snapshots: Vec<WMSnapshot>,  // at each step boundary
  final_outcome: Outcome,  // correct | incorrect | abandoned | unattributable
}

TraceStep {
  step_idx,
  operator,                    // rule_id | transform_id | oracle_call | retrieval
  inputs: Vec<ItemId>,
  bindings_used: Vec<(Role, ItemId)>,
  output: ItemRef,
  confidence_at_step: f32,     // calibrated
  alternatives_considered: Vec<(OperatorId, f32)>,
  alternative_chosen_rank: u32,
  duration_us: u64,
}
```

Persisted via new migration `v015_traces.sql`: `traces`, `trace_steps`, `wm_snapshots` tables. Indexed by `(goal_id, outcome)` for the access pattern "all failed traces for goal X."

**Sampling:** 100% during Phase 3 development (needed to train the attribution module), drop to 10% for sub-goals once attribution logic stabilizes. Full fidelity always kept for items flagged unstable by the self-model.

**Storage management:** traces partitioned by month in separate DB files; old partitions moved to cold storage. A `traces_decimated` summary table periodically rolls up traces into statistical summaries. Full traces retained for 60 days; summaries kept forever.

### 6.2 Failure attribution

When an answer is wrong, replay the trace against the known-correct answer and identify the divergence step.

- **Oracle-grounded divergence.** For tasks with a known correct answer (held-out eval, curriculum problems with gold solutions, oracle-validated facts), the correct trace is derived by executing the known solution chain, or by prompting the LLM for a minimal step-by-step correct solution.
- **Divergence detection.** Walk both traces step-by-step. First step where `(operator, output)` diverges between actual and correct is the blame step. Subsequent steps are marked downstream consequences (not re-blamed).
- **When correct trace isn't available** (open-ended tasks), trace is marked `outcome=unattributable`. It contributes to calibration but not to blame. We explicitly do **not** use LLM self-attribution on unattributable traces — that's the exact circularity guarded against in §5.3.

**Blame categories:**
- If the blame step used an **induced rule** that produced the wrong output → `induced_rule_failures` row is added. Rules with failure rate above threshold are demoted from `TransferVerified` back to `EvalVerified` or further.
- If the blame step was a **retrieval** that returned the wrong item → retrieval key + encoder checkpoint is logged. Systematic retrieval failures indicate encoder drift or index staleness.
- If the blame step was an **oracle call** → logged for teacher-calibration monitoring (same machinery as §5.3).
- If the blame step had **correct operator but wrong bindings** → WM binding source is logged.

Persisted via `failure_attributions(trace_id, blame_step_idx, blame_category, blamed_item, recorded_at)`.

### 6.3 Self-model upgrade

`SelfModelEngine::build_snapshot()` currently reports aggregate metrics. Extend to consume failure attributions:

- `unreliable_rules: Vec<(rule_id, failure_rate, domain)>`
- `retrieval_failure_clusters: Vec<(query_pattern, count)>` — groups of similar queries that keep missing
- `binding_error_hotspots: Vec<(role, count)>` — roles the planner gets wrong often
- `oracle_disagreement_rate: f32` — how often the oracle disagrees with its own prior answers

These feed into `LearningDirector`:
- High unreliable-rule count in a domain → curriculum weight boost for `WeaknessRepair` in that domain.
- Retrieval failure clusters → trigger re-training of the relevant encoder with those queries as hard negatives.
- Oracle disagreement → flag for teacher recalibration.

### 6.4 The full metacognitive loop

```
task arrives
  → plan with goal stack (§5.9)
  → execute with WM session (§5.7), collect trace (§6.1)
  → outcome determined
  → if wrong: attribute blame (§6.2)
  → update self-model (§6.3)
  → self-model shifts LearningDirector weights (§4.2 calibration + §6.3 signals)
  → curriculum spawns tasks targeting the attributed weakness
  → retraining data (hard negatives, rule failures) flows into §5.3 replay buffer
  → next training cycle fixes the representation underlying the failure
```

Ablation: `METACOGNITION ∈ {full, blame_only, off}`.

---

## 7. Evaluation

### 7.1 AGI-direction benchmark suite

New crate **`sare-eval`**. Five benchmark families; held-out test sets blocked from the training pipeline.

**1. Novel-problem transfer.** ~30 problems per domain where the domain itself is novel (train on algebra+logic+arithmetic, test on modular arithmetic with no training exposure). Success = solve rate using only induced rules and learned abstractions, with `query_oracle` disabled. Prevents the "LLM does the reasoning" escape hatch. **Curated in-house.**

**2. Few-shot rule acquisition.** Present 1-2 examples of a novel rule. Measure whether `RuleInducer` induces it, promotes it through the eval gate, and applies it correctly on 10 held-out instances. Reports induction-rate, precision on held-out, latency from example to promoted rule. **Curated in-house.**

**3. Causal intervention.** Problems phrased as interventions (`if we blocked mechanism M, what happens to effect E?`) rather than observations. Requires distinguishing `P(E|M)` from `P(E|do(M))`. **Adapted from public benchmarks (e.g., CLadder)** plus in-house extensions.

**4. Calibration.** Reliability diagrams per `(domain, item_kind)` slice. For each confidence decile, plot stated vs empirical accuracy. Target: Expected Calibration Error (ECE) under 0.05 across all slices. Directly tests §4.2. **Uses public calibration methodology.**

**5. Working-memory coherence.** Multi-step reasoning problems where step N must use bindings established in steps 1-3. Success = correct answer *and* trace shows the bindings were actually retrieved from WM (not re-derived or oracle-prompted). Directly tests §5.7. **Curated in-house.**

Benchmark v1 ships with small counts (30 problems per family) and grows quarterly. Small-and-good beats large-and-noisy. Benchmark curation is full-time work for one team member during Phase 1-2.

### 7.2 Ablation infrastructure

Every major mechanism has an env-var switch, wired through a single `AblationConfig` struct read at startup.

```
LATENT_MEMORY_MODE={neural|keyword|off}
INDUCED_RULES={on|seed_only|off}
WORKING_MEMORY={persistent|snapshot|off}
GOAL_PLANNER={means_ends|oracle_only|off}
METACOGNITION={full|blame_only|off}
CALIBRATION={isotonic|raw}
ENCODER_FAMILY_ALIGNMENT={on|off}
ORACLE_AVAILABILITY={always|budgeted|off}
EXTRACTOR={llm_structured|regex_fallback}
```

- **Nightly ablation matrix.** CI runs the benchmark suite across a sampled grid of ablation configs. Reports deltas vs full-system baseline.
- **Load-bearing test.** A mechanism is load-bearing if turning it off measurably hurts a benchmark by more than 1.5σ of run-to-run noise. Mechanisms that aren't load-bearing after 3 months get deleted, not celebrated.
- **`ORACLE_AVAILABILITY=off` is the AGI honesty test.** If every benchmark collapses when the LLM is disconnected, we haven't built AGI scaffolding — we've built an LLM frontend. Some collapse is expected and acceptable; total collapse is the system telling us the truth.

### 7.3 Continuous-learning eval

Beyond static snapshots: **learning-rate regression.** Freeze a benchmark. Run the system repeatedly over a 4-week window (matching the Phase 2 training cadence). Track whether performance monotonically improves, plateaus, or degrades.

Humans don't monotonically improve on fixed tasks (they also forget). Some regression is biological, not a bug. But unexpected catastrophic forgetting (+20% week 2, back to baseline week 4) is a red flag for training instability.

Cadence: weekly during normal development, daily during critical phases (e.g., encoder checkpoint promotion).

### 7.4 Dashboard

Extend existing `dashboard/` with:
- Reliability diagrams (ECE per slice)
- Benchmark timeline charts (one per benchmark family)
- Ablation delta heatmap (features × benchmarks, colored by impact)
- **Oracle-availability gap chart** — the single most important view. Performance with `ORACLE=always` vs with `ORACLE=off`, over time. Gap narrowing = system internalizing what it used to outsource. Gap fixed = oracle-dependent, not learning. This is the public-facing "is this AGI or theater" metric.

---

## 8. Risks and mitigations

### 8.1 Circularity in self-distillation
LLM teaches encoder, encoder clusters facts, clusters bias which pairs get labeled, LLM priors reinforce.

**Mitigations:** teacher calibration set (§5.3), held-out benchmarks the training pipeline can't see (§7.1), `ORACLE=off` gap tracking (§7.4).

**Residual risk:** some inherited LLM bias is unavoidable. Honest position: measure it, don't pretend it's absent.

### 8.2 Per-family data sparsity
Textual has mountains of data from ingestion. Procedural has only as many examples as episodes solved. Training 384-dim encoders on sparse data overfits.

**Mitigations:** warm-start procedural and causal encoders from textual initialization, then family-specific fine-tune. Gate encoder promotion on data volume (N=500 textual, 200 causal, 100 procedural initially). If a family stays too sparse after 8 weeks, merge it into the textual encoder as a conditioned variant.

### 8.3 Working-memory session boundaries
Sessions that are too large contaminate across unrelated tasks. Sessions that are too small reset before anything useful accumulates.

**Mitigation:** default session = one top-level goal's lifetime, explicit API (`start/commit/abandon`). Cross-session persistence only via the compressed summary. Auto-detection of related incoming tasks deferred to Phase 3.

### 8.4 Planner regressing to LLM-wrapper
Under pressure, it's tempting to call `query_oracle` at every step "just to unstick."

**Mitigations:** oracle budget 3 calls per top-level goal, hard cap. Every oracle call logged with trace + blame attribution. `ORACLE=budgeted` is default; `ORACLE=always` is dev/benchmark-only. If the system can solve a task with 0 oracle calls after training on N similar tasks, that's progress. If it can't, the failure is surfaced loudly.

### 8.5 Trace volume
100% sampling during Phase 3 dev could produce gigabytes of SQLite data.

**Mitigations:** monthly partitioning; aggressive indexes on `(goal_id, outcome)` and `(blame_step, rule_id)`; `traces_decimated` summary table; full retention 60 days, summaries forever.

### 8.6 Benchmark curation cost
Hand-crafted novel-problem and WM-coherence benchmarks are labor-intensive. If rushed, they become noise and the entire evaluation strategy collapses.

**Mitigations:** one team member full-time on benchmark curation during Phase 1-2. Small-and-good (30 problems per family) beats large-and-noisy. Public baselines ship in release v1; in-house benchmarks ship in Phase 2.

### 8.7 The unseen
Every large cognitive-architecture project encounters at least one failure mode unpredictable from the design. Reserve ~2 weeks of Phase 3 as unallocated buffer for emergent issues. Don't pre-spend it.

---

## 9. Success criteria

The upgrade is successful if, at end of Phase 3:

- **Calibration:** ECE under 0.05 on Calibration benchmark across all `(domain, item_kind)` slices.
- **Transfer:** Novel-Problem Transfer benchmark solve rate ≥ 30% with `ORACLE=off` (baseline pre-upgrade is near 0% because there are no usable cross-domain abstractions today).
- **Few-shot induction:** Few-Shot Rule Acquisition induction rate ≥ 50% with precision ≥ 80% on held-out applications.
- **Working-memory coherence:** WM Coherence benchmark ≥ 60%, with trace verification that bindings were actually retrieved from WM (not re-derived or oracle-prompted).
- **Oracle gap narrowing:** `ORACLE=always` vs `ORACLE=off` gap on the full benchmark suite narrows by ≥ 20% between Phase 2 end and Phase 3 end.
- **Load-bearing components:** every major new mechanism (`LATENT_MEMORY_MODE=neural`, `INDUCED_RULES=on`, `WORKING_MEMORY=persistent`, `GOAL_PLANNER=means_ends`, `METACOGNITION=full`) shows measurable negative delta (>1.5σ) on at least one benchmark when ablated off.

Failure on any of these is a signal to investigate, not a signal to declare victory on what's left.

---

## 10. Deferred / out of scope

- **Learned meta-policy.** Learning the `LearningDirector` weights themselves (package C from brainstorming). Depends on Phase 1 foundations landing cleanly; revisit after Phase 3.
- **Multi-modal learning.** Vision, audio, robotics. Significant additional infrastructure; out of scope.
- **Typed role structs** for working-memory bindings. String-keyed HashMap is good enough for now; typed migration is a future refactor if it becomes valuable.
- **Procedural↔causal alignment module.** Only build when there's evidence it's needed.
- **Long-running daemon auto-session-reuse.** Explicit session boundaries for now; auto-detection can follow.

---

## 11. Migration sequencing

SQLite migrations are additive and land in phase order:

- **Phase 1:** `v014_oracle_requests.sql` (oracle request tracking), `v014_calibration_bins.sql` (calibration), `v014_validation_outcomes.sql`, `v014_working_memory_sessions.sql`.
- **Phase 2:** `v015_encoder_checkpoints.sql`, `v015_induced_rules.sql` (replaces hardcoded composite rules via `source` field).
- **Phase 3:** `v016_traces.sql`, `v016_trace_steps.sql`, `v016_wm_snapshots.sql`, `v016_failure_attributions.sql`, `v016_traces_decimated.sql`.

No existing tables are altered destructively. Rollback is by reverting the migration and the code that reads the new tables.
