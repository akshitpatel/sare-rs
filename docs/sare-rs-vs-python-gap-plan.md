# sare-rs vs sare (Python) — Gap Analysis & Upgrade Plan

## Context

Python `sare` (at `/Users/akshitpatel/sare/python/sare`) is a mature, continuously-running symbolic AGI with ~130+ modules, 278+ API endpoints, hippocampal consolidation, LLM-driven transform synthesis, book/Wikipedia/web ingestion, EWC-lite forgetting protection, HTM predictors, developmental curriculum, and a 24/7 `learn_daemon.py` loop.

Rust `sare-rs` (at `/Users/akshitpatel/sare-rs`) is the performance-oriented port. It has the *symbolic skeleton* — 6 crates (`sare-core`, `sare-memory`, `sare-runtime`, `sare-ingest`, `sare-api`, `sare-cli`), ~22k LOC, a SQLite memory backend, `Orchestrator`/`SolveLoop`/`EvolverEngine`, a Global Workspace, Homeostasis, Synthesizer, Reflection, Analogy, CausalLink store, and an Axum API. But it is **finite-cycle**, **LLM-only for rule synthesis**, **text-only ingest**, and has **no neural guidance, no vector recall, no sleep-mode consolidation, no affective drive loop, no developmental curriculum, no unlimited-data pipeline.**

The question: *will sare-rs truly learn or just memorize, and what must we add to get Python-level sophistication at Rust-level speed?*

**Short answer:** sare-rs today learns (it already mines rules from traces, promotes `ConceptRule`s, tracks analogies, and expands its transform library via LLM). But without the missing modules below it will **plateau**: it cannot (a) recall by meaning, (b) consolidate during idle time, (c) absorb new modalities, (d) protect old knowledge from overwrite, or (e) ingest continuously. The goal of this plan is to close those five gaps so the Rust system is as sophisticated as Python, 10–50× faster, and able to drink from an unbounded data firehose.

---

## Current Parity Scorecard

| Capability | Python | sare-rs | Gap |
|---|---|---|---|
| Graph + transforms + BeamSearch/MCTS | ✅ | ✅ | — |
| Energy evaluator | ✅ | ✅ | — |
| ConceptRule induction + promotion | ✅ | ✅ (`repos/concept_formation.rs`) | — |
| LLM transform synthesis | ✅ | ✅ (`synthesizer.rs`, 199 LOC) | — |
| Reflection / trace mining | ✅ | ✅ (`reflection.rs`) | — |
| Global Workspace + attention bids | ✅ | ✅ (`global_workspace.rs`) | — |
| Homeostasis + dopamine | ✅ | ✅ (`homeostasis.rs`) | — |
| Domain discovery (cluster→name) | ✅ | ✅ (`domain_discovery.rs`) | — |
| Cross-domain analogy | ✅ | ✅ (`analogy.rs`) | — |
| Meta-planner phase FSM | ✅ | ✅ (`meta.rs`) | — |
| World model + causal links | ✅ | ✅ (`world_model.rs` repo + `world.rs`) | — |
| Theory of Mind | ✅ | ✅ (`social.rs`) | — |
| Curriculum (ZPD basics) | ✅ | 🟡 basic (`curriculum.rs`) | developmental stages, Leitner spaced-repetition |
| **Continuous autonomous daemon** | ✅ `learn_daemon.py` | ❌ finite `--cycles` CLI | **G1** |
| **Book/PDF/EPUB ingestion** | ✅ `book_ingester.py` | ❌ none | **G2** |
| **Wikipedia dump + web learner** | ✅ `wikipedia_dump_ingester.py`, `web_learner.py` | 🟡 basic fetcher only | **G3** |
| **Streaming / unlimited data pipeline** | ✅ `stream_bridge.py`, `AcquisitionMesh` | ❌ one-shot imports | **G4** |
| **Vector / semantic recall** | ✅ `unified_index.py`, `embeddings/` | ❌ pure symbolic | **G5** |
| **Neural heuristic guidance** | ✅ `heuristics/value_net_mlx`, `attention_beam.py` | ❌ no ML deps | **G6** |
| **HTM / creativity / dopamine neuro** | ✅ `neuro/` (7 files) | 🟡 dopamine only | **G7** |
| **Hippocampus / sleep-mode replay** | ✅ `hippocampus.py`, `dream_consolidator.py` | ❌ none | **G8** |
| **EWC-lite forgetting prevention** | ✅ `forgetting_prevention.py` | 🟡 forgetting curve row, no protection logic | **G9** |
| **Affective energy drives** | ✅ `energy/affective_energy.py` | ❌ none | **G10** |
| **Pattern abstractor (subgraph mining)** | ✅ `learning/pattern_abstractor.py` | 🟡 `TraceMiner` only | **G11** |
| **Developmental curriculum (infant→researcher)** | ✅ `curriculum/developmental.py` | ❌ none | **G12** |
| **Symbol grounding via toy physics** | ✅ `world/toy_physics.py` | 🟡 grounding registry only | **G13** |
| **Multimodal perception (NL→graph, image, table)** | ✅ `perception/` (8 files) | 🟡 `perception.rs` minimal | **G14** |
| **Autobiographical narrative** | ✅ | 🟡 repo row, no narrative generator | **G15** |
| **Goal setter + hierarchical solver** | ✅ | 🟡 meta-planner phase FSM only | **G16** |

Honest verdict: **sare-rs is ~60% feature-complete** against Python. It has the reasoning skeleton and persistence layer; it is missing the *ingestion firehose*, *neural policy*, *consolidation*, *drives*, *curriculum*, *vector recall*, and *continuous loop*.

---

## Will sare-rs Really Learn, Or Just Memorize?

**Today — learns (weakly):**
- Mines rules from successful traces (`ReflectionEngine`).
- Promotes rules with support thresholds into the transform registry.
- Synthesizes new transforms via LLM on stuck domains.
- Builds causal links in the world model and uses them to reorder search.
- Tracks strategy win-rates via `AlgorithmSelector`.

**Today — risk of memorization:**
- Energy weights are fixed; no online tuning.
- No vector recall — two semantically identical problems in different wording never match.
- No neural policy — `AttentionScorer` trait exists, zero trained scorers.
- No consolidation loop — every cycle re-uses the same flat episode store.
- No forgetting protection — new rules can silently overwrite well-established ones.
- Rule validation is LLM-oracle only (no self-verification via held-out synthetic tests).

Closing G5–G11 below flips sare-rs from "rule miner + LLM crutch" into "genuine lifelong learner".

---

## How sare-rs Can Drink Unlimited Data

The Python system currently ingests books/Wikipedia/web via ad-hoc scripts. A Rust-native, continuous, back-pressured pipeline will outperform it by an order of magnitude. Design (implemented via G2+G3+G4):

```
┌──────────────────────────────────────────────────────────────┐
│  sare-ingest-stream (new crate or module)                    │
│                                                              │
│  Sources (pluggable trait `DataSource`):                     │
│    • LocalFolderWatcher   (inotify/FSEvents)                 │
│    • PdfLoader            (pdf-extract or lopdf)             │
│    • EpubLoader           (epub crate)                       │
│    • WikipediaDump        (bz2 stream → SAX → articles)      │
│    • WebCrawler           (reqwest + robots.txt + domain    │
│                            allowlist, rate-limited)          │
│    • GithubRepoStream     (gitoxide, commit-level)           │
│    • HuggingFace Datasets (parquet via arrow2)               │
│    • CommonCrawl WARC     (warc crate, streaming)            │
│    • RSS / Atom feeds     (hourly refresh)                   │
│                                                              │
│  Each source → Chunker → Classifier → Curator → Queue        │
│                                                              │
│  Chunker: text windows, code AST, image tiles.               │
│  Classifier: maps chunk → domain + difficulty + trust tier.  │
│  Curator: dedup (SimHash), quarantine, ROI-score vs corpus.  │
│  Queue: SQLite `learning_task` rows (already exist).         │
│                                                              │
│  Back-pressure: sources pause when queue > N or disk > M.    │
└──────────────────────────────────────────────────────────────┘
```

With that plus G1 (always-on daemon), the system can ingest at the rate the daemon can consume — effectively unlimited.

---

## Recommended Plan (Phased)

### Phase A — Make It Never Stop (Foundational)
**G1. Continuous daemon** — promote `sare daemon` to the default long-running mode: `cycles = None` default, graceful SIGTERM, heartbeat JSON, restart-on-crash wrapper in `run.sh`. Port `learn_daemon.py` orchestration: every N cycles call `sleep_cycle()` (wire G8), every M cycles `evolver.run_cycle()`, every K cycles `reflection.batch_validate`. Emit `daemon_heartbeat.json` identical in schema to Python for dashboard parity.

**G4. Streaming ingestion pipeline** — new crate `sare-stream` with `DataSource` trait, `Chunker`, `Classifier`, `Curator`, back-pressure against `learning_task` queue depth. Integrates existing `sare-ingest` importers as one-shot sources; adds watcher/crawler/feed sources.

### Phase B — Feed Unlimited Data (Ingestion Modalities)
**G2. PDF/EPUB/TXT book ingestion** — `sare-ingest/src/book_ingest.rs`: pdf-extract + epub → chunks → fact extraction → `learning_task` rows + `world_model` facts. Mirror Python `book_ingester.py` chunking strategy.

**G3. Wikipedia dump + web learner** — streaming bz2 SAX parser for enwiki XML dumps; article → infobox facts → tasks. Add `web_learner.rs` that follows same rate-limited crawl policy as Python `web_learner.py`. Respect robots.txt.

### Phase C — Recall by Meaning (Vector Memory)
**G5. Vector / semantic recall** — add `fastembed-rs` (CPU ONNX MiniLM, zero-GPU) or `candle` with quantized BGE-small. Store embeddings in SQLite + `sqlite-vec` extension (cheap) or a dedicated HNSW via `hnsw_rs` crate. Wire into episode retrieval, schema matching, and analogy seeding. New module: `sare-memory/src/repos/vector.rs` + `sare-runtime/src/embeddings.rs`.

### Phase D — Neural Guidance (Learned Policy)
**G6. Neural heuristic** — `candle` (pure Rust, Apple Silicon Metal backend) small transformer/MLP trained online from `(graph_state, transform_taken, outcome)` tuples. Implements the existing `AttentionScorer` trait. Start with a 2-layer MLP over graph embedding; matches Python `value_net_mlx` semantics but faster. Training loop lives inside the daemon's consolidation phase (G8).

**G7. HTM predictor + creativity / symbol invention** — port `neuro/htm_predictor.py` (hierarchical temporal memory, pure logic — no ML deps needed, fits well in Rust), `neuro/creativity.py`, `neuro/symbol_creation.py`. HTM predicts next transform; improves beam ordering.

### Phase E — Sleep, Drives, Protect (Cognitive Depth)
**G8. Hippocampus + dream consolidator** — `sare-runtime/src/hippocampus.rs`: idle detector, sleep-mode replay of `episodes` table, surface latent causal edges via co-occurrence windows, feed discoveries into world model and forgetting-curve rows. Port Python `hippocampus.py` + `dream_consolidator.py` algorithms.

**G9. EWC-lite forgetting prevention** — upgrade existing `forgetting_curve` repo: track rule importance (observations × confidence × recency EMA); reject rule promotions that would overwrite high-importance existing rules unless evidence dominates. Port `learning/forgetting_prevention.py`.

**G10. Affective energy drives** — `sare-runtime/src/affective.rs`: novelty drive, competence drive, coherence drive. Already partially present via homeostasis; separate into drive modulators that feed priority into `MultiTaskScheduler`.

### Phase F — Closer to Human Cognition (Nice-to-Have)
**G11. Pattern abstractor** — frequent subgraph mining beyond single-trace `TraceMiner`; cross-episode subgraph patterns → candidate macros.
**G12. Developmental curriculum** — stage machine (infant/toddler/student/researcher), prerequisites, Leitner spaced-repetition on top of existing `CurriculumBroker`.
**G13. Toy physics grounding** — port `world/toy_physics.py` for symbol→world binding.
**G14. Multimodal perception** — NL→graph parser, table-to-graph, image-tile perceptor (optional, can reuse candle from G6).
**G15. Autobiographical narrative** — generator on top of existing autobiographical repo; uses LLM bridge.
**G16. Goal setter + hierarchical solver** — port Python `meta/goal_setter.py` + `meta/hierarchical_solver.py`; layer above `MetaPlanner`.

---

## Critical Files / Paths

**Rust (to create):**
- `crates/sare-stream/` (new crate: traits + sources + classifier + curator)
- `crates/sare-ingest/src/book_ingest.rs`
- `crates/sare-ingest/src/wikipedia_dump.rs`
- `crates/sare-ingest/src/web_learner.rs`
- `crates/sare-memory/src/repos/vector.rs`
- `crates/sare-runtime/src/embeddings.rs`
- `crates/sare-runtime/src/neural_heuristic.rs` (implements `AttentionScorer`)
- `crates/sare-runtime/src/htm_predictor.rs`
- `crates/sare-runtime/src/hippocampus.rs`
- `crates/sare-runtime/src/dream_consolidator.rs`
- `crates/sare-runtime/src/forgetting_prevention.rs`
- `crates/sare-runtime/src/affective.rs`
- `crates/sare-runtime/src/goal_setter.rs`
- `crates/sare-runtime/src/hierarchical_solver.rs`

**Rust (to modify):**
- `crates/sare-cli/src/main.rs` — `cmd_daemon` default to continuous, add `--heartbeat` flag (see line 431).
- `crates/sare-runtime/src/orchestrator.rs` — wire `sleep_cycle` (line 612) into actual hippocampus; add per-cycle event emission.
- `crates/sare-runtime/src/solver.rs` — plug neural `AttentionScorer` into `BeamSearch`.
- `crates/sare-runtime/src/curriculum.rs` — add developmental stage + Leitner.
- `crates/sare-runtime/src/synthesizer.rs` — add self-validation via held-out synthetic tests (not only LLM).
- `crates/sare-runtime/Cargo.toml` — add `candle-core`, `fastembed`, `pdf-extract`, `epub`, `quick-xml`, `hnsw_rs`, `sqlite-vec`.
- `run.sh` — add `./run.sh rs-daemon` that supervises sare-rs daemon.

**Python (reference, do not modify):**
- `/Users/akshitpatel/sare/python/sare/curiosity/experiment_runner.py` — solve loop target behavior.
- `/Users/akshitpatel/sare/python/sare/learning/forgetting_prevention.py` — EWC-lite algorithm reference.
- `/Users/akshitpatel/sare/python/sare/memory/hippocampus.py` — sleep-mode replay reference.
- `/Users/akshitpatel/sare/python/sare/learning/dream_consolidator.py` — dream consolidation reference.
- `/Users/akshitpatel/sare/python/sare/neuro/htm_predictor.py` — HTM algorithm reference.
- `/Users/akshitpatel/sare/python/sare/knowledge/book_ingester.py` — chunk strategy reference.
- `/Users/akshitpatel/sare/python/sare/learning/wikipedia_dump_ingester.py` — streaming parser reference.
- `/Users/akshitpatel/sare/python/sare/curriculum/developmental.py` — stage FSM + ZPD reference.
- `/Users/akshitpatel/sare/learn_daemon.py` — daemon orchestration reference.

---

## Verification

Per phase:

**Phase A (G1+G4):**
- `./run.sh rs-daemon` runs > 30 min without crashing; `data/sare-rs/daemon_heartbeat.json` updates every cycle.
- Feed 100 MB into `sources/inject/`; watch queue grow, pause at back-pressure threshold, drain as daemon consumes.

**Phase B (G2+G3):**
- Ingest a 300-page PDF book; confirm ≥1000 `learning_task` rows and fact extraction into `world_model`.
- Point at enwiki 10k-article sample; parity test: same extracted facts as Python within ±5 %.

**Phase C (G5):**
- Benchmark: query "commutativity" returns algebra/logic/sets rules across domains; top-5 recall@5 ≥ 0.8.

**Phase D (G6+G7):**
- Before/after: measure average BeamSearch depth needed to solve a held-out 50-problem suite. Neural scorer should cut depth ≥20 %.
- HTM next-transform prediction accuracy ≥ 0.4 on held-out traces.

**Phase E (G8+G9+G10):**
- Run 24 h; confirm sleep cycles fire; confirm ≥10 latent causal edges added in consolidation; confirm forgetting prevention blocks at least one bad-rule overwrite attempt in logs.

**Phase F (G11–G16):**
- Each gets a unit test + CLI subcommand mirroring the Python `/api/*` endpoint semantics; parity harness (`sare-cli parity`) extended to cover the new endpoints.

**End-to-end**: when all phases land, `sare-cli parity` against the 278-endpoint Python surface should hit ≥ 90 % case pass and the Rust daemon should sustain ≥ 10× Python's throughput (solves/minute) on the same hardware.
