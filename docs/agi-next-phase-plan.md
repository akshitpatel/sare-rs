# AGI Next Phase Plan

## Goal
Move SARE-RS from "adaptive symbolic learner" toward a more brain-like learner by making the world model and hypothesis testing drive what it learns next.

## Current position
- Ingestion, verification, concept scoring, transfer pressure, self-model signals, and a lightweight semantic-memory layer now exist.
- The biggest remaining gap is not scaffolding; it is deeper cognition:
  - richer world-model revision
  - explicit hypothesis generation
  - stronger abstraction pressure
  - broader transfer evaluation
  - long-run runtime honesty at scale

## Phase order
1. World-model hypothesis engine
2. Stronger abstraction pressure
3. Harder transfer evaluation
4. Runtime scale / honesty
5. Richer learned latent layer

## Phase 1: World-model hypothesis engine

### Objective
Generate explicit hypotheses from contradictions, weak beliefs, and causal gaps, then turn them into targeted learning probes.

### Files
- `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/hypothesis_engine.rs`
- `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/task_generator.rs`
- `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs`
- `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/belief_updater.rs`
- `/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/world_model.rs`

### Deliverables
- Deterministic hypothesis proposals:
  - contradiction resolution
  - low-confidence belief repair
  - weak-causal-link probes
- Conversion of those hypotheses into `uncertainty_reduction` tasks
- Snapshot visibility of generated hypotheses

### Success criteria
- Surprise and contradiction no longer only log a delta; they produce explicit hypothesis probes
- Runtime can show which hypotheses were generated and why
- Uncertainty lane becomes more about testing beliefs than generic queue pressure

## Phase 2: Stronger abstraction pressure

### Objective
Push concepts beyond near-neighbor symbolic mutation.

### Deliverables
- alternate representation tasks
- paraphrase and grounded variants
- source-diverse generalization tests
- stronger downgrade path for brittle abstractions

## Phase 3: Harder transfer evaluation

### Objective
Make transfer wins count only when they survive meaningful shifts.

### Deliverables
- cross-source held-out checks
- cross-domain family checks
- semantic transfer vs symbolic transfer comparison
- duplicate/replay filtering in transfer accounting

## Phase 4: Runtime scale / honesty

### Objective
Make long-running learning honest and stable.

### Deliverables
- better queue pressure diagnostics
- stalled task recovery
- long-run daemon quality metrics
- larger frontier tests with honest throughput reporting

## Phase 5: Richer latent layer

### Objective
Replace the lightweight TF-IDF semantic layer with a stronger learned latent memory once the evaluation loop is trustworthy.

### Deliverables
- stronger semantic embeddings
- hybrid symbolic + latent retrieval
- semantic neighborhood pressure in policy and transfer

## Immediate implementation start
This pass starts Phase 1 by adding a deterministic hypothesis engine that generates world-model probes from:
- contradictions
- low-confidence beliefs
- weak causal links
