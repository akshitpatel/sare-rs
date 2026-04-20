# SARE-RS Human-Brain Parity Plan

## Goal
Turn the Rust port into a brain-like system with explicit loops for perception, attention, working memory, long-term memory, affect/motivation, executive control, consolidation, and metacognition, while matching the current Python runtime's learning and truth surfaces.

Python remains the behavior oracle until Rust reproduces the same runtime outputs, dashboards, and learning behavior.

## Brain Map
- `sare-core` = symbolic cortex: parsing, search, transforms, verification, causal reasoning.
- `sare-memory` = hippocampus and durable memory: episodes, tasks, world model, snapshots, transfer, retention.
- `sare-runtime` = thalamus / basal ganglia / brainstem: cycle orchestration, action selection, control, sleep, and feedback.
- `homeostasis` = hypothalamus-like drive regulation.
- `predictive_engine` = prediction and surprise tracking.
- `reflection` / `meta` = metacognition and self-improvement.
- `social` / `agent` = theory-of-mind and group action selection.
- `llm_bridge` = oracle access and hypothesis generation.

## What Must Exist
The Rust port should have a continuous cycle:
1. Perceive and ingest state.
2. Attend and prioritize what matters.
3. Solve and evaluate.
4. Learn from outcomes.
5. Reflect and extract rules.
6. Consolidate and sleep.
7. Snapshot truth and progress.
8. Repeat with updated policy, motivation, and memory.

## Priority Order

### 1. Brain Spine
Build one explicit cycle in `Orchestrator` that owns:
- boot
- run_cycle
- learn_cycle
- sleep_cycle
- truth_gate
- snapshot

The cycle should persist a single runtime story instead of letting each subsystem invent its own JSON.

### 2. Adaptive Learning
Finish curriculum and trainer adaptation so they use live state instead of fixed heuristics.
- Feed curriculum from live domain solve rates.
- Use replay and retention as first-class task sources.
- Track source and domain success with EMA or bandit-style scoring.
- Prioritize weak domains automatically.

### 3. Oracle Queue
Make the LLM path durable and shared.
- Keep one oracle queue per client.
- Make fire-and-forget calls actually enqueue work.
- Drive oracle requests from a background worker when a runtime is available.
- Persist oracle and rate-limit stats in memory.

### 4. Prediction and Surprise
Wire prediction into solving and motivation.
- Record predicted vs actual outcomes.
- Track surprise per domain.
- Publish surprise events onto the event bus.
- Let surprise modulate search and motivation.

### 5. Consolidation
Give the system a real sleep/consolidation phase.
- Persist homeostasis and dopamine state.
- Revisit recent successes and failures.
- Refresh retention tasks.
- Snapshot the consolidated state.

### 6. Higher Cognition
Deepen the human-like layers once the core loop is stable.
- Reflection and macro mining.
- Causal and counterfactual reasoning.
- Analogy transfer.
- Self-model and weakness analysis.
- Social / theory-of-mind reasoning.

### 7. Parity Surfaces
Keep the public surfaces aligned with Python.
- learning live
- learning audit
- dashboard
- truth gate
- overnight delta
- transfer ledger
- rescue stats
- curriculum view
- AGI / evolution summary

## Implementation Plan

### Phase A: Runtime Kernel
- Keep `Orchestrator` as the only high-level loop entry point.
- Make the daemon use the brain cycle instead of hand-managed side loops.
- Keep runtime status and snapshots consistent across CLI and API.

### Phase B: Durable Learning
- Add live domain rates to memory.
- Build a truth-gated curriculum from the stored queue and episode history.
- Add task replay and failure-driven task generation.
- Bootstrap Rust from Python `data/memory/` so adaptive priors, transfer history,
  and reusable learning artifacts are not lost during the port.
- Keep a Rust-local copy of the Python learning corpus so retraining and
  re-bootstrap runs do not depend on the Python workspace staying untouched.

### Phase C: Feedback Loops
- Update `SolveLoop` with predictive surprise tracking.
- Publish solve-complete and surprise events.
- Use surprise to bias search and drive curiosity.

### Phase D: LLM Routing
- Replace disposable oracle sends with a real shared queue.
- Allow the daemon to start the oracle worker when a Tokio runtime is present.

### Phase E: Public Surfaces
- Expose typed runtime truth and brain snapshot endpoints.
- Keep the existing dashboard payloads compatible with the new snapshot schema.

### Phase F: Consolidation and Self-Improvement
- Expand reflection, self-modeling, and transfer verification.
- Improve autobiographical memory and concept consolidation.
- Use validation and replay to promote durable rules.

## Acceptance Criteria
The Rust port is close enough to "human-brain-like" when:
- the daemon can run many cycles without manual intervention,
- live curriculum priorities respond to actual performance,
- surprise changes future scheduling,
- the oracle queue is real and shared,
- snapshots and truth-gate outputs stay stable,
- the API and CLI show the same learning story as the Python version,
- and the remaining differences are mostly depth, not missing control loops.

## Notes
- Keep Python as the behavior oracle until Rust matches the same runtime truth.
- Do not defer the control loops behind more search features.
- Prefer durable, typed state over ad hoc JSON blobs.
