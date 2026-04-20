# SARE-RS Full Port Orchestrator Plan (Revised)

This document maps out the specific execution path to bring `sare-rs` to true functional parity with SARE-HX. 

**Correction from previous iteration:** Re-evaluating the C++ baseline reveals that `sare-core` is *not* complete. While graph, transforms, and search are ported, the critical abstractions, causal logic, and plasticity primitives from the original C++ core are missing. Furthermore, a 1-to-1 port of all 110k lines of Python code violates the rewrite directive. We must prioritize canonical primitives and defer sprawling research scripts.

---

## 1. What We HAVE (Ported & Verified)

### Core Symbolic Substrate (`sare-core`)
- **Implemented:** Graph invariants, Energy evaluators, recursive Expression Parser.
- **Transforms:** 17+ core algebraic/logic rules.
- **Search:** BeamSearch and MCTS convergence parity handles identical identity proofs.

### Persistence & Boundaries (`sare-memory`, `sare-runtime`, `sare-api`)
- **Storage:** SQLite WAL schema handling episodes and JSON migration natively.
- **API/CLI:** Parity suites pass 104/104; solve endpoint live.
- **Orchestrator:** Durable queuing and deterministic heartbeat generation replacing file-locks.

---

## 2. What is MISSING (The Core vs. Bloat Split)

The remaining codebase is divided into **Must-Port Primitives** and **Deferred/Adapter Interfaces**.

### 2.1 The Missing C++ Core Primitives (Target: `sare-core`)
*These algorithms live in `sare/core/bindings/cpp` and form the foundation of SARE's reasoning memory, but have not reached Rust yet.*
- `abstraction/macro_builder.cpp` & `trace_miner.cpp`
- `reflection/causal_induction.cpp` & `reflection_engine.cpp`
- `causal/counterfactual.cpp` & `intervention.cpp`
- `plasticity/module_generator.cpp`
- `verification/verification.cpp`

### 2.2 The Missing Python Orchestration (Target: `sare-runtime`)
*These drive the "learning loops" but are bottlenecked by the missing core primitives above.*
- `learning/curriculum_broker.py` & `meta_curriculum.py`
- `curiosity/multi_task_scheduler.py`
- `cognition/reasoning_orchestrator.py`
- `concept/concept_graph.py` (wiring into `sare-memory`)

### 2.3 Deferred / Do Not Port (Target: Adapters)
*Per `architecture-map.md`, these volatile or heavy ML pathways should remain outside the Rust parity scope for now:*
- `execution/*` (sandboxed code runner)
- `neuro/*` (HTM predictors, experimental dopamine loops)
- `heuristics/mlx_value_net.py` (heavy ML inference logic)

---

## 3. Sequential Execution Plan to Parity

### Step 1: Finish `sare-core` (Abstraction & Rule Synthesis)
*We cannot build a self-improving orchestrator until the engine can synthesize rules natively.*
1. Build `sare-core::abstraction::trace_miner` to scan successful MCTS/BeamSearch traces.
2. Build `sare-core::abstraction::macro_builder` to collapse `A -> B -> C` into composite `Transforms`.
3. Add `sare-core::verification` so newly synthesized macros can be symbolically tested against identities before taking effect.

### Step 2: Finish `sare-core` (Causal & Reflection)
1. Port `causal/counterfactual.cpp` and `intervention.cpp` to enable graph mutation "what-if" branches.
2. Port `reflection_engine.cpp` allowing the core solver to back-propagate solve-failure energy penalties into strategy weights.

### Step 3: The Learning Broker & Task Allocation
*Target: `sare-runtime`*
1. Port `curiosity/multi_task_scheduler` to replace the linear queue execution.
2. Implement the `CurriculumBroker`, assigning CPU time slots between transfer-suite evaluation, known-weakness rescue, and raw acquisition.

### Step 4: Concept Graph Integration
*Target: `sare-memory` & `sare-runtime::cognition`*
1. Wire `sare-memory` to build and hold the `concept_graph` loaded from schema v001.
2. Port `cognition/reasoning_orchestrator` to loop over the concept nodes during problem retrieval.

### Step 5: Meta-Monitoring & Truth 
*Target: `sare-runtime::meta`*
1. Port `meta/bottleneck_analyzer` and `evolution_monitor`.
2. Ensure runtime tracking matches the Python daemon's overnight payload generations out to the `sare-api` layer.
