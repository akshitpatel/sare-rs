# SARE-HX Current Architecture Map

This document maps the **current** SARE-HX architecture as the source specification for the greenfield Rust rewrite in `sare-rs/`.

## Scope verified

- **Python application modules**: `228`
- **C/C++ core files**: `79`
- **Config files**: `7`
- **`data/memory` JSON/JSONL-like artifacts**: `101`

This map was built by checking the live repository structure and key runtime entry points, not only the existing docs.

## Current runtime surfaces

### 1. Daemon runtime

- **Entrypoint**: `learn_daemon.py`
- **Role**: sets `SARE_RUNTIME_ROLE=daemon`
- **Behavior**:
  - boots `sare.brain.Brain`
  - starts autonomous learning or finite batches
  - writes heartbeat/status into `data/memory/daemon_heartbeat.json`
  - writes run markers and PID files into `data/memory/*`
- **Rewrite implication**:
  - daemon lifecycle belongs in `sare-runtime`
  - heartbeat/run-marker state belongs in `sare-memory`
  - filesystem status files should become typed runtime state

### 2. Web/API runtime

- **Entrypoint**: `python -m sare.interface.web`
- **Role**: sets `SARE_RUNTIME_ROLE=web`
- **Behavior**:
  - serves HTTP via `http.server`
  - reads daemon PID/heartbeat files directly
  - reads persisted value-net stats from `data/memory/mlx_value_net_stats.json`
  - calls into `Brain.solve()` for solve requests
- **Rewrite implication**:
  - HTTP surface belongs in `sare-api`
  - file-based runtime inspection should become DB/API-backed state queries
  - web and daemon should stop sharing mutable state through JSON files

### 3. Brain orchestrator

- **Authoritative orchestrator**: `python/sare/brain.py`
- **Current role**:
  - central boot sequence
  - event bus wiring
  - module lifecycle and status tracking
  - learning loop coordination
  - state load/save orchestration
- **Observed layer order in boot sequence**:
  - core
  - memory
  - metacognition
  - knowledge
  - world model and reasoning
  - perception
  - language
  - social
  - learning
  - curriculum
  - embodiment/causal
- **Rewrite implication**:
  - `brain.py` should not be ported as one Rust monolith
  - its responsibilities should be split across `sare-runtime`, `sare-memory`, and `sare-api`
  - parity must include the current Python learning truth surfaces, especially:
    - `learning_truth_gate()`
    - `run_learning_audit()`
    - transfer ledger / suite reporting
    - acquisition + broker + reuse accounting
    - tracking snapshots / overnight delta reporting

### 4. Solver core

- **Python core**: `python/sare/engine.py`
- **C++ core**: `core/*` via `core/bindings/pybind_module.cpp`
- **Current split**:
  - Python reimplements graph/search/transform functionality for portability
  - C++ provides accelerated graph/search/reflection/memory primitives
- **Rewrite implication**:
  - replace both with one canonical Rust substrate in `sare-core`

## Primary architectural facts

### Core dependency centers

Most imported modules found in the live codebase:

- **`sare.engine`**: 42 imports
- **`sare.memory.world_model`**: 35 imports
- **`sare.interface.llm_bridge`**: 31 imports
- **`sare.sare_bindings`**: 15 imports
- **`sare.knowledge.commonsense`**: 15 imports

Top observed top-level dependency flows:

- **`(root) -> meta`**: 21
- **`(root) -> memory`**: 20
- **`interface -> meta`**: 17
- **`memory -> memory`**: 16
- **`interface -> memory`**: 14
- **`curiosity -> memory`**: 13
- **`(root) -> learning`**: 12
- **`interface -> learning`**: 11
- **`cognition -> memory`**: 10
- **`curiosity -> meta`**: 10

### Architectural interpretation

- **`engine.py` is still the symbolic center of gravity**
  Large parts of the Python stack depend on it directly.

- **`brain.py` is the orchestration center of gravity**
  Runtime policy, boot ordering, and subsystem ownership are concentrated there.

- **`web.py` is too operationally coupled**
  It directly reads files, imports runtime subsystems, and acts as both UI host and runtime control plane.

- **memory/state is cross-cutting rather than encapsulated**
  Persistent state is spread across many modules instead of being owned by one storage boundary.

## Subsystem inventory and Rust ownership

| Current family | Python files | Intended Rust ownership | Notes |
|---|---:|---|---|
| `(root)` | 5 | `sare-runtime`, `sare-core` | Contains `brain.py`, `engine.py`, top-level bindings shim |
| `agent` | 9 | `sare-runtime` | Multi-agent/social execution and memory |
| `benchmarks` | 5 | `sare-cli`, `sare-runtime` | Keep as parity/benchmark harnesses |
| `causal` | 6 | `sare-core`, `sare-runtime` | Counterfactual and causal reasoning split |
| `cognition` | 14 | `sare-runtime` | General solve orchestration and retrieval/planning glue |
| `concept` | 5 | `sare-memory`, `sare-runtime` | Concept graph and planning surfaces |
| `core` | 3 | `sare-runtime`, `sare-core` | Event bus and Python/C++ graph bridge |
| `curiosity` | 9 | `sare-runtime` | Experiment loop and curriculum-driving runtime logic |
| `curriculum` | 3 | `sare-runtime` | Developmental sequencing |
| `embeddings` | 1 | external/optional | Too small to anchor a crate; fold into heuristic layer if retained |
| `energy` | 1 | `sare-core` | Affective energy is runtime scoring policy |
| `execution` | 2 | external worker or `sare-runtime` | Code execution likely sandboxed |
| `heuristics` | 7 | `sare-core`, optional external worker | MLX/learned heuristics need a narrower boundary |
| `interface` | 9 | `sare-api`, `sare-cli` | Web, CLI, parser, LLM bridge surfaces |
| `knowledge` | 10 | `sare-ingest`, `sare-memory` | Ingestion and seed knowledge should not live in runtime |
| `language` | 3 | `sare-runtime`, optional worker | Grounding and grammar logic |
| `learning` | 25 | `sare-runtime` | Scheduling, policy, curriculum broker, training loops |
| `logger` | 2 | `sare-runtime` | Can fold into unified telemetry/logging crate later |
| `memory` | 27 | `sare-memory` | Largest persistence-heavy family |
| `meta` | 28 | `sare-runtime` | Self-modeling, monitoring, self-improvement control logic |
| `neuro` | 7 | optional worker, `sare-runtime` | Neuromodulation/creative helpers |
| `perception` | 8 | `sare-runtime`, `sare-ingest` | Parsing/grounding can split by online vs offline |
| `reasoning` | 2 | `sare-core` | Small reasoning primitives |
| `reflection` | 3 | `sare-core`, `sare-runtime` | Reflection engine logic spans both algorithm and orchestration |
| `sare_logging` | 2 | `sare-runtime` | Logging/solve traces |
| `search` | 5 | `sare-core` | Search guidance and hypothesis support |
| `social` | 3 | `sare-runtime` | Dialogue and theory of mind |
| `transfer` | 3 | `sare-runtime` | Transfer engine and synthesis |
| `transforms` | 8 | `sare-core` | Rewrite rules belong in the symbolic substrate |
| `world` | 11 | `sare-runtime`, `sare-memory` | Embodiment/world sim with persistent world state |

## Recommended Rust crate boundaries

### `sare-core`

Own the canonical symbolic substrate:

- graph and graph diff
- snapshots and subgraph matching
- energy models
- transforms and transform registries
- beam search / MCTS / search state
- verification
- reflection primitives
- causal/counterfactual algorithms that do not require runtime services

### `sare-memory`

Own all durable and queryable state:

- episodic memory
- strategy memory
- world model persistence
- concept graph persistence
- knowledge graph persistence
- working memory snapshots
- runtime status, heartbeat, run markers, and stats
- schema migrations and import/export

### `sare-runtime`

Own orchestration and long-lived service coordination:

- brain replacement
- daemon scheduler
- learning cycles
- curriculum and acquisition policy
- event bus
- social, agent, world, and embodiment coordination
- runtime-owned telemetry production

### `sare-api`

Own typed network interfaces:

- solve API
- inspect/debug APIs
- runtime status endpoints
- memory query endpoints
- dashboard-facing DTOs

### `sare-cli`

Own operational and research commands:

- daemon control
- benchmark runners
- replay/import/inspect commands
- local solve/testing CLI

### `sare-ingest`

Own migration and offline import:

- JSON and JSONL importers from current repo
- knowledge ingestion pipelines
- dataset loading and normalization
- benchmark fixture conversion

## Storage and state findings

### Config surfaces

Current `configs/` files:

- `abstractions.json`
- `acquisition_flags.json`
- `default.yaml`
- `engineering_checklist.json`
- `knowledge_seeds.json`
- `llm.json`

### Persistent state sprawl

Observed under `data/memory/`:

- **101** JSON/JSONL-like durable artifacts
- plus synthesized modules and code backup directories
- plus live PID / heartbeat files mixed into the same storage tree

Representative state categories already present:

- **runtime control**
  - `daemon.pid`
  - `daemon_heartbeat.json`
  - `daemon_run_marker.json`
  - `brain_state.json`

- **learning telemetry**
  - `learning_progress_report.json`
  - `learning_tracking_snapshot.json`
  - `learning_strategy_scorecard.json`
  - `autonomous_trainer_stats.json`
  - `curriculum_broker_stats.json`

- **knowledge/memory state**
  - `world_model_v2.json`
  - `knowledge_graph.json`
  - `concept_graph.json`
  - `memory_store.json`
  - `working_memory.json`
  - `identity.json`
  - `autobiographical.json.bak`

- **episode logs / append-only traces**
  - `episodes.jsonl`
  - `frontier.jsonl`
  - `learning_examples.jsonl`
  - `learning_quarantine.jsonl`
  - `plan_traces.jsonl`

### Storage hotspots in code

Highest filesystem/JSON coupling observed:

- **`python/sare/interface/web.py`**: 112 filesystem/JSON matches
- **`python/sare/meta/self_improver.py`**: 35
- **`python/sare/brain.py`**: 31
- **`python/sare/interface/llm_bridge.py`**: 27
- **`python/sare/learning/curriculum_broker.py`**: 26

### Rewrite implication

The Rust rewrite should treat the current JSON layer as an **import format**, not the target runtime architecture.

## High-risk rewrite zones

### 1. `brain.py`

- file size is extremely large and acts as a module registry plus runtime controller
- risk: re-porting the monolith instead of extracting service boundaries

### 2. `engine.py`

- large Python fallback core duplicates concepts from C++ bindings
- risk: preserving multiple cores instead of one canonical Rust core

### 3. `interface/web.py`

- large API/UI/control-plane module with direct filesystem coupling
- risk: baking operational shortcuts into the new API layer

### 4. Memory family

- `memory/` is the most persistence-heavy Python package
- risk: naively porting file models one-for-one into Rust structs without redesigning storage ownership

## Immediate rewrite order

### First modules to specify in Rust

- `sare-core::graph`
- `sare-core::energy`
- `sare-core::transforms`
- `sare-core::search`
- `sare-memory::schema`
- `sare-memory::runtime_state`
- `sare-runtime::orchestrator`
- `sare-api::solve`

### Modules to treat as adapters/importers first

- `knowledge/*`
- `interface/llm_bridge.py`
- `learning/llm_transform_synthesizer.py`
- MLX-specific heuristic modules
- code backup / synthesized module ecosystems

## Current Python inventory

### `(root)` — 5

- `__init__.py`
- `brain.py`
- `engine.py`
- `sare_bindings.py`
- `self_learner.py`

### `agent` — 9

- `agent/__init__.py`
- `agent/agent_memory.py`
- `agent/agent_society.py`
- `agent/domains/__init__.py`
- `agent/domains/task_scheduler_domain.py`
- `agent/multi_agent_arena.py`
- `agent/qa_pipeline.py`
- `agent/recursive_tom.py`
- `agent/red_team.py`

### `benchmarks` — 5

- `benchmarks/__init__.py`
- `benchmarks/agi_suite.py`
- `benchmarks/arc_runner.py`
- `benchmarks/hard_suite_runner.py`
- `benchmarks/novel_runner.py`

### `causal` — 6

- `causal/abductive_ranker.py`
- `causal/analogy_transfer.py`
- `causal/chain_detector.py`
- `causal/counterfactual_reasoner.py`
- `causal/induction.py`
- `causal/knowledge_base.py`

### `cognition` — 14

- `cognition/__init__.py`
- `cognition/core_knowledge.py`
- `cognition/fact_composer.py`
- `cognition/fact_inference.py`
- `cognition/fol_reasoner.py`
- `cognition/general_solver.py`
- `cognition/global_workspace.py`
- `cognition/hypothesis_maker.py`
- `cognition/novelty_detector.py`
- `cognition/predictive_engine.py`
- `cognition/reasoning_orchestrator.py`
- `cognition/schema_matcher.py`
- `cognition/self_verifier.py`
- `cognition/theory_builder.py`

### `concept` — 5

- `concept/__init__.py`
- `concept/concept_blender.py`
- `concept/concept_graph.py`
- `concept/environment.py`
- `concept/goal_planner.py`

### `core` — 3

- `core/__init__.py`
- `core/event_bus.py`
- `core/graph_bridge.py`

### `curiosity` — 9

- `curiosity/__init__.py`
- `curiosity/curriculum_expander.py`
- `curiosity/curriculum_generator.py`
- `curiosity/domain_problem_generator.py`
- `curiosity/experiment_runner.py`
- `curiosity/frontier_manager.py`
- `curiosity/multi_agent_learner.py`
- `curiosity/multi_task_scheduler.py`
- `curiosity/question_generator.py`

### `curriculum` — 3

- `curriculum/__init__.py`
- `curriculum/developmental.py`
- `curriculum/problem_generator.py`

### `embeddings` — 1

- `embeddings/__init__.py`

### `energy` — 1

- `energy/affective_energy.py`

### `execution` — 2

- `execution/__init__.py`
- `execution/code_executor.py`

### `experiments` — 1

- `experiments/__init__.py`

### `generated` — 1

- `generated/__init__.py`

### `heuristics` — 7

- `heuristics/__init__.py`
- `heuristics/graph_embedding.py`
- `heuristics/heuristic_model.py`
- `heuristics/mlx_value_net.py`
- `heuristics/trainer.py`
- `heuristics/trainer_bootstrap.py`
- `heuristics/transform_policy.py`

### `interface` — 9

- `interface/__init__.py`
- `interface/cli.py`
- `interface/dialogue_context.py`
- `interface/llm_bridge.py`
- `interface/llm_broker.py`
- `interface/nl_parser.py`
- `interface/nl_parser_v2.py`
- `interface/universal_parser.py`
- `interface/web.py`

### `knowledge` — 10

- `knowledge/__init__.py`
- `knowledge/book_ingester.py`
- `knowledge/chemistry_seed.py`
- `knowledge/commonsense.py`
- `knowledge/dataset_hub.py`
- `knowledge/external_datasets.py`
- `knowledge/knowledge_ingester.py`
- `knowledge/llm_knowledge_expander.py`
- `knowledge/problem_factory.py`
- `knowledge/static_knowledge.py`

### `language` — 3

- `language/__init__.py`
- `language/grounding.py`
- `language/internal_grammar.py`

### `learning` — 25

- `learning/__init__.py`
- `learning/abstraction_learning.py`
- `learning/acquisition.py`
- `learning/agent_negotiator.py`
- `learning/autonomous_trainer.py`
- `learning/composite_rule_learner.py`
- `learning/continuous_stream.py`
- `learning/credit_assignment.py`
- `learning/curriculum_broker.py`
- `learning/dream_consolidator.py`
- `learning/few_shot_adapter.py`
- `learning/forgetting_prevention.py`
- `learning/general_curriculum.py`
- `learning/learning_policy.py`
- `learning/llm_transform_synthesizer.py`
- `learning/meta_curriculum.py`
- `learning/pattern_abstractor.py`
- `learning/pattern_extractor.py`
- `learning/semantic_solver.py`
- `learning/strategy_scorecard.py`
- `learning/stream_bridge.py`
- `learning/teacher_protocol.py`
- `learning/web_learner.py`
- `learning/wikipedia_dump_ingester.py`
- `learning/wikipedia_ingester.py`

### `logger` — 2

- `logger/__init__.py`
- `logger/logger.py`

### `memory` — 27

- `memory/__init__.py`
- `memory/attention.py`
- `memory/attention_router.py`
- `memory/autobiographical.py`
- `memory/causal_hierarchy.py`
- `memory/concept_formation.py`
- `memory/concept_hierarchy.py`
- `memory/concept_rule.py`
- `memory/concept_seed_loader.py`
- `memory/concept_transfer.py`
- `memory/experiential_learner.py`
- `memory/fact_ingester.py`
- `memory/forgetting_curve.py`
- `memory/global_buffer.py`
- `memory/global_workspace.py`
- `memory/hippocampus.py`
- `memory/identity.py`
- `memory/knowledge_graph.py`
- `memory/knowledge_lookup.py`
- `memory/memory_manager.py`
- `memory/metacognition.py`
- `memory/program_synthesizer.py`
- `memory/unified_index.py`
- `memory/working_memory.py`
- `memory/world_model.py`
- `memory/world_model_v3.py`
- `memory/world_simulator.py`

### `meta` — 28

- `meta/__init__.py`
- `meta/active_questioner.py`
- `meta/algorithm_selector.py`
- `meta/architecture_designer.py`
- `meta/bottleneck_analyzer.py`
- `meta/conjecture_engine.py`
- `meta/evolution_monitor.py`
- `meta/evolver_chat.py`
- `meta/goal_setter.py`
- `meta/hierarchical_solver.py`
- `meta/homeostasis.py`
- `meta/inner_monologue.py`
- `meta/learning_monitor.py`
- `meta/learning_progress_report.py`
- `meta/llm_teacher.py`
- `meta/macro_registry.py`
- `meta/meta_learner.py`
- `meta/project_guide.py`
- `meta/proof_builder.py`
- `meta/robustness_hardener.py`
- `meta/self_improver.py`
- `meta/self_model.py`
- `meta/temporal_identity.py`
- `meta/transform_generator.py`
- `meta/transform_synthesizer.py`
- `meta/understanding_checker.py`
- `meta/weakness_detector.py`
- `meta/world_model_readable_report.py`

### `neuro` — 7

- `neuro/__init__.py`
- `neuro/algorithm_inventor.py`
- `neuro/creativity_engine.py`
- `neuro/dopamine.py`
- `neuro/htm_predictor.py`
- `neuro/neural_learner.py`
- `neuro/symbol_creator.py`

### `perception` — 8

- `perception/__init__.py`
- `perception/graph_builders.py`
- `perception/multimodal.py`
- `perception/neural_perception.py`
- `perception/nl_to_graph.py`
- `perception/perception_bridge.py`
- `perception/perception_engine.py`
- `perception/world_grounder.py`

### `reasoning` — 2

- `reasoning/__init__.py`
- `reasoning/counterfactual.py`

### `reflection` — 3

- `reflection/__init__.py`
- `reflection/py_reflection.py`
- `reflection/semantic_reflection.py`

### `sare_logging` — 2

- `sare_logging/__init__.py`
- `sare_logging/logger.py`

### `search` — 5

- `search/__init__.py`
- `search/astar_search.py`
- `search/attention_beam.py`
- `search/hypothesis_engine.py`
- `search/transform_predictor.py`

### `social` — 3

- `social/__init__.py`
- `social/dialogue_manager.py`
- `social/theory_of_mind.py`

### `transfer` — 3

- `transfer/__init__.py`
- `transfer/engine.py`
- `transfer/synthesizer.py`

### `transforms` — 8

- `transforms/__init__.py`
- `transforms/chemistry_transforms.py`
- `transforms/code_transforms.py`
- `transforms/fraction_transforms.py`
- `transforms/language_transforms.py`
- `transforms/logic_transforms.py`
- `transforms/physics_transforms.py`
- `transforms/transform_families.py`

### `world` — 11

- `world/__init__.py`
- `world/action_physics.py`
- `world/causal_rollout.py`
- `world/embodied_agent.py`
- `world/generative_world.py`
- `world/live_world.py`
- `world/physics_simulator.py`
- `world/predictive_loop.py`
- `world/sensory_bridge.py`
- `world/situation_model.py`
- `world/toy_physics.py`

## Current C++ inventory

### `abstraction` — 8

- `abstraction/abstraction_registry.cpp`
- `abstraction/abstraction_registry.hpp`
- `abstraction/compression_evaluator.cpp`
- `abstraction/compression_evaluator.hpp`
- `abstraction/macro_builder.cpp`
- `abstraction/macro_builder.hpp`
- `abstraction/trace_miner.cpp`
- `abstraction/trace_miner.hpp`

### `bindings` — 1

- `bindings/pybind_module.cpp`

### `causal` — 6

- `causal/counterfactual.cpp`
- `causal/counterfactual.hpp`
- `causal/hypothesis_ranker.cpp`
- `causal/hypothesis_ranker.hpp`
- `causal/intervention.cpp`
- `causal/intervention.hpp`

### `energy` — 14

- `energy/complexity_energy.cpp`
- `energy/complexity_energy.hpp`
- `energy/constraint_energy.cpp`
- `energy/constraint_energy.hpp`
- `energy/default_energy.cpp`
- `energy/default_energy.hpp`
- `energy/energy.hpp`
- `energy/energy_aggregator.cpp`
- `energy/resource_energy.cpp`
- `energy/resource_energy.hpp`
- `energy/syntax_energy.cpp`
- `energy/syntax_energy.hpp`
- `energy/test_energy.cpp`
- `energy/test_energy.hpp`

### `graph` — 10

- `graph/edge.hpp`
- `graph/graph.cpp`
- `graph/graph.hpp`
- `graph/graph_diff.cpp`
- `graph/graph_diff.hpp`
- `graph/graph_snapshot.cpp`
- `graph/graph_snapshot.hpp`
- `graph/node.hpp`
- `graph/subgraph_matcher.cpp`
- `graph/subgraph_matcher.hpp`

### `memory` — 6

- `memory/episodic_store.cpp`
- `memory/episodic_store.hpp`
- `memory/graph_signature.cpp`
- `memory/graph_signature.hpp`
- `memory/strategy_memory.cpp`
- `memory/strategy_memory.hpp`

### `plasticity` — 6

- `plasticity/module_generator.cpp`
- `plasticity/module_generator.hpp`
- `plasticity/pruning_manager.cpp`
- `plasticity/pruning_manager.hpp`
- `plasticity/sandbox_runner.cpp`
- `plasticity/sandbox_runner.hpp`

### `reflection` — 5

- `reflection/causal_induction.cpp`
- `reflection/causal_induction.hpp`
- `reflection/concept_registry.hpp`
- `reflection/reflection_engine.cpp`
- `reflection/reflection_engine.hpp`

### `search` — 7

- `search/beam_search.cpp`
- `search/beam_search.hpp`
- `search/budget_manager.hpp`
- `search/mcts.cpp`
- `search/mcts.hpp`
- `search/search_controller.hpp`
- `search/search_state.hpp`

### `transforms` — 14

- `transforms/algebra_transforms.cpp`
- `transforms/algebra_transforms.hpp`
- `transforms/ast_transforms.cpp`
- `transforms/ast_transforms.hpp`
- `transforms/default_transforms.cpp`
- `transforms/default_transforms.hpp`
- `transforms/generated_transforms.cpp`
- `transforms/generated_transforms.hpp`
- `transforms/logic_transforms.cpp`
- `transforms/logic_transforms.hpp`
- `transforms/optimization_transforms.cpp`
- `transforms/transform_base.hpp`
- `transforms/transform_registry.cpp`
- `transforms/transform_registry.hpp`

### `verification` — 2

- `verification/verification.cpp`
- `verification/verification.hpp`
