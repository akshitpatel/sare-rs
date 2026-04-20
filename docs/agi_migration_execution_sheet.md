# AGI Migration Execution Sheet

This document turns the old-vs-new comparison into an execution plan anchored to the current Rust code.

## Working rules

- Treat `/Users/akshitpatel/sare/python/sare` as the behavior oracle.
- Treat `/Users/akshitpatel/sare-rs` as the implementation target.
- Do not port `brain.py` or `interface/web.py` 1:1. Port behaviors into the Rust crate boundaries that already exist.
- Sequence work so honesty improves first, then ingestion and memory, then world-model revision, then curriculum, then learned guidance.

## Priority legend

- `P0`: must exist before learning claims are trustworthy.
- `P1`: high-value accelerant after the core loop is honest and grounded.
- `P2`: useful, but not on the critical path to real learning.

## Workstreams

### 1. Truth gate and audit parity

- Old modules:
  - `/Users/akshitpatel/sare/python/sare/brain.py::learning_truth_gate`
  - `/Users/akshitpatel/sare/python/sare/brain.py::run_learning_audit`
  - `/Users/akshitpatel/sare/learn_daemon.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-api/src/routes.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-api/src/server.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. This is the anti-self-deception layer. Without it, the system can look busy without becoming more general.
- Change existing Rust functions:
  - `Orchestrator::learning_live`
  - `Orchestrator::learning_audit`
  - `Orchestrator::run_cycle`
- Add new Rust functions and types:
  - `struct TruthGateReport`
  - `fn learning_truth_gate(&self, db: &Db) -> Result<TruthGateReport>`
  - `fn repeated_expression_leak(&self, db: &Db) -> Result<Value>`
  - `fn verified_transfer_quality(&self, db: &Db) -> Result<Value>`
  - `fn grounded_learning_score(&self, db: &Db) -> Result<Value>`
  - `fn symbolic_dominance_score(&self, db: &Db) -> Result<Value>`
  - Add one API handler in `routes.rs` that returns the truth-gate payload used by the dashboard.
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/learning_truth_gate.rs`
  - Cases:
    - repeated exact-expression replay fails the truth gate
    - high solve rate without verified transfer wins fails the truth gate
    - grounded queue growth plus verified transfer passes the truth gate
    - `learning_live` exposes raw counters and verified counters separately
- Done means:
  - The UI can distinguish raw activity from verified learning.
  - Health labels stop reporting progress when the daemon is replaying trivial or duplicate expressions.
  - Overnight checks can trigger on explicit leak scores rather than heuristics in prompts.

### 2. Hippocampus, consolidation, and forgetting

- Old modules:
  - `/Users/akshitpatel/sare/python/sare/memory/hippocampus.py`
  - `learning/dream_consolidator.py`
  - `memory/forgetting_curve.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/hippocampus.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/consolidation.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/forgetting_curve.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. This is the difference between a task runner and a learner with replay, retention, and sleep-like restructuring.
- Change existing Rust functions:
  - `Hippocampus::tick`
  - `Hippocampus::run_sleep_cycle`
  - `Consolidator::run`
  - `Consolidator::rewrite_brittle_concepts`
  - `Consolidator::rewrite_brittle_beliefs`
  - `ForgettingCurveRepo::get_due_items`
  - `ForgettingCurveRepo::decay_all`
  - `Orchestrator::sleep_cycle`
- Add new Rust functions and types:
  - `fn select_replay_candidates(&self, db: &Db, limit: usize) -> Result<Vec<String>>`
  - `fn queue_due_reviews(&self, db: &Db, limit: usize) -> Result<usize>`
  - `fn cluster_failure_patterns(&self, db: &Db) -> Result<Value>`
  - `fn compress_success_clusters(&self, db: &Db) -> Result<usize>`
  - `fn repair_contradicted_beliefs(&self, db: &Db) -> Result<usize>`
  - `fn mark_review_outcome(&self, key: &str, success: bool, ts: f64) -> Result<()>`
  - `fn strengthen_after_recall(&self, key: &str, ts: f64) -> Result<()>`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/sleep_consolidation.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-memory/tests/forgetting_curve_review.rs`
  - Cases:
    - a sleep cycle enqueues due reviews instead of fresh symbolic duplicates
    - repeated failure clusters become replay targets and not immediate promotions
    - successful recall strengthens retention and pushes next review later
    - contradicted beliefs are rewritten or weakened during consolidation
- Done means:
  - Idle time creates review and consolidation work instead of formula replay.
  - The daemon reduces stale beliefs overnight.
  - Forgetting/review behavior is visible in telemetry and tied to episode outcomes.

### 3. Grounded ingestion and corpus growth

- Old modules:
  - `knowledge/book_ingester.py`
  - `learning/web_learner.py`
  - `wikipedia_dump_ingester.py`
  - `continuous_stream.py`
  - `stream_bridge.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/file_learning.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/book_ingest.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/web_learner.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/corpus_manager.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/wikipedia_dump.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. Without raw grounded data, the system starves and loops on symbolic self-play.
- Change existing Rust functions:
  - `import_learning_file`
  - `import_learning_folder`
  - `build_candidate_graph_from_file`
  - `extract_fact_candidates`
  - `extract_task_candidates`
  - `classify_domain`
  - `extract_facts`
  - `extract_tasks`
  - `fetch_and_ingest`
  - `fetch_and_ingest_async`
  - `CorpusManager::tick_background`
- Add new Rust functions and types:
  - `fn extract_causal_candidates(path: &Path, chunk: &str) -> Vec<CausalLink>`
  - `fn extract_procedure_candidates(chunk: &str, domain: &str) -> Vec<LearningTask>`
  - `fn extract_entity_relation_candidates(path: &Path, chunk: &str) -> Vec<Fact>`
  - `fn extract_counterexample_candidates(chunk: &str, domain: &str) -> Vec<LearningTask>`
  - `fn score_groundedness(chunk: &str, domain: &str) -> f64`
  - `fn choose_underrepresented_domains(&self, db: &Db) -> Result<Vec<String>>`
  - `fn queue_domain_balance_tasks(&self, db: &Db, domains: &[String]) -> Result<usize>`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/tests/grounded_ingestion.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-ingest/tests/corpus_balance.rs`
  - Cases:
    - encyclopedia-style text yields facts plus causal candidates
    - procedural text yields multi-step tasks instead of only facts
    - corpus manager boosts underrepresented grounded domains
    - HTML stripping preserves procedural content from a web page
- Done means:
  - Raw text produces facts, causal links, and procedural tasks in the DB.
  - Queue diversity improves without manual seeding.
  - Chemistry and physics stop dominating simply because they were easier to parse first.

### 4. Semantic memory and latent abstraction

- Old modules:
  - `memory/unified_index.py`
  - `learning/semantic_solver.py`
  - `heuristics/graph_embedding.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/embeddings.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/latent_memory.rs`
  - Proposed new repo file:
    - `/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/vector_memory.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. This is the main fix for wording brittleness and symbolic overfitting.
- Change existing Rust functions:
  - `EmbeddingsIndex::rebuild_from_memory`
  - `EmbeddingsIndex::query`
  - `EmbeddingsIndex::query_hybrid`
  - `EmbeddingsIndex::stats`
  - `LatentMemory::rebuild_from_memory`
  - `LatentMemory::query`
  - `LatentMemory::stats`
- Add new Rust functions and types:
  - `trait SemanticRetriever`
  - `struct VectorMemoryRepo`
  - `fn rebuild_dense_index_from_memory(&mut self, db: &Db, limit: usize) -> Result<usize>`
  - `fn query_cross_representation(&self, text: &str, top_k: usize) -> Vec<(String, f64)>`
  - `fn query_domain_transfer(&self, domain: &str, text: &str, top_k: usize) -> Vec<LatentPrototype>`
  - `fn prototype_health_report(&self) -> Value`
  - `fn persist_dense_centroid(&self, db: &Db, key: &str, vec: &[f32]) -> Result<()>`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/semantic_transfer.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-memory/tests/vector_memory.rs`
  - Cases:
    - paraphrases retrieve the same neighbors even when token overlap is low
    - symbolic and textual variants of one concept land in the same neighborhood
    - grounded prototypes outrank repeated trivial formulas when value is close
- Done means:
  - The learner can transfer across paraphrase, notation shift, and representation shift.
  - Memory retrieval is no longer dominated by lexical overlap.
  - The latent-memory panel reports prototype health and cross-domain coverage.

### 5. World-model structural revision

- Old modules:
  - `memory/world_model.py`
  - `memory/world_model_v3.py`
  - `memory/fact_ingester.py`
  - `causal_hierarchy.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/world_model.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/hypothesis_engine.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/world.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. This upgrades the learner from confidence bookkeeping to structural causal revision.
- Change existing Rust functions:
  - `WorldModelRepo::seed_beliefs_from_facts`
  - `WorldModelRepo::seed_beliefs_from_causal_links`
  - `WorldModelRepo::merge_compatible_beliefs`
  - `WorldModelRepo::report`
  - `HypothesisEngine::propose`
  - `WorldSimulator::observe_solve`
  - `WorldSimulator::observe_rule_promotion`
  - `WorldSimulator::hypothesis_if_surprised`
- Add new Rust functions and types:
  - `fn rewrite_belief_from_contradiction(&self, belief_id: i64) -> Result<bool>`
  - `fn promote_schema_from_cluster(&self, domain: &str) -> Result<usize>`
  - `fn causal_gap_report(&self, domain: &str) -> Result<Value>`
  - `fn propose_mechanism_rewrites(&self, db: &Db, domain: &str) -> Result<Vec<HypothesisProbe>>`
  - `fn observe_counterexample(&self, domain: &str, expression: &str, reason: &str) -> Result<()>`
  - `fn belief_mirroring_score(&self, domain: &str) -> Result<f64>`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-memory/tests/world_model_rewrite.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/hypothesis_revision.rs`
  - Cases:
    - weak mirrored beliefs are not auto-promoted from facts
    - contradiction evidence triggers a rewrite or split instead of a confidence nudge
    - repeated surprises create mechanism probes and not only more facts
- Done means:
  - World-model growth reflects new mechanisms and schema changes, not raw belief mirroring.
  - Contradictions produce structural edits.
  - The dashboard can report belief-mirroring score and causal-gap pressure.

### 6. Curriculum, policy, and task generation

- Old modules:
  - `/Users/akshitpatel/sare/python/sare/learning/curriculum_broker.py`
  - `/Users/akshitpatel/sare/python/sare/learning/learning_policy.py`
  - `general_curriculum.py`
  - `meta_curriculum.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/curriculum.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/learning_policy.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/task_generator.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs`
- Priority:
  - `P0`
- Expected AGI impact:
  - Very high. This is the path from queue-shaped scheduling to model-based learning.
- Change existing Rust functions:
  - `compute_lane_budgets`
  - `fill_from_sources_ranked`
  - `info_gain_score`
  - `LearningDirector::compute_policy`
  - `InternalTaskGenerator::generate_from_promotions`
  - `InternalTaskGenerator::tick_generation`
  - `InternalTaskGenerator::generate_from_semantic_memory`
  - `InternalTaskGenerator::generate_from_latent_memory`
  - `Orchestrator::run_task_queue_cycle_internal`
- Add new Rust functions and types:
  - `fn compute_information_value(task: &LearningTask, db: &Db) -> Result<f64>`
  - `fn explicit_frontier_budget(policy: &AutonomousQuotas) -> usize`
  - `fn symbolic_replay_penalty(task: &LearningTask, db: &Db) -> Result<f64>`
  - `fn generate_cross_representation_followups(&self, db: &Db, limit: usize) -> Result<usize>`
  - `fn generate_distribution_shift_probes(&self, db: &Db, limit: usize) -> Result<usize>`
  - `fn generate_world_model_repair_tasks(&self, db: &Db, limit: usize) -> Result<usize>`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/curriculum_info_gain.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/task_generation_transfer.rs`
  - Cases:
    - high-repeat symbolic tasks lose priority when transfer value is low
    - frontier becomes a bounded lane, not a global mode switch
    - promotion follow-ups require cross-representation or cross-domain evidence
    - task generation produces world-model repair probes when contradictions rise
- Done means:
  - The queue is driven by uncertainty reduction and repair value.
  - Symbolic replay no longer dominates just because it is easy to solve.
  - Transfer promotion requires stronger evidence than local transform overlap.

### 7. Learned guidance and strategy scorecards

- Old modules:
  - `heuristics/mlx_value_net.py`
  - `transform_policy.py`
  - `trainer.py`
  - `attention_beam.py`
  - `credit_assignment.py`
  - `strategy_scorecard.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/value_head.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/residual_mlp.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/working_attention.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/trainer.rs`
- Priority:
  - `P1`
- Expected AGI impact:
  - High. This improves search guidance and strategy choice, but only matters after the learner has grounded data and honest metrics.
- Change existing Rust functions:
  - `train_value_head`
  - `train_residual_mlp`
  - `train_working_attention_model`
  - `Trainer::sample_batch`
  - `Trainer::update_scores`
- Add new Rust functions and types:
  - `struct StrategyScorecard`
  - `fn update_strategy_scorecard(db: &Db) -> Result<()>`
  - `fn sample_diverse_batch(db: &Db, batch_size: usize) -> Result<Vec<Episode>>`
  - `fn train_on_transfer_failures(db: &Db) -> Result<Value>`
  - `fn predict_generalization_risk(features: &[f64]) -> f64`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/strategy_scorecard.rs`
  - Cases:
    - training batches preserve domain diversity
    - strategy scores degrade when a strategy solves only repeats
    - attention model improves retrieval for contradiction-heavy cases
- Done means:
  - Learned guidance is trained on diverse, honest signals rather than duplicated wins.
  - Strategy reporting prefers generalization, not raw solve count.

### 8. Global workspace and coordination

- Old modules:
  - `memory/global_workspace.py`
  - `attention_router.py`
  - `working_memory.py`
- Rust target files:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/global_workspace.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/working_memory.rs`
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/working_attention.rs`
- Priority:
  - `P1`
- Expected AGI impact:
  - Medium-high. Useful once the system already has stronger semantic memory and world-model pressure.
- Change existing Rust functions:
  - `WorkingAttentionModel::compose`
  - `WorkingAttentionModel::feature_vector`
  - Any workspace update loops in `global_workspace.rs` and `working_memory.rs`
- Add new Rust functions and types:
  - `fn inject_contradiction_focus(&mut self, domain: &str, key: &str)`
  - `fn inject_transfer_focus(&mut self, source_domain: &str, target_domain: &str)`
  - `fn workspace_pressure_report(&self) -> Value`
- Tests to add:
  - `/Users/akshitpatel/sare-rs/crates/sare-runtime/tests/global_workspace.rs`
  - Cases:
    - contradiction focus outranks stale symbolic context
    - transfer focus pulls semantically relevant memory into working set
- Done means:
  - Active cognition centers on contradictions, transfer, and repair pressure.
  - The working set stops being dominated by whatever was solved most recently.

## Execution order

1. Implement workstream 1 first so progress reporting becomes honest.
2. Implement workstreams 3 and 4 next so the system can ingest grounded data and retrieve it semantically.
3. Implement workstream 5 so world-model changes become structural instead of cosmetic.
4. Implement workstream 2 so sleep cycles consolidate and review instead of replaying trivial items.
5. Implement workstream 6 so curriculum and task generation are driven by information value.
6. Implement workstreams 7 and 8 after the above are stable.

## Modules to avoid porting directly

- `/Users/akshitpatel/sare/python/sare/brain.py`
- `/Users/akshitpatel/sare/python/sare/interface/web.py`

Those files should be mined for behavior and invariants, then decomposed into Rust runtime, API, and memory layers. Porting them as-is would import the old architecture debt into the new system.

## First implementation slice

If implementation starts immediately, use this slice:

1. `orchestrator.rs`
   - add `TruthGateReport`
   - add `learning_truth_gate`
   - wire it into `learning_live`, `learning_audit`, and `run_cycle`
2. `task_generator.rs`
   - add `symbolic_replay_penalty`
   - gate `generate_from_promotions` on cross-representation evidence
3. `curriculum.rs`
   - add explicit frontier budgeting
   - penalize repeat-expression churn in `info_gain_score`
4. `routes.rs`
   - expose truth-gate fields to the dashboard

That slice is the fastest way to stop misleading learning metrics before deeper memory and ingestion work lands.
