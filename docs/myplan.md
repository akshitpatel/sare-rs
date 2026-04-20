**AGI Roadmap**

This is the concrete path I’d take in `/Users/akshitpatel/sare-rs` if the goal is: move from a strong symbolic learner toward a more human-mind-like architecture.

**Phase 1: Honest Learning Core**
Goal: make the system’s learning loop truthful before making it bigger.

Files to change:
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/curriculum.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/task_generator.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/learning.rs](/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/learning.rs)

What to implement:
- Remove remaining frontier-mode specialness and turn frontier into a normal lane.
- Add transactional task-claiming so batch failures cannot strand queue items.
- Add cycle metrics for:
  - duplicate tasks avoided
  - hard tasks attempted
  - easy symbolic tasks attempted
  - transfer tasks attempted
  - real state changes caused
- Add queue-quality metrics so we can see whether the daemon is learning or just consuming safe tasks.

Definition of done:
- hard queues move
- stalled tasks auto-recover
- runtime telemetry distinguishes churn from learning

**Phase 2: Unified Ingestion Brain**
Goal: stop treating DB rows as the real learner.

Files to build/change:
- [/Users/akshitpatel/sare-rs/crates/sare-ingest/src/file_learning.rs](/Users/akshitpatel/sare-rs/crates/sare-ingest/src/file_learning.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-ingest/src/python_learning.rs](/Users/akshitpatel/sare-rs/crates/sare-ingest/src/python_learning.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-ingest/src/wikipedia_dump.rs](/Users/akshitpatel/sare-rs/crates/sare-ingest/src/wikipedia_dump.rs)
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/candidate_graph.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/claim_extractor.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/procedure_extractor.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/analogy_extractor.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/inconsistency_extractor.rs`

Add core types:
- `CandidateFact`
- `CandidateConcept`
- `CandidateRelation`
- `CandidateCausalClaim`
- `CandidateProcedure`
- `CandidateAnalogy`
- `CandidateInconsistency`
- `CandidateTask`

Pipeline:
- raw file
- parse by type
- emit candidate graph
- verification stage
- only then persist

Data sources to support first:
- `.txt`
- `.md`
- `.json`
- `.jsonl`
- `.csv`
- `.tsv`
- `.rs`
- `.py`
- wiki dump slices
- logs

Definition of done:
- every source enters through one path
- ingestion emits more than just expressions/tasks
- DB becomes memory, not the primary training interface

**Phase 3: Verification Layer**
Goal: make promotion depend on evidence, not frequency.

Files to build/change:
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/verifier.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/claim_tester.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/analogy_tester.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/procedure_tester.rs`
- [/Users/akshitpatel/sare-rs/crates/sare-ingest/src/heldout_mutation.rs](/Users/akshitpatel/sare-rs/crates/sare-ingest/src/heldout_mutation.rs)

Verification rules:
- fact: cross-source agreement or deterministic support
- procedure: solves held-out tasks
- concept: improves compression + survives transfer
- analogy: helps solve structurally related unseen task
- causal claim: predicts or explains outcomes better than baseline
- inconsistency: reproducible contradiction, not parser noise

Definition of done:
- nothing important gets promoted without passing a verifier
- verifier outputs are persisted and visible in dashboard/API

**Phase 4: Concept System Upgrade**
Goal: move from “named transform bundles” to abstractions.

Files to change:
- [/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/concept_formation.rs](/Users/akshitpatel/sare-rs/crates/sare-memory/src/repos/concept_formation.rs)
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/concept_engine.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/concept_split_merge.rs`

Add fields to concepts:
- `reuse_score`
- `heldout_score`
- `transfer_score`
- `compression_gain`
- `prediction_gain`
- `source_diversity`
- `representation_diversity`
- `parent_concepts`
- `child_concepts`

Add operations:
- `merge_similar_concepts`
- `split_overbroad_concepts`
- `downgrade_concept`
- `promote_concept`
- `mark_generalized`

Definition of done:
- concepts can evolve structurally
- overbroad concepts split
- redundant concepts merge
- state changes are caused by evidence

**Phase 5: World Model Becomes Central**
Goal: let the world model drive learning.

Files to change:
- [/Users/akshitpatel/sare-rs/crates/sare-ingest/src/belief_updater.rs](/Users/akshitpatel/sare-rs/crates/sare-ingest/src/belief_updater.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/world.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/world.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/curriculum.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/curriculum.rs)
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/hypothesis_engine.rs`

Add capabilities:
- belief confidence decay
- belief merge/split
- contradiction clustering
- uncertainty ranking
- hypothesis generation
- targeted probe creation

Curriculum should prioritize:
- beliefs with highest uncertainty
- contradictions with highest impact
- domains with strongest prediction error

Definition of done:
- next tasks are chosen because they reduce uncertainty, not just because queue rows exist

**Phase 6: Harder Transfer**
Goal: test understanding, not local pattern reuse.

Files to change:
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/task_generator.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/task_generator.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/orchestrator.rs)
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/transfer_engine.rs`

Replace local transfer probes with:
- cross-source transfer
- cross-representation transfer
- cross-domain transfer
- semantic paraphrase transfer
- code-to-text and text-to-logic probes

Promotion requirements:
- same-domain held-out wins
- cross-source held-out wins
- cross-domain held-out wins
- no duplicate/replay clone success counted

Definition of done:
- a concept is only “generalized” if it survives materially different contexts

**Phase 7: Reduce Symbolic Bias**
Goal: stop the system from looking intelligent only on algebra/logic.

Files to build/change:
- New: `/Users/akshitpatel/sare-rs/crates/sare-ingest/src/text_semantics.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/semantic_tasks.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/explanation_tasks.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/causal_tasks.rs`

Add new task families:
- semantic equivalence
- explanation validity
- causal inference
- contradiction resolution from prose
- code understanding
- grounded reading tasks

Definition of done:
- queue composition is no longer dominated by math/logic
- evaluation includes grounded and semantic tasks

**Phase 8: Self-Model and Meta-Learning**
Goal: make the system learn how it learns.

Files to change:
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/self_model.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/self_model.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/learning_policy.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/learning_policy.rs)
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/meta_learner.rs`

Track:
- weak domains
- overfit domains
- deceptive concepts
- high-ROI sources
- transfer failures
- uncertainty reduction efficiency

Definition of done:
- the daemon can say not only “what I know,” but “what kind of learner I currently am”

**Phase 9: Human-Mind-Like Structural Additions**
Goal: make architecture more brain-like.

Modules to deepen:
- working memory
- episodic memory
- semantic memory
- procedural memory
- predictive world model
- self-model
- goal system
- forgetting system
- consolidation during sleep

Likely files:
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/consolidation.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/consolidation.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/homeostasis.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/homeostasis.rs)
- [/Users/akshitpatel/sare-rs/crates/sare-runtime/src/meta.rs](/Users/akshitpatel/sare-rs/crates/sare-runtime/src/meta.rs)
- new memory-subsystem files as needed

Definition of done:
- memory subsystems have distinct roles
- sleep/consolidation rewrites behavior, not just archives rows

**Phase 10: Non-Symbolic Layer**
Goal: add latent representations only after the loop is honest.

Do later:
- skip-gram or small embedding layer
- retrieval over latent similarity
- learned concept neighborhoods
- hybrid symbolic + latent reasoning

Do not do first.

Likely files:
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/embeddings.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/latent_memory.rs`
- New: `/Users/akshitpatel/sare-rs/crates/sare-runtime/src/hybrid_retrieval.rs`

Definition of done:
- latent retrieval improves transfer and prediction, not just search convenience

**Where to feed data**
Primary intake:
- [/Users/akshitpatel/sare-rs/sources/inject](/Users/akshitpatel/sare-rs/sources/inject)

Tiered corpora:
- [/Users/akshitpatel/sare-rs/data/python-learning](/Users/akshitpatel/sare-rs/data/python-learning)
- [/Users/akshitpatel/sare-rs/data/external_datasets](/Users/akshitpatel/sare-rs/data/external_datasets)
- wiki dump location already in repo data

Rule:
- all data should flow through ingestion
- DB should be memory output, not the primary input mechanism

**How much training**
Honest answer:
- no fixed amount gets you AGI
- right now architecture matters more than volume
- until Phases 2 through 6 are strong, more data mostly creates better memory, not deeper intelligence

Practical expectation:
- narrow learner improvement: hundreds of thousands to millions of verified tasks
- broader intelligence: depends much more on abstraction, transfer, world-model quality, and evaluation honesty than on raw count

**Blunt truth about the current system**
Claude likely helped create a lot of the right module boundaries. That’s not the problem.
The current issue is that the architecture is ahead of the actual cognition depth.

So the real path to AGI here is:

1. make learning honest  
2. make ingestion cognitive  
3. make concepts real abstractions  
4. make world-model revision central  
5. make transfer hard  
6. reduce symbolic bias  
7. then add latent representations

If you want, I can turn this next into a **90-day engineering plan by milestone**, or I can start implementing **Phase 2: unified ingestion brain** directly.