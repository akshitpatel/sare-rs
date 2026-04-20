//! Importers — one-shot migrations from the current SARE JSON/JSONL files
//! into the `sare-memory` SQLite schema. Every importer is **idempotent**
//! (upsert-based) so re-runs are safe.

pub mod algorithm_selector_importer;
pub mod autobiographical_importer;
pub mod belief_updater;
pub mod book_ingest;
pub mod candidate_graph;
pub mod commonsense;
pub mod concept_graph;
pub mod corpus_manager;
pub mod episodes;
pub mod file_learning;
pub mod frontier;
pub mod github;
pub mod heldout_mutation;
pub mod import;
pub mod knowledge_graph;
pub mod python_learning;
pub mod quarantine;
pub mod web_learner;
pub mod wikipedia;
pub mod wikipedia_dump;
pub mod world_model;

pub use algorithm_selector_importer::import_algorithm_selector;
pub use autobiographical_importer::import_autobiographical;
pub use belief_updater::{
    confirm_belief, contradict_belief, decay_stale_beliefs, detect_contradictions,
    revision_from_surprise, BeliefUpdateDirection, BeliefUpdateResult, WorldModelDelta,
};
pub use book_ingest::{ingest_book, ingest_text as ingest_text_content};
pub use candidate_graph::{
    graph_payload, CandidateAnalogy, CandidateCausalClaim, CandidateConcept, CandidateExplanation,
    CandidateFact, CandidateGraph, CandidateInconsistency, CandidateProcedure, CandidateRelation,
    CandidateSemanticEquivalence, CandidateTask,
};
pub use commonsense::import_commonsense;
pub use concept_graph::import_concept_graph;
pub use corpus_manager::{CorpusConfig, CorpusManager, CorpusSliceResult, CorpusTier};
pub use episodes::import_episodes_jsonl;
pub use file_learning::{
    build_candidate_graph_from_file, import_learning_file, import_learning_folder,
};
pub use frontier::import_frontier;
pub use heldout_mutation::{evaluate_variants, variants_for, HeldoutReport};
pub use import::{ImportReport, SectionReport};
pub use knowledge_graph::import_knowledge_graph;
pub use python_learning::{copy_python_learning_bundle, import_python_learning_dir};
pub use quarantine::import_quarantine;
pub use web_learner::{fetch_and_ingest, WebFetchReport, WebLearnerConfig};
pub use wikipedia_dump::{ingest_wikipedia_dump, WikiIngestReport};
pub use world_model::import_world_model;
