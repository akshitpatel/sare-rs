//! SARE persistent state — typed SQLite repositories.
//!
//! Replaces the JSON/JSONL sprawl under `data/memory/`. Open a single
//! [`Db`] handle and pass it to the specific repository you need.

pub mod repos;
pub mod runtime_state;
pub mod schema;

pub use repos::abstractions::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionRepo,
    AbstractionStatus, PredictionLedgerEntry, TransferDistance, TransferOpportunity,
};
pub use repos::concept_formation::{
    ConceptMergeSuggestion, ConceptRule, ConceptScore, ConceptSplitSuggestion, DomainConceptCount,
};
pub use repos::corpus_progress::{CorpusProgress, CorpusProgressRepo, CorpusROI};
pub use repos::episodes::Episode;
pub use repos::learned_transforms::{
    LearnedTransformRepo, LearnedTransformRow, NewLearnedTransform,
};
pub use repos::learning::{
    ArtifactRecord, ArtifactSummary, DomainLiveRateRow, FrontierTask, GroundedSummary,
    LearningTask, RescueRow, RetentionSummary, RunMarker, SnapshotArchiveReport, SnapshotRecord,
    SourceReuseRow, SourceTaskCount, StrategyOutcomeUpdate, StrategyScore, TaskQueueSummary,
    TaskResultUpdate, TransferEvent, TransferStats, TransferSuiteRow,
};
pub use repos::world_model::{Belief, CausalLink, Fact, WorldModelReport};
pub use repos::{ConceptFormationRepo, EpisodesRepo, LearningRepo, WorldModelRepo};
pub use runtime_state::{RuntimeHeartbeat, RuntimeRole, RuntimeStatus};
pub use schema::{
    default_db_path, migrations, Db, EpisodeRecord, SchemaVersion, CURRENT_SCHEMA_VERSION,
    FILE_TO_TABLE,
};
