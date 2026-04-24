//! Runtime orchestration — the "brain" of SARE-RS.
//!
//! Replaces `python/sare/brain.py` in stages. For now:
//! - [`Orchestrator`] keeps the lightweight role/status shim
//! - [`solver`] holds the boot → solve → persist loop (replaces the core
//!   `brain.py::run_batch()` hot path)
//! - [`llm_bridge`] is the OpenAI-compatible adapter (replaces
//!   `python/sare/interface/llm_bridge.py`)

pub mod acquisition;
pub mod affective;
pub mod agent;
pub mod algorithm_selector;
pub mod analogy;
pub mod arc_runner;
pub mod cognition;
pub mod consolidation;
pub mod curiosity;
pub mod curriculum;
pub mod developmental_curriculum;
pub mod domain_discovery;
pub mod embeddings;
pub mod eval_harness;
pub mod event_bus;
pub mod evolver;
pub mod fact_inference;
pub mod forgetting_prevention;
pub mod frontier_manager;
pub mod generalization;
pub mod global_workspace;
pub mod goal_setter;
pub mod hippocampus;
pub mod homeostasis;
pub mod htm_predictor;
pub mod hypothesis_engine;
pub mod latent_memory;
pub mod learned_registry;
pub mod learning;
pub mod learning_policy;
pub mod llm_bridge;
pub mod meta;
pub mod orchestrator;
pub mod perception;
pub mod predictive_engine;
pub mod reflection;
pub mod residual_mlp;
pub mod rule_inducer;
pub mod self_model;
pub mod social;
pub mod solver;
pub mod synthesizer;
pub mod task_generator;
pub mod text_hygiene;
pub mod trainer;
pub mod value_head;
pub mod verifier;
pub mod workers;
pub mod working_attention;
pub mod working_memory;
pub mod world;

pub use acquisition::{AcquisitionPlanner, AcquisitionSuggestion};
pub use affective::{AffectiveEnergy, AffectiveScore, CuriosityEvent};
pub use agent::{AgentProposal, AgentSociety};
pub use algorithm_selector::{AlgorithmSelector, SelectorConfig, Strategy, StrategyStats};
pub use analogy::{
    classify_role, AnalogyEngine, AnalogyState, HypothesisStatus, TransferHypothesis,
};
pub use arc_runner::{ArcProblem, ArcReport, ArcResult, ArcRunner};
pub use cognition::{CognitionContext, CognitionEngine, ConceptCluster};
pub use curiosity::MultiTaskScheduler;
pub use curriculum::{CurriculumBroker, CurriculumPlan, CurriculumTask};
pub use developmental_curriculum::{DevelopmentalCurriculum, DomainNode, LearnerStage};
pub use domain_discovery::{DiscoveredDomain, DomainDiscoverer};
pub use embeddings::EmbeddingsIndex;
pub use eval_harness::{
    AbstractionEvalItem, AbstractionEvalProblem, AbstractionEvalReport, AbstractionEvalRunner,
    DomainBreakdown, EvalItem, EvalProblem, EvalReport, EvalRunner, GroundedEvalItem,
    GroundedEvalProblem, GroundedEvalReport, GroundedEvalRunner, TransferEvalItem,
    TransferEvalProblem, TransferEvalReport, TransferEvalRunner, ABSTRACTION_SUITE_V1,
    GROUNDED_SUITE_V1, SUITE_V1, TRANSFER_SUITE_V1,
};
pub use event_bus::{get_event_bus, init_event_bus, publish, subscribe, EventBus};
pub use evolver::{EvolverCycleReport, EvolverEngine, EvolverState};
pub use forgetting_prevention::ForgettingPrevention;
pub use frontier_manager::FrontierManager;
pub use generalization::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionStatus,
    CognitiveSignal, CycleIntent, EffectKind, EffectProposal, GeneralizationEngine,
    PredictionLedgerEntry, ProposedAbstraction, SignalKind, TransferDistance, TransferOpportunity,
};
pub use global_workspace::{
    init_global_workspace, AttentionBid, GlobalWorkspace, WorkspaceMetrics,
};
pub use goal_setter::{Goal, GoalSetter, GoalStatus};
pub use hippocampus::{FailureCluster, Hippocampus, HippocampusState, SleepReport};
pub use homeostasis::{
    DopamineState, DopamineSystem, Drive, HomeostaticState, HomeostaticSystem, SearchModulation,
    Urgency,
};
pub use htm_predictor::{HtmPredictor, TransformPrediction};
pub use hypothesis_engine::{HypothesisEngine, HypothesisProbe, HypothesisProbeKind};
pub use latent_memory::{LatentMemory, LatentPrototype};
pub use learned_registry::{extend_with_learned, load_active_induced};
pub use learning_policy::{AutonomousQuotas, LearningDirector};
pub use llm_bridge::{ChatMessage, ChatRequest, ChatResponse, LlmClient, LlmConfig};
pub use meta::MetaEngine;
pub use meta::{
    DomainPhaseState, LearningPhase, MetaPlanner, MetaPolicyScore, PlannerAction, WeaknessSignal,
};
pub use orchestrator::{
    AutonomyConfig, BrainSnapshot, Orchestrator, OrchestratorConfig, PredictiveSnapshot,
    RuntimeTruthSnapshot, WorkspaceFocus,
};
pub use perception::{MultimodalPerception, PerceptGraph, PerceptNode};
pub use reflection::{
    ConceptRule, GraphDiff, MacroSuggestion, ReflectionEngine, ValidationCandidate,
    ValidationResult,
};
pub use residual_mlp::{train_residual_mlp, MlpTrainReport, MlpTrainerConfig, ResidualMlp};
pub use rule_inducer::{RuleInducer, RuleInducerConfig, RuleInducerReport};
pub use self_model::{DomainScore, SelfModelEngine, SelfModelSnapshot, SourceScore};
pub use social::{
    AgentBelief, AgentBeliefState, BdiAgent, FalseBeliefResult, SocialConsensus, SocialCoordinator,
};
pub use solver::{LearnCycleReport, LearnCycleStats, LearnItemReport, SolveItem, SolveLoop};
pub use synthesizer::{SynthesisStatus, SynthesizedTransformSpec, TransformSynthesizer};
pub use task_generator::InternalTaskGenerator;
pub use value_head::{
    extract_features, train_value_head, LinearValueHead, ValueHead, ValueHeadTrainReport,
    ValueHeadTrainerConfig, FEATURE_NAMES, MODEL_VERSION,
};
pub use verifier::{
    CandidateVerifier, VerificationBucket, VerificationDetails, VerificationReport,
    VerificationSummary,
};
pub use workers::{
    default_worker_states, worker_budget, worker_kinds, AcquisitionWorker, LearnerWorker,
    PlannerWorker, RetentionWorker, SynthesizerWorker, TransferWorker, WorkerBacklog,
    WorkerDecisionBudget, WorkerHealth, WorkerKind, WorkerProposal, WorkerRuntimeState,
    WorkerSignal, WorkerSignalKind, WorkerSnapshot, WorldModelWorker,
};
pub use working_attention::{
    train_working_attention_model, WorkingAttentionModel, WorkingAttentionTrainReport,
    WorkingAttentionTrainerConfig, WorkingMemoryAttentionScorer, WORKING_ATTENTION_FEATURE_NAMES,
};
pub use working_memory::{
    WorkingMemoryEngine, WorkingMemoryItem, WorkingMemoryKind, WorkingMemorySnapshot,
};
pub use world::{WorldSimulator, WorldState};
