# SARE-HX Rust Rewrite - Complete Implementation Plan
**Plan Author:** Cascade  
**Created:** April 18, 2026  
**Estimated Timeline:** 20-24 weeks  
**Goal:** Full parity with Python codebase (~50,000 lines, 67 modules, 200+ classes)

---

## Phase 0: Foundation & Infrastructure (Weeks 1-2)

### 0.1 Event Bus Implementation
**Priority:** CRITICAL  
**Python Reference:** `sare/core/event_bus.py` (72 lines)  
**Rust Target:** `sare-runtime/src/event_bus.rs`  
**Why First:** Unblocks all reactive wiring; CurriculumGenerator, GlobalWorkspace, and 15+ modules depend on this

**Implementation Details:**
```rust
pub struct EventBus {
    listeners: HashMap<String, Vec<Box<dyn Fn(&serde_json::Value) + Send + Sync>>>,
    lock: RwLock<()>,
}

impl EventBus {
    pub fn subscribe(&self, event: &str, handler: Box<dyn Fn(&Value) + Send + Sync>);
    pub fn publish(&self, event: &str, data: Value);
    pub fn unsubscribe(&self, event: &str, handler_id: u64);
}
```

**Tasks:**
- [ ] Implement thread-safe singleton EventBus
- [ ] Add sync publish with async handler support
- [ ] Create typed event wrappers for common events:
  - `surprise_high`: `{ avg_surprise: f64, domain: String, expression: String }`
  - `attention_bid`: `{ module: String, content: Value, urgency: f64, relevance: f64 }`
  - `solve_complete`: `{ domain: String, solved: bool, delta: f64, transforms: Vec<String> }`
  - `concept_formed`: `{ concept: String, examples: Vec<String> }`
  - `rule_promoted`: `{ rule: String, confidence: f64 }`
- [ ] Add error isolation (handler failures don't crash publisher)
- [ ] Write unit tests for thread safety

**Acceptance Criteria:**
- 1000 concurrent publish/subscribe operations without deadlock
- Handler exceptions logged but don't propagate
- Subscribers receive events within 1ms

---

### 0.2 Global Workspace (Baars Model)
**Priority:** CRITICAL  
**Python Reference:** `sare/cognition/global_workspace.py` (172 lines)  
**Rust Target:** `sare-runtime/src/global_workspace.rs`  
**Why Critical:** "Consciousness" mechanism - modules bid for global attention

**Implementation Details:**
```rust
#[derive(Debug, Clone)]
pub struct AttentionBid {
    pub module: String,
    pub content: serde_json::Value,
    pub urgency: f64,      // 0-1
    pub relevance: f64,    // 0-1
    pub timestamp: Instant,
}

impl AttentionBid {
    pub fn score(&self) -> f64 {
        let age = self.timestamp.elapsed().as_secs_f64();
        let decay = (1.0 - age / 30.0).max(0.1);
        (self.urgency * 0.6 + self.relevance * 0.4) * decay
    }
}

pub struct GlobalWorkspace {
    bids: Mutex<Vec<AttentionBid>>,
    listeners: Vec<Box<dyn Fn(&AttentionBid) + Send + Sync>>,
    broadcast_interval: Duration,
}
```

**Tasks:**
- [ ] Implement AttentionBid with decay scoring
- [ ] Create broadcast thread (5-second interval)
- [ ] Wire to EventBus for attention_bid and surprise_high events
- [ ] Add high-surprise auto-bidding (surprise > 2.0 → WorldModel bid)
- [ ] Implement winner broadcast to all listeners
- [ ] Add per-module bid deduplication (keep only latest per module)

**Acceptance Criteria:**
- Winner selected by highest score every 5 seconds
- Surprise events trigger automatic bids
- Listeners receive broadcast content
- Old bids decay properly

---

### 0.3 LLM Bridge Completion
**Priority:** HIGH  
**Python Reference:** `sare/interface/llm_bridge.py` (1,232 lines)  
**Rust Target:** `sare-runtime/src/llm_bridge.rs` (283 lines - extend existing)  
**Current Status:** 70% complete - OpenAI-compatible client done

**Missing Features:**
- Rate limit tracking (`record_rate_limit_hit`, `get_rate_limit_report`)
- LLM call stats persistence (`_flush_llm_stats`, `get_llm_stats`)
- Async oracle queue with batching (`OracleValidator`)
- Caller tracing for debugging

**Implementation:**
```rust
pub struct LlmStats {
    total_calls: AtomicU64,
    calls_by_role: DashMap<String, u64>,
    recent_calls: Arc<Mutex<VecDeque<LlmCallRecord>>>,
    stats_file: PathBuf,
}

pub struct RateLimitTracker {
    hits: DashMap<String, RateLimitEntry>,
    file: PathBuf,
}

pub struct OracleValidator {
    queue: Arc<Mutex<Vec<ValidationRequest>>>,
    batch_size: usize,
    flush_interval: Duration,
    thread: Option<JoinHandle<()>>,
}
```

**Tasks:**
- [ ] Implement LLM stats tracking with disk persistence
- [ ] Add rate limit tracking with retry-after support
- [ ] Create async OracleValidator with batching (batch size 8, interval 2s)
- [ ] Add caller tracing for debugging
- [ ] Implement stats aggregation across processes
- [ ] Write tests for rate limiting logic

**Acceptance Criteria:**
- Stats persist to disk within 10 seconds
- Rate limits tracked per model
- Oracle batches 8 requests within 2 seconds
- Caller information logged with each LLM call

---

## Phase 1: Core Cognitive Architecture (Weeks 3-6)

### 1.1 World Model Logic
**Priority:** CRITICAL  
**Python Reference:** `sare/memory/world_model.py` (3,439 lines)  
**Rust Target:** `sare-runtime/src/world_model.rs`  
**DB Schema:** Already exists in `sare-memory/src/repos/world_model.rs`

**Core Structures:**
```rust
#[derive(Debug, Clone)]
pub struct Schema {
    pub id: String,
    pub pattern: String,
    pub domain: String,
    pub structural_signature: Vec<String>,
    pub invariants: Vec<String>,
    pub confidence: f64,
    pub staleness: f64,
    pub last_activated: Option<Instant>,
}

#[derive(Debug, Clone)]
pub struct CausalLink {
    pub id: String,
    pub cause: String,
    pub effect: String,
    pub confidence: f64,
    pub staleness: f64,
    pub observations: u64,
}

#[derive(Debug, Clone)]
pub struct Fact {
    pub id: String,
    pub subject: String,
    pub relation: String,
    pub object: String,
    pub confidence: f64,
    pub source: String,
}
```

**Tasks:**
- [ ] Implement Schema activation/decay with confidence updates
- [ ] Add CausalLink Bayesian updates (confidence increases with observations)
- [ ] Implement staleness tracking (decay over time without activation)
- [ ] Create LLM hypothesis generation with 60-second cooldown
- [ ] Add surprise-driven updates (trigger on surprise_high events)
- [ ] Implement mental simulation (predict consequences of transforms)
- [ ] Add contradiction detection (fact consistency checking)
- [ ] Implement analogy generation from schemas
- [ ] Integrate with EventBus for event subscriptions

**LLM Integration:**
```rust
impl WorldModel {
    async fn generate_hypothesis(&mut self, surprise_event: &SurpriseEvent) -> Option<Hypothesis> {
        // 60-second cooldown to prevent LLM spam
        if self.last_llm_call.elapsed() < Duration::from_secs(60) {
            return None;
        }
        
        let prompt = format!(
            "Surprise detected in {} domain: {}\n\
             Generate a causal hypothesis explaining this unexpected result.",
            surprise_event.domain, surprise_event.expression
        );
        
        let response = self.llm_client.chat(prompt).await?;
        self.parse_hypothesis(&response)
    }
}
```

**Acceptance Criteria:**
- Schemas activate on matching problems and decay properly
- Causal links update confidence based on observations
- LLM generates ≤ 3 hypotheses per cycle (cooldown enforced)
- Mental simulation predicts transform consequences
- Contradictions detected between facts

---

### 1.2 Reflection Engine
**Priority:** CRITICAL  
**Python Reference:** `sare/reflection/py_reflection.py` (752 lines)  
**Rust Target:** `sare-runtime/src/reflection_engine.rs`  
**Why Critical:** Extracts rules from solve traces - the learning feedback loop

**Core Structures:**
```rust
#[derive(Debug, Clone)]
pub struct AbstractRule {
    pub name: String,
    pub domain: String,
    pub pattern_description: String,
    pub removed_node_types: Vec<String>,
    pub preserved_node_types: Vec<String>,
    pub operator_involved: String,
    pub confidence: f64,
    pub observations: u64,
}

pub struct ReflectionEngine {
    rule_buffer: Vec<AbstractRule>,
    oracle: OracleValidator,
    min_observations: usize,
    high_confidence_threshold: f64,
}
```

**Tasks:**
- [ ] Implement graph diff analysis (initial → final graph comparison)
- [ ] Add node removal/addition detection
- [ ] Create structural pattern extraction
- [ ] Implement rule generalization from specific instances
- [ ] Add OracleValidator integration with batching
- [ ] Implement rule confidence scoring
- [ ] Create rule promotion pipeline (reflection → induction → transform)
- [ ] Add observation counting for rules

**Graph Diff Algorithm:**
```rust
impl ReflectionEngine {
    fn extract_rule(&self, initial: &Graph, final: &Graph, transforms: &[String]) -> Option<AbstractRule> {
        let removed = self.find_removed_nodes(initial, final);
        let added = self.find_added_nodes(initial, final);
        let modified = self.find_modified_nodes(initial, final);
        
        // Extract pattern from changes
        let pattern = self.generalize_pattern(&removed, &added, &modified)?;
        
        AbstractRule {
            name: self.generate_rule_name(&pattern),
            pattern_description: pattern.description(),
            removed_node_types: removed.iter().map(|n| n.kind.clone()).collect(),
            preserved_node_types: self.find_preserved_nodes(initial, &removed),
            operator_involved: pattern.operator,
            confidence: 0.6,
            observations: 1,
        }
    }
}
```

**Acceptance Criteria:**
- Rules extracted from successful solve traces
- Oracle validates 8 rules per batch within 2 seconds
- Rules promoted after min_observations sightings
- High-confidence rules (≥0.75) bypass observation buffer

---

### 1.3 Predictive Loop / Sensorimotor System
**Priority:** HIGH  
**Python Reference:** `sare/world/predictive_loop.py` (512 lines)  
**Rust Target:** `sare-runtime/src/predictive_loop.rs`

**Core Structures:**
```rust
#[derive(Debug, Clone)]
pub struct WorldState {
    pub expression: String,
    pub domain: String,
    pub energy: f64,
    pub properties: HashMap<String, serde_json::Value>,
    pub step: usize,
    pub timestamp: Instant,
}

#[derive(Debug, Clone)]
pub struct Prediction {
    pub predicted_result: String,
    pub predicted_delta: f64,
    pub predicted_transform: String,
    pub confidence: f64,
    pub reasoning: String,
}

#[derive(Debug, Clone)]
pub struct PredictionError {
    pub predicted: WorldState,
    pub actual: WorldState,
    pub error_magnitude: f64,
    pub error_type: ErrorType,
}

pub struct PredictiveLoop {
    state_history: VecDeque<WorldState>,
    predictions: VecDeque<Prediction>,
    errors: VecDeque<PredictionError>,
    max_history: usize,
}
```

**Tasks:**
- [ ] Implement WorldState tracking with properties
- [ ] Create prediction engine (predict transform outcomes)
- [ ] Add action application (apply transform to state)
- [ ] Implement observation capture (actual result)
- [ ] Create prediction error calculation
- [ ] Add error-driven model updates
- [ ] Implement grounded learning from prediction errors
- [ ] Integrate with EventBus for state change events

**Sensorimotor Loop:**
```rust
impl PredictiveLoop {
    pub fn cycle(&mut self, state: WorldState, chosen_transform: &str) -> CycleResult {
        // 1. PREDICT
        let prediction = self.predict(&state, chosen_transform);
        
        // 2. ACT
        let actual_state = self.apply_transform(state, chosen_transform);
        
        // 3. OBSERVE
        let error = self.calculate_error(&prediction, &actual_state);
        
        // 4. UPDATE
        if error.error_magnitude > 0.1 {
            self.update_model(&error);
        }
        
        CycleResult { prediction, actual_state, error }
    }
}
```

**Acceptance Criteria:**
- Predictions made before each transform application
- Prediction errors calculated and tracked
- Model updates when error > threshold
- Grounded learning from prediction failures

---

### 1.4 Dopamine System
**Priority:** HIGH  
**Python Reference:** `sare/dopamine/dopamine_system.py` (~300 lines)  
**Rust Target:** `sare-runtime/src/dopamine.rs`

**Core Structures:**
```rust
#[derive(Debug, Clone)]
pub struct DopamineState {
    pub tonic_level: f64,      // Baseline 1.0
    pub phasic_signals: VecDeque<PhasicSignal>,
    pub homeostasis_target: f64,
    pub recent_rewards: VecDeque<f64>,
}

#[derive(Debug, Clone)]
pub struct PhasicSignal {
    pub timestamp: Instant,
    pub event_type: String,
    pub domain: String,
    pub rpe: f64,  // Reward prediction error
    pub tonic_at_signal: f64,
}

pub struct DopamineSystem {
    state: Mutex<DopamineState>,
    event_bus: Arc<EventBus>,
}
```

**Tasks:**
- [ ] Implement tonic level tracking (baseline dopamine)
- [ ] Add phasic signal generation on rewards
- [ ] Create reward prediction error (RPE) calculation
- [ ] Implement homeostasis regulation (maintain tonic ~1.0)
- [ ] Add event integration (subscribe to solve events)
- [ ] Create motivation modulation (high dopamine = exploration)
- [ ] Implement extinction detection (dopamine drop after expected reward fails)

**Dopamine Events:**
```rust
impl DopamineSystem {
    pub fn receive_reward(&mut self, event_type: &str, domain: &str, delta: f64) {
        let expected = self.predict_reward(domain);
        let rpe = delta - expected;  // Reward prediction error
        
        let signal = PhasicSignal {
            event_type: event_type.to_string(),
            domain: domain.to_string(),
            rpe,
            tonic_at_signal: self.state.tonic_level,
            timestamp: Instant::now(),
        };
        
        self.state.phasic_signals.push_back(signal);
        
        // Update tonic level toward homeostasis
        self.regulate_homeostasis();
        
        // Log: [Dopamine] solve_novel domain=factoring RPE=+0.63 tonic=1.00
        log::info!("[Dopamine] {} domain={} RPE={:+.2} tonic={:.2}", 
                   event_type, domain, rpe, self.state.tonic_level);
    }
}
```

**Acceptance Criteria:**
- Tonic level maintained around 1.0
- Phasic signals logged with RPE values
- Homeostasis regulation working
- Events: "solve_novel", "solve_known", "surprise", "extinction"

---

## Phase 2: Learning & Adaptation (Weeks 7-10)

### 2.1 Autonomous Trainer (Full Implementation)
**Priority:** CRITICAL  
**Python Reference:** `sare/learning/autonomous_trainer.py` (1,300 lines)  
**Rust Target:** Extend `sare-runtime/src/trainer.rs` (124 lines → 800+ lines)

**Missing Features:**
- Source balancing (round-robin with EMA weighting)
- Difficulty adaptation
- Broker integration for domain-weighted sampling
- Heldout verification tracking
- EMA bandit for source selection
- Policy-aware allocation
- Retention/grounded/transfer task generation

**Implementation:**
```rust
pub struct AutonomousTrainer {
    config: TrainerConfig,
    sources: Vec<ProblemSource>,
    ema_rates: DashMap<String, f64>,
    bandit: EmaBandit,
    policy: Arc<AdaptiveLearningPolicy>,
    history: Arc<Mutex<VecDeque<TrainingResult>>>,
    running: Arc<AtomicBool>,
}

pub struct ProblemSource {
    pub name: String,
    pub sampler: Box<dyn ProblemSampler>,
    pub ema_success_rate: AtomicF64,
    pub weight: AtomicF64,
}

impl AutonomousTrainer {
    pub fn sample_batch(&self, size: usize) -> Vec<TrainingProblem> {
        let allocations = self.bandit.allocate_batch(size, &self.ema_rates);
        
        // Sample from each source according to allocation
        let mut batch = Vec::new();
        for (source_name, count) in allocations {
            let source = self.get_source(&source_name);
            for _ in 0..count {
                if let Some(problem) = source.sample() {
                    batch.push(problem);
                }
            }
        }
        batch
    }
}
```

**Tasks:**
- [ ] Implement EMA bandit for source selection (softmax over success rates)
- [ ] Add difficulty adaptation based on recent solve rate
- [ ] Create heldout verification tracking (separate from training)
- [ ] Implement retention task generation (recent successes)
- [ ] Add grounded task generation (recent failures)
- [ ] Implement transfer suite task generation
- [ ] Create policy-aware allocation (use LearningPolicy for weights)
- [ ] Add source EMA tracking with decay
- [ ] Integrate with LearningPolicy for domain prioritization

**Acceptance Criteria:**
- Trainer samples from multiple sources with EMA weighting
- Difficulty adapts (increases if solve rate > 80%, decreases if < 40%)
- Heldout tasks tracked separately with verification
- Retention, grounded, transfer tasks auto-generated
- Policy influences source allocation

---

### 2.2 Learning Policy & Strategy Scorecard
**Priority:** HIGH  
**Python Reference:** `sare/learning/learning_policy.py` (~400 lines), `sare/learning/strategy_scorecard.py` (~300 lines)  
**Rust Target:** `sare-runtime/src/learning_policy.rs`, `sare-runtime/src/strategy_scorecard.rs`

**Implementation:**
```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyOutcome {
    pub source: String,
    pub domain: String,
    pub task_type: String,
    pub verification_level: String,
    pub heldout_variant: bool,
    pub transfer_probe: bool,
    pub solved: bool,
    pub delta: f64,
    pub timestamp: Instant,
}

pub struct LearningStrategyScorecard {
    outcomes: Vec<StrategyOutcome>,
    durable_gains: DashMap<(String, String), f64>,
    file_path: PathBuf,
}

pub struct AdaptiveLearningPolicy {
    scorecard: Arc<LearningStrategyScorecard>,
    stale_decay: f64,
    min_evidence: usize,
}

impl AdaptiveLearningPolicy {
    pub fn expected_gain(&self, source: &str, domain: &str) -> f64 {
        let recent = self.scorecard.recent_outcomes(source, domain, Duration::from_secs(3600));
        let base_rate = recent.iter().filter(|o| o.solved).count() as f64 / recent.len() as f64;
        
        // Apply stale decay to older evidence
        let decayed = self.apply_decay(&recent);
        
        // Weight by verification level
        let verified = decayed.iter()
            .filter(|o| o.verification_level == "verified")
            .count() as f64;
        
        base_rate * (1.0 + verified * 0.2)
    }
}
```

**Tasks:**
- [ ] Implement StrategyOutcome tracking with full metadata
- [ ] Create durable gain calculation (EMA with decay)
- [ ] Add best_strategies / lowest_strategies queries
- [ ] Implement stale-evidence decay (older outcomes discounted)
- [ ] Create policy-aware source allocation
- [ ] Add domain weight blending for curriculum
- [ ] Implement candidate rescoring in problem selection
- [ ] Add persistence to SQLite (not just JSON)

**Acceptance Criteria:**
- Scorecard tracks source/domain/task/outcome with full metadata
- Policy calculates expected gain per source-domain pair
- Stale evidence properly decayed
- Trainer uses policy for allocation
- Curriculum blends policy domain signals

---

### 2.3 LLM Transform Synthesizer
**Priority:** HIGH  
**Python Reference:** `sare/learning/llm_transform_synthesizer.py` (514 lines)  
**Rust Target:** `sare-runtime/src/llm_synthesizer.rs`

**Implementation:**
```rust
pub struct LlmTransformSynthesizer {
    llm_client: Arc<LlmClient>,
    synth_dir: PathBuf,
    validation_threshold: f64,
    min_validation_cases: usize,
}

impl LlmTransformSynthesizer {
    pub async fn synthesize(&self, domain: &str, stuck_exprs: &[String]) -> Result<SynthesizedTransform> {
        let prompt = self.build_prompt(domain, stuck_exprs);
        let response = self.llm_client.chat(prompt).await?;
        let code = self.extract_code(&response)?;
        
        // Validate: must improve at least 20% of test cases
        let validation = self.validate(&code, domain).await?;
        
        if validation.pass_rate >= self.validation_threshold {
            let transform = self.compile_transform(&code)?;
            self.persist(&transform)?;
            Ok(transform)
        } else {
            Err(SynthesisError::ValidationFailed(validation))
        }
    }
}
```

**Tasks:**
- [ ] Implement prompt template building with stuck problems
- [ ] Add LLM code generation with Transform trait structure
- [ ] Create code validation framework (AST parsing)
- [ ] Implement test case generation for validation
- [ ] Add inventiveness scoring (novelty * usefulness * generality)
- [ ] Create synthesized transform persistence
- [ ] Add auto-loading on system boot
- [ ] Implement validation threshold tuning

**Prompt Template Excerpt:**
```
You are writing a new Rust Transform for SARE-HX.

STUCK PROBLEMS:
{stuck_exprs}

Write a struct implementing the Transform trait:
- fn id(&self) -> &str
- fn family(&self) -> &str  
- fn match_graph(&self, graph: &Graph) -> Vec<MatchContext>
- fn apply(&self, graph: &Graph, context: &MatchContext) -> Result<TransformApplication, GraphError>

Return only valid Rust code.
```

**Acceptance Criteria:**
- Synthesizer triggers when N consecutive unsolved in domain
- Generated code compiles and implements Transform trait
- Validation requires ≥20% improvement on test cases
- Synthesized transforms auto-loaded on boot

---

### 2.4 Algorithm Inventor
**Priority:** MEDIUM-HIGH  
**Python Reference:** `sare/neuro/algorithm_inventor.py` (433 lines)  
**Rust Target:** `sare-runtime/src/algorithm_inventor.rs`

**Implementation:**
```rust
pub struct InventedAlgorithm {
    pub name: String,
    pub description: String,
    pub targets_pattern: String,  // e.g., "cyclic_rewrite", "local_minimum"
    pub domain: String,
    pub code_path: PathBuf,
    pub promoted: bool,
    pub validation_score: f64,
    pub times_selected: u64,
    pub avg_improvement: f64,
}

pub struct AlgorithmInventor {
    algorithms: Vec<InventedAlgorithm>,
    cooldowns: DashMap<String, Instant>,
    improvement_threshold: f64,  // 10%
    cooldown_seconds: u64,       // 1800
}

impl AlgorithmInventor {
    pub async fn invent(&mut self, failure_patterns: &[String], domain: &str) -> Result<InventedAlgorithm> {
        // Check cooldown
        let key = format!("{}:{}", domain, failure_patterns.join(","));
        if let Some(last) = self.cooldowns.get(&key) {
            if last.elapsed() < Duration::from_secs(self.cooldown_seconds) {
                return Err(InventionError::CooldownActive);
            }
        }
        
        // Generate new search algorithm via LLM
        let prompt = self.build_algorithm_prompt(failure_patterns, domain);
        let code = self.llm_client.chat(prompt).await?;
        
        // Validate: must beat BeamSearch by 10%+
        let validation = self.validate_against_baseline(&code, domain).await?;
        
        if validation.improvement >= self.improvement_threshold {
            let alg = self.save_algorithm(&code, failure_patterns, domain, &validation)?;
            self.cooldowns.insert(key, Instant::now());
            Ok(alg)
        } else {
            Err(InventionError::InsufficientImprovement)
        }
    }
}
```

**Tasks:**
- [ ] Implement failure pattern detection (cyclic_rewrite, local_minimum, etc.)
- [ ] Create LLM prompt for algorithm generation
- [ ] Add Searcher trait definition for invented algorithms
- [ ] Implement validation framework (vs BeamSearch baseline)
- [ ] Create invented algorithm registry
- [ ] Add cooldown management
- [ ] Implement algorithm selection at runtime
- [ ] Create safety sandbox for generated code

**Searcher Trait:**
```rust
pub trait Searcher {
    fn solve(&self, 
        graph: &Graph, 
        transforms: &[Arc<dyn Transform>],
        energy_fn: &EnergyEvaluator,
        beam_width: usize,
        budget_seconds: f64
    ) -> Result<SearchResult, SearchError>;
}
```

**Acceptance Criteria:**
- Detects failure patterns from recent history
- Generates new Searcher implementation via LLM
- Validates with ≥10% improvement over BeamSearch
- Cooldown prevents spam (30 min between inventions)
- Invented algorithms persist and are selectable

---

## Phase 3: Cross-Domain Intelligence (Weeks 11-14)

### 3.1 Analogy Transfer
**Priority:** HIGH  
**Python Reference:** `sare/causal/analogy_transfer.py` (791 lines)  
**Rust Target:** `sare-runtime/src/analogy_transfer.rs`

**Implementation:**
```rust
#[derive(Debug, Clone)]
pub struct StructuralSignature {
    pub role: String,  // "identity", "annihilation", "involution", etc.
    pub operator_arity: usize,
    pub constant_positions: Vec<usize>,
    pub structural_hash: String,
}

#[derive(Debug, Clone)]
pub struct TransferRule {
    pub source_domain: String,
    pub target_domain: String,
    pub rule_name: String,
    pub structural_role: String,
    pub confidence: f64,
}

pub struct AnalogyTransfer {
    analogy_map: HashMap<(String, String), Vec<String>>,  // (role, src_domain) → [dst_domains]
    signatures: DashMap<String, StructuralSignature>,
    transfer_records: Vec<TransferRecord>,
}

impl AnalogyTransfer {
    pub fn extract_signature(&self, transform: &dyn Transform) -> StructuralSignature {
        // Analyze transform pattern
        let role = self.classify_role(transform);
        StructuralSignature {
            role,
            operator_arity: self.detect_arity(transform),
            constant_positions: self.find_constant_slots(transform),
            structural_hash: self.compute_hash(transform),
        }
    }
    
    pub fn find_analogous_rules(&self, signature: &StructuralSignature) -> Vec<TransferRule> {
        let role = &signature.role;
        let mut rules = Vec::new();
        
        for ((rule_role, src_domain), dst_domains) in &self.analogy_map {
            if rule_role == role {
                for dst in dst_domains {
                    rules.push(TransferRule {
                        source_domain: src_domain.clone(),
                        target_domain: dst.clone(),
                        rule_name: format!("{}_to_{}", src_domain, dst),
                        structural_role: role.clone(),
                        confidence: 0.5,
                    });
                }
            }
        }
        rules
    }
}
```

**Predefined Analogy Map:**
```rust
lazy_static! {
    static ref ANALOGY_MAP: HashMap<(String, String), Vec<String>> = {
        let mut m = HashMap::new();
        // Arithmetic identity → Logic identity
        m.insert(("identity".to_string(), "arithmetic".to_string()), 
                 vec!["logic".to_string()]);
        // Logic annihilation → Set theory annihilation  
        m.insert(("annihilation".to_string(), "logic".to_string()),
                 vec!["sets".to_string()]);
        // etc.
        m
    };
}
```

**Tasks:**
- [ ] Implement StructuralSignature extraction from transforms
- [ ] Add role classification (identity, annihilation, involution, etc.)
- [ ] Create analogy map for domain mappings
- [ ] Implement transfer rule generation
- [ ] Add transfer verification on heldout problems
- [ ] Create transfer record tracking (success/failure)
- [ ] Implement domain normalization
- [ ] Add rule confidence updates from verification

**Acceptance Criteria:**
- Signatures extracted from all transforms
- Analogous rules found across domains
- Transfers verified before application
- Failed transfers don't re-attempt
- Confidence updates based on verification

---

### 3.2 Concept Transfer Engine
**Priority:** MEDIUM-HIGH  
**Python Reference:** `sare/memory/concept_transfer.py` (485 lines)  
**Rust Target:** `sare-runtime/src/concept_transfer.rs`

**Implementation:**
```rust
pub struct ConceptTransferEngine {
    domain_signal_map: HashMap<String, Vec<String>>,  // keyword → domains
    transfers: Vec<TransferAttempt>,
}

impl ConceptTransferEngine {
    pub fn infer_domain(&self, text: &str) -> Vec<String> {
        let mut domains = HashSet::new();
        for (keyword, domain_list) in &self.domain_signal_map {
            if text.to_lowercase().contains(keyword) {
                domains.extend(domain_list.clone());
            }
        }
        domains.into_iter().collect()
    }
    
    pub fn attempt_transfer(&mut self, problem: &Problem, failure_context: &FailureContext) -> Option<TransferAttempt> {
        let inferred = self.infer_domain(&problem.text);
        
        // Find similar successful solves in other domains
        for source_domain in inferred {
            if let Some(analogous_rule) = self.find_analogous_rule(&source_domain, &problem.domain) {
                let attempt = TransferAttempt {
                    source_domain,
                    target_domain: problem.domain.clone(),
                    rule: analogous_rule,
                    status: TransferStatus::Pending,
                };
                self.transfers.push(attempt.clone());
                return Some(attempt);
            }
        }
        None
    }
}
```

**Tasks:**
- [ ] Implement domain signal map (keywords → domains)
- [ ] Add domain inference from problem text
- [ ] Create meta-learning step filtering
- [ ] Implement transfer hypothesis generation
- [ ] Add transfer verification
- [ ] Create transfer record persistence
- [ ] Implement "cheating" prevention (filter meta-learning)

**Acceptance Criteria:**
- Domains inferred from problem text
- Transfer hypotheses generated for failures
- Verification on heldout set before acceptance
- Meta-learning steps filtered
- Records track success/failure

---

### 3.3 Transform Synthesizer (Domain-Specific)
**Priority:** HIGH  
**Python Reference:** `sare/transfer/synthesizer.py` (526 lines)  
**Rust Target:** `sare-runtime/src/transform_synthesizer.rs`

**Implementation:**
```rust
#[derive(Debug, Clone)]
pub struct TransformSkeleton {
    pub role: String,
    pub template: String,
    pub required_operators: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct DomainKnowledge {
    pub domain: String,
    pub operators: Vec<String>,
    pub identities: HashMap<String, String>,
    pub absorbing_elements: Vec<String>,
}

pub struct TransformSynthesizer {
    skeletons: Vec<TransformSkeleton>,
    domain_knowledge: HashMap<String, DomainKnowledge>,
    synthesized: Vec<SynthesizedTransform>,
}

impl TransformSynthesizer {
    pub fn synthesize_for_domain(&self, domain: &str) -> Vec<SynthesizedTransform> {
        let knowledge = self.domain_knowledge.get(domain)?;
        let mut transforms = Vec::new();
        
        for skeleton in &self.skeletons {
            // Check if domain has required operators
            if skeleton.required_operators.iter().all(|op| knowledge.operators.contains(op)) {
                let transform = self.instantiate_skeleton(skeleton, knowledge);
                transforms.push(transform);
            }
        }
        transforms
    }
    
    fn instantiate_skeleton(&self, skeleton: &TransformSkeleton, knowledge: &DomainKnowledge) -> SynthesizedTransform {
        // Replace template placeholders with domain-specific values
        let code = skeleton.template
            .replace("{IDENTITY}", &knowledge.identities.values().next().unwrap_or(&"0".to_string()))
            .replace("{OPERATOR}", &knowledge.operators[0]);
        
        SynthesizedTransform {
            id: format!("{}_{}", skeleton.role, knowledge.domain),
            code,
            domain: knowledge.domain.clone(),
            skeleton_role: skeleton.role.clone(),
        }
    }
}
```

**Skeletons:**
```rust
const IDENTITY_SKELETON: &str = r#"
struct {Name}Identity;
impl Transform for {Name}Identity {
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_identity_matches(graph, &["{OPERATOR}"], "{IDENTITY}", "identity")
    }
    // ...
}
"#;
```

**Tasks:**
- [ ] Define skeletons for each structural role
- [ ] Create domain operator knowledge base
- [ ] Implement skeleton instantiation
- [ ] Add runtime transform generation
- [ ] Create transform testing framework
- [ ] Implement promotion if tests pass
- [ ] Add persistence to database
- [ ] Handle older saved schemas on load

**Acceptance Criteria:**
- Skeletons defined for identity, annihilation, involution, self-inverse
- Domain knowledge loaded (static or from LLM)
- Transforms generated from skeletons
- Generated transforms tested before promotion
- Synthesized transforms persist to database

---

### 3.4 Causal Induction
**Priority:** HIGH  
**Python Reference:** `sare/reflection/causal_induction.py` (~1,500 lines)  
**Rust Target:** `sare-runtime/src/causal_induction.rs`

**Implementation:**
```rust
pub struct CausalInduction {
    pattern_miner: PatternMiner,
    rule_generator: RuleGenerator,
    validator: RuleValidator,
}

impl CausalInduction {
    pub fn induce_from_traces(&self, traces: &[SolveTrace]) -> Vec<InducedRule> {
        let patterns = self.pattern_miner.mine_patterns(traces);
        let mut rules = Vec::new();
        
        for pattern in patterns {
            if let Some(rule) = self.rule_generator.generate(&pattern) {
                let validation = self.validator.validate(&rule, traces);
                if validation.confidence > 0.6 {
                    rules.push(InducedRule {
                        pattern,
                        confidence: validation.confidence,
                        support: validation.support,
                    });
                }
            }
        }
        rules
    }
}
```

**Tasks:**
- [ ] Implement pattern mining from solve traces
- [ ] Add rule generation from patterns
- [ ] Create rule validation framework
- [ ] Implement confidence scoring
- [ ] Add rule promotion to TransformRegistry
- [ ] Create trace storage and querying

**Acceptance Criteria:**
- Patterns mined from successful traces
- Rules generated with confidence > 0.6
- Rules promoted after validation
- WorldModel schemas updated

---

## Phase 4: AGI Dimensions (Weeks 15-18)

### 4.1 Theory of Mind & Dialogue
**Priority:** MEDIUM  
**Python Reference:** `sare/social/theory_of_mind.py` (~400 lines), `sare/social/dialogue_manager.py` (~300 lines), `sare/agent/recursive_tom.py`  
**Rust Target:** Extend `sare-runtime/src/social.rs`, add `sare-runtime/src/dialogue.rs`

**Implementation:**
```rust
#[derive(Debug, Clone)]
pub struct AgentBeliefState {
    pub agent_id: String,
    pub believed_concepts: HashSet<String>,
    pub competence_estimates: HashMap<String, f64>,
    pub epistemic_trust: f64,
    pub higher_order_beliefs: HashMap<String, HashSet<String>>, // beliefs about others' beliefs
}

pub struct TheoryOfMindEngine {
    agents: DashMap<String, AgentBeliefState>,
    false_belief_scenarios: Vec<FalseBeliefScenario>,
}

impl TheoryOfMindEngine {
    pub fn update_from_observation(&mut self, agent_id: &str, action: &Action, outcome: &Outcome) {
        let mut agent = self.agents.get_mut(agent_id).unwrap();
        
        // Infer knowledge from successful action
        if outcome.success {
            agent.believed_concepts.insert(action.required_concept.clone());
        }
        
        // Update competence estimate
        let current = agent.competence_estimates.entry(action.domain.clone()).or_insert(0.5);
        *current = *current * 0.9 + outcome.success as i32 as f64 * 0.1;
    }
    
    pub fn run_false_belief_benchmark(&self) -> BenchmarkResult {
        // Run 5 canonical false-belief scenarios
        let mut scores = Vec::new();
        for scenario in &self.false_belief_scenarios {
            scores.push(self.evaluate_false_belief(scenario));
        }
        BenchmarkResult { scores }
    }
}

pub struct DialogueManager {
    active_sessions: DashMap<String, DialogueSession>,
    question_generator: QuestionGenerator,
}

impl DialogueManager {
    pub fn initiate_on_weak_domain(&self, domain: &str, confidence: f64) {
        if confidence < 0.5 {
            let question = self.question_generator.generate(domain);
            self.start_dialogue(question);
        }
    }
}
```

**Tasks:**
- [ ] Implement AgentBeliefState with higher-order beliefs
- [ ] Add belief inference from observed actions
- [ ] Create false-belief benchmark scenarios (5 standard tests)
- [ ] Implement recursive ToM (beliefs about beliefs)
- [ ] Add DialogueManager with question generation
- [ ] Create dialogue session tracking
- [ ] Integrate with MultiAgentArena

**Acceptance Criteria:**
- Agents' beliefs inferred from actions
- False-belief benchmarks run periodically (every 20 cycles)
- Higher-order reasoning tracked
- Dialogue initiated on weak domains

---

### 4.2 Perception Engine
**Priority:** MEDIUM  
**Python Reference:** `sare/perception/perception_engine.py` (~400 lines), `sare/perception/perception_bridge.py`, `sare/perception/world_grounder.py`  
**Rust Target:** `sare-runtime/src/perception.rs`, extend `sare-ingest`

**Implementation:**
```rust
pub struct PerceptionEngine {
    text_ingester: TextIngester,
    problem_extractor: ProblemExtractor,
    fact_extractor: FactExtractor,
    dataset_dir: PathBuf,
}

impl PerceptionEngine {
    pub fn auto_ingest_at_startup(&self) -> Vec<IngestedItem> {
        let mut items = Vec::new();
        
        // Ingest external_datasets/*.jsonl
        for entry in glob("external_datasets/*.jsonl").unwrap() {
            let path = entry.unwrap();
            items.extend(self.ingest_jsonl(&path));
        }
        
        items
    }
    
    pub fn per_cycle_ingest(&self, recent_results: &[SolveResult]) -> Vec<IngestedItem> {
        let mut items = Vec::new();
        
        for result in recent_results {
            // Extract problems from result text
            if let Some(problems) = self.problem_extractor.extract(&result.text) {
                items.extend(problems);
            }
            
            // Extract facts from result text
            if let Some(facts) = self.fact_extractor.extract(&result.text) {
                items.extend(facts);
            }
        }
        
        items
    }
}
```

**Tasks:**
- [ ] Implement text ingestion from external datasets
- [ ] Add problem extraction (pattern matching + LLM)
- [ ] Create fact extraction (triple extraction)
- [ ] Implement auto-ingest at startup
- [ ] Add per-cycle ingestion (every 30 cycles)
- [ ] Integrate with KnowledgeIngester
- [ ] Add domain inference from ingested content

**Acceptance Criteria:**
- External datasets ingested at startup
- Problems and facts extracted from text
- Per-cycle ingestion runs periodically
- Extracted facts stored in WorldModel

---

### 4.3 Creativity Engine
**Priority:** MEDIUM  
**Python Reference:** `sare/creativity/creativity_engine.py` (~500 lines)  
**Rust Target:** `sare-runtime/src/creativity.rs`

**Implementation:**
```rust
pub struct CreativityEngine {
    dream_generator: DreamGenerator,
    symbol_creator: SymbolCreator,
    last_dream: Option<Instant>,
    dream_cooldown: Duration,  // 300 seconds
}

impl CreativityEngine {
    pub fn dream(&mut self, recent_experiences: &[Experience]) -> Option<Dream> {
        // Check cooldown
        if let Some(last) = self.last_dream {
            if last.elapsed() < self.dream_cooldown {
                return None;
            }
        }
        
        // Generate dream: random transform combinations
        let dream = self.dream_generator.generate(recent_experiences);
        self.last_dream = Some(Instant::now());
        
        Some(dream)
    }
    
    pub fn create_symbol(&self, concept: &str, grounding: &[Example]) -> Option<Symbol> {
        self.symbol_creator.create(concept, grounding)
    }
}
```

**Tasks:**
- [ ] Implement dream generation (random transform combinations)
- [ ] Add SymbolCreator for novel symbols
- [ ] Implement analogy generation from dreams
- [ ] Add cooldown mechanism (5 min)
- [ ] Create periodic dream invocation (every 20 cycles)
- [ ] Add analogy_transfer on cross-domain solves
- [ ] Track creativity metrics

**Acceptance Criteria:**
- Dreams generated periodically
- Novel symbols created
- Analogies generated from dreams
- Cooldown prevents excessive generation

---

### 4.4 Meta-Learner (MAML-Style)
**Priority:** MEDIUM  
**Python Reference:** `sare/meta/meta_learner.py` (~500 lines)  
**Rust Target:** `sare-runtime/src/meta_learner.rs`

**Implementation:**
```rust
pub struct MetaLearner {
    domain_ema: DashMap<String, f64>,
    domain_tasks: HashMap<String, Vec<LearningTask>>,
    fast_adaptation_interval: usize,
}

impl MetaLearner {
    /// MAML-style fast adaptation
    pub fn fast_adapt(&mut self, domain: &str, 
                      n_inner_steps: usize,
                      n_support: usize,
                      n_query: usize) -> AdaptationResult {
        // Inner loop: adapt on support set
        let support_tasks = self.sample_tasks(domain, n_support);
        let mut adapted_params = self.inner_loop(&support_tasks, n_inner_steps);
        
        // Outer loop: validate on query set
        let query_tasks = self.sample_tasks(domain, n_query);
        let validation_score = self.validate(&adapted_params, &query_tasks);
        
        // If better than baseline, promote adaptation
        let baseline = self.baseline_score(domain);
        if validation_score > baseline {
            self.promote_params(domain, adapted_params);
        }
        
        AdaptationResult { validation_score, baseline, improved: validation_score > baseline }
    }
    
    /// Online adaptation per solve
    pub fn online_adapt(&mut self, domain: &str, solved: bool, delta: f64) {
        let ema = self.domain_ema.entry(domain.to_string()).or_insert(0.5);
        *ema = *ema * 0.95 + solved as i32 as f64 * 0.05;
        
        // Adjust beam width based on EMA
        if *ema < 0.4 {
            self.increase_beam_width(domain);
        } else if *ema > 0.8 {
            self.decrease_beam_width(domain);
        }
    }
}
```

**Tasks:**
- [ ] Implement MAML-style fast adaptation
- [ ] Add inner loop (beam search neighborhood on support set)
- [ ] Create outer loop validation on query set
- [ ] Implement online adaptation (EMA per domain)
- [ ] Add beam width adjustment based on performance
- [ ] Create domain-specific task sampling
- [ ] Track adaptation statistics

**Acceptance Criteria:**
- Fast adaptation runs every 15 cycles
- Online adaptation every cycle
- Beam width adjusted based on EMA
- Improved adaptations promoted

---

## Phase 5: Performance & Heuristics (Weeks 19-22)

### 5.1 Neural Value Network (GPU-Accelerated)
**Priority:** LOW-MEDIUM  
**Python Reference:** `sare/heuristics/mlx_value_net.py` (337 lines)  
**Rust Target:** `sare-runtime/src/value_net.rs`  
**Note:** May need different GPU backend (CUDA/ROCm/Metal via wgpu or candle)

**Implementation:**
```rust
pub struct ValueNetwork {
    model: NeuralNetwork,
    replay_buffer: ReplayBuffer,
    optimizer: Optimizer,
    device: Device,  // GPU if available
}

impl ValueNetwork {
    pub fn predict(&self, graph_embedding: &[f32]) -> f32 {
        // Forward pass
        self.model.forward(graph_embedding)
    }
    
    pub fn train_step(&mut self, embedding: &[f32], energy_delta: f32) {
        // Online training from (embedding, energy_delta) pairs
        self.replay_buffer.add(embedding, energy_delta);
        
        if self.replay_buffer.len() >= 32 {
            let batch = self.replay_buffer.sample(32);
            self.optimizer.step(&self.model, &batch);
        }
    }
}
```

**Options for Rust GPU:**
- **candle** (Hugging Face) - Pure Rust, CPU/CUDA/Metal
- **burn** - Rust deep learning framework
- **wgpu** - WebGPU for cross-platform GPU
- **tch-rs** - PyTorch bindings

**Tasks:**
- [ ] Select GPU framework (candle recommended)
- [ ] Implement neural network architecture
- [ ] Add replay buffer for training data
- [ ] Create online training loop
- [ ] Implement graph → embedding preprocessing
- [ ] Add model persistence
- [ ] Create fallback for non-GPU systems

**Acceptance Criteria:**
- Value predictions guide beam search
- Network trains online from solve experiences
- GPU acceleration when available
- Graceful CPU fallback

---

### 5.2 Graph Embedding Network
**Priority:** LOW-MEDIUM  
**Python Reference:** `sare/heuristics/graph_embedding.py` (144 lines)  
**Rust Target:** `sare-runtime/src/graph_embedding.rs`

**Implementation:**
```rust
pub struct GraphEmbedding {
    node_encoder: NodeEncoder,
    message_passing_layers: Vec<MessagePassingLayer>,
    output_dim: usize,
}

impl GraphEmbedding {
    pub fn embed(&self, graph: &Graph) -> Vec<f32> {
        // Encode nodes
        let mut node_embeddings: HashMap<NodeId, Vec<f32>> = HashMap::new();
        for node in graph.nodes() {
            node_embeddings.insert(node.id, self.node_encoder.encode(&node));
        }
        
        // Message passing (multiple rounds)
        for layer in &self.message_passing_layers {
            node_embeddings = layer.pass_messages(graph, &node_embeddings);
        }
        
        // Aggregate to graph-level embedding (mean + max pooling)
        self.aggregate(&node_embeddings)
    }
}
```

**Tasks:**
- [ ] Implement NodeEncoder (node type + label → vector)
- [ ] Add MessagePassingLayer (aggregate neighbor features)
- [ ] Create graph-level aggregation (mean + max)
- [ ] Integrate with ValueNetwork
- [ ] Add caching for repeated subgraphs

**Acceptance Criteria:**
- Graphs embedded to fixed-size vectors
- Captures structural features
- Used by ValueNetwork for predictions

---

### 5.3 Attention Beam Scorer
**Priority:** LOW  
**Python Reference:** `sare/attention/attention_beam.py` (~300 lines)  
**Rust Target:** `sare-runtime/src/attention_beam.rs`

**Implementation:**
```rust
pub struct AttentionBeamScorer {
    learned_policy: NeuralPolicy,
    feature_extractor: BeamFeatureExtractor,
}

impl AttentionScorer for AttentionBeamScorer {
    fn score_candidates(&self, candidates: &[BeamCandidate], context: &SearchContext) -> Vec<f64> {
        let mut scores = Vec::new();
        
        for candidate in candidates {
            let features = self.feature_extractor.extract(candidate, context);
            let score = self.learned_policy.predict(&features);
            scores.push(score);
        }
        
        scores
    }
}
```

**Tasks:**
- [ ] Implement learned policy neural network
- [ ] Add feature extraction from beam candidates
- [ ] Create training data collection from successful searches
- [ ] Integrate with BeamSearch

**Acceptance Criteria:**
- Learned policy biases search toward promising candidates
- Trains from successful solve traces
- Improves search efficiency over time

---

## Phase 6: Integration & Polish (Weeks 23-24)

### 6.1 API Server Completion
**Priority:** HIGH  
**Python Reference:** `sare/interface/web.py` (8,112 lines)  
**Rust Target:** Extend `sare-api/src/server.rs` (442 lines → 1,500+ lines)

**Missing Routes:**
- Daemon control (start/stop/status)
- MLX stats serving
- Component loading status
- Frontend serving (static files)

**Tasks:**
- [ ] Add daemon control endpoints
- [ ] Implement MLX stats aggregation
- [ ] Create component health checks
- [ ] Add static file serving for UI
- [ ] Implement WebSocket for real-time updates
- [ ] Add authentication middleware

---

### 6.2 Parity Testing
**Priority:** CRITICAL  
**Rust Target:** `sare-cli/tests/parity.rs`

**Tasks:**
- [ ] Create comprehensive parity test suite
- [ ] Test solve accuracy vs Python
- [ ] Test learning convergence
- [ ] Test memory persistence
- [ ] Test API compatibility
- [ ] Benchmark performance (should be 5-10x faster)

**Acceptance Criteria:**
- ≥95% solve accuracy parity
- Learning converges similarly
- All APIs functional
- 5-10x performance improvement

---

### 6.3 Documentation
**Priority:** MEDIUM  

**Tasks:**
- [ ] Write API documentation
- [ ] Create architecture overview
- [ ] Add module interaction diagrams
- [ ] Document configuration options
- [ ] Write migration guide from Python

---

## Implementation Dependencies Graph

```
Phase 0 (Foundation)
├── EventBus ←──────┬──┬──┬──┬──┬──┬──┬── (used by almost everything)
├── GlobalWorkspace │  │  │  │  │  │  │
└── LLMBridge ──────┘  │  │  │  │  │  │
                       │  │  │  │  │  │
Phase 1 (Core Cognitive)  │  │  │  │  │  │
├── WorldModel ←─────────┘  │  │  │  │  │
├── ReflectionEngine ←──────┘  │  │  │  │
├── PredictiveLoop ←───────────┘  │  │  │
└── DopamineSystem ←──────────────┘  │  │
                                      │  │  │
Phase 2 (Learning)                    │  │  │
├── AutonomousTrainer ←────────────────┘  │  │
├── LearningPolicy ←──────────────────────┘  │
├── LlmSynthesizer ←───────────────────────────┘
└── AlgorithmInventor

Phase 3 (Cross-Domain)
├── AnalogyTransfer
├── ConceptTransfer
├── TransformSynthesizer
└── CausalInduction

Phase 4 (AGI Dimensions)
├── TheoryOfMind
├── PerceptionEngine
├── CreativityEngine
└── MetaLearner

Phase 5 (Performance)
├── ValueNetwork
├── GraphEmbedding
└── AttentionBeam
```

---

## Risk Mitigation

### Risk 1: LLM Integration Complexity
**Mitigation:** Use existing `llm_bridge.rs` foundation; add async batching incrementally

### Risk 2: GPU Backend Uncertainty
**Mitigation:** Use candle (pure Rust) with CPU fallback; test early

### Risk 3: Threading/Synchronization Bugs
**Mitigation:** Extensive use of Rust's type system; tokio for async; thorough testing

### Risk 4: Scope Creep
**Mitigation:** Strict phase boundaries; parallel workstreams where possible

---

## Success Metrics

1. **Functional Parity:** 95% of Python tests pass in Rust
2. **Performance:** 5-10x faster than Python (Rust + no GIL)
3. **Learning Convergence:** Similar or better solve rates
4. **Stability:** No crashes, graceful degradation
5. **Maintainability:** Clear module boundaries, comprehensive docs

---

## Appendices

### A. Module Count Summary
- **Phase 0:** 3 modules
- **Phase 1:** 4 modules  
- **Phase 2:** 4 modules
- **Phase 3:** 4 modules
- **Phase 4:** 4 modules
- **Phase 5:** 3 modules
- **Phase 6:** 3 modules (integration)
- **Total New:** ~21 modules + extensions

### B. Estimated Lines of Code
- **Phase 0:** ~1,500 lines
- **Phase 1:** ~4,000 lines
- **Phase 2:** ~4,500 lines
- **Phase 3:** ~4,000 lines
- **Phase 4:** ~4,000 lines
- **Phase 5:** ~2,000 lines
- **Phase 6:** ~2,000 lines
- **Total:** ~22,000 new lines + 10,000 existing = ~32,000 lines

### C. Key Design Decisions
1. **Async-first:** Use tokio for async throughout
2. **Type-safe events:** Enum-based EventBus instead of string keys
3. **SQLite-centric:** Single source of truth, no JSON sprawl
4. **Modular architecture:** Clear crate boundaries
5. **Test-driven:** Comprehensive tests for each module
