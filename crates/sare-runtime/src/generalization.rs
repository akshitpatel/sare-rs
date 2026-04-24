use anyhow::Result;
use chrono::Utc;
use sare_memory::{AbstractionRepo, Db};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};

pub use sare_memory::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionStatus,
    PredictionLedgerEntry, TransferDistance, TransferOpportunity,
};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ProposedAbstraction {
    pub kind: AbstractionKind,
    pub origin: AbstractionOrigin,
    pub canonical_form: String,
    pub description: String,
    pub domain: String,
    pub representation_family: String,
    pub structural_role: Option<String>,
    pub prerequisites: Vec<String>,
    pub invariants: Vec<String>,
    pub evidence: Vec<AbstractionEvidence>,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum SignalKind {
    Surprise,
    Contradiction,
    GoalPressure,
    CuriositySpike,
    AbstractionCandidate,
    TransferOpportunity,
    ReplayLeak,
    FrontierPressure,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CognitiveSignal {
    pub id: String,
    pub kind: SignalKind,
    pub domain: Option<String>,
    pub source_kind: Option<String>,
    pub salience: f64,
    pub relevance: f64,
    pub payload: Value,
    pub ttl_cycles: u8,
    pub created_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum EffectKind {
    EnqueueTasks,
    PersistAbstractions,
    PersistTransferOpportunity,
    RecordPredictionLedger,
    UpdateWorldModel,
    PromoteAbstraction,
    DecayAbstraction,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CycleIntent {
    pub signal_kind: SignalKind,
    pub focus_domain: Option<String>,
    pub source_kind: Option<String>,
    pub score: f64,
    pub allowed_effects: Vec<EffectKind>,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EffectProposal {
    pub kind: EffectKind,
    pub priority: f64,
    pub payload: Value,
}

pub struct GeneralizationEngine<'a> {
    db: &'a Db,
}

impl<'a> GeneralizationEngine<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    fn repo(&self) -> AbstractionRepo<'a> {
        AbstractionRepo::new(self.db)
    }

    pub fn upsert_abstraction(&self, record: &AbstractionRecord) -> Result<()> {
        self.repo().upsert(record)
    }

    pub fn upsert_candidate(&self, proposed: &ProposedAbstraction) -> Result<AbstractionRecord> {
        let id = stable_abstraction_id(&proposed.kind, &proposed.domain, &proposed.canonical_form);
        let existing = self.abstraction(&id)?;
        let support_delta = proposed.evidence.len().max(1);
        let mut source_domains = vec![proposed.domain.clone()];
        if let Some(current) = &existing {
            source_domains.extend(current.source_domains.clone());
        }
        source_domains.sort();
        source_domains.dedup();

        let mut record = existing.unwrap_or(AbstractionRecord {
            id,
            kind: proposed.kind.clone(),
            status: AbstractionStatus::Candidate,
            origin: proposed.origin.clone(),
            canonical_form: proposed.canonical_form.clone(),
            description: proposed.description.clone(),
            domain: proposed.domain.clone(),
            source_domains: source_domains.clone(),
            representation_family: proposed.representation_family.clone(),
            structural_role: proposed.structural_role.clone(),
            prerequisites: proposed.prerequisites.clone(),
            invariants: proposed.invariants.clone(),
            support_count: 0,
            eval_pass_rate: 0.0,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.0,
            novelty: 0.0,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: None,
            last_transfer_at: None,
            last_used_at: None,
            payload: proposed.payload.clone(),
        });
        record.origin = proposed.origin.clone();
        record.description = proposed.description.clone();
        record.source_domains = source_domains;
        record.representation_family = proposed.representation_family.clone();
        if let Some(role) = &proposed.structural_role {
            record.structural_role = Some(role.clone());
        }
        record.prerequisites = proposed.prerequisites.clone();
        record.invariants = proposed.invariants.clone();
        record.support_count += support_delta;
        record.confidence = record
            .confidence
            .max((0.2 + (record.support_count as f64 * 0.05)).min(0.95));
        record.novelty = record
            .novelty
            .max((proposed.invariants.len() as f64 * 0.1).min(1.0));
        record.payload = proposed.payload.clone();
        self.upsert_abstraction(&record)?;
        for evidence in &proposed.evidence {
            let mut linked = evidence.clone();
            linked.abstraction_id = record.id.clone();
            self.record_evidence(&linked)?;
        }
        Ok(record)
    }

    pub fn eval_verify_pending(&self, limit: usize) -> Result<Value> {
        if limit == 0 {
            return Ok(json!({
                "examined": 0,
                "promoted": 0,
                "rejected": 0,
                "deferred": 0,
            }));
        }

        let now = Utc::now().to_rfc3339();
        let mut examined = 0usize;
        let mut promoted = 0usize;
        let mut rejected = 0usize;
        let mut deferred = 0usize;
        let mut items = Vec::new();

        for mut record in self.abstractions_by_status(AbstractionStatus::Candidate, limit)? {
            examined += 1;
            if record.structural_role.is_none() {
                record.structural_role = inferred_structural_role(&record);
            }

            match candidate_eval_verdict(&record) {
                CandidateEvalVerdict::Verified(eval_pass_rate) => {
                    record.status = AbstractionStatus::EvalVerified;
                    record.eval_pass_rate = eval_pass_rate;
                    record.last_verified_at = Some(now.clone());
                    record.confidence = record.confidence.max(eval_pass_rate.min(0.95));
                    self.upsert_abstraction(&record)?;
                    promoted += 1;
                    items.push(json!({
                        "id": record.id,
                        "domain": record.domain,
                        "kind": record.kind,
                        "status": "eval_verified",
                        "eval_pass_rate": eval_pass_rate,
                    }));
                }
                CandidateEvalVerdict::Rejected => {
                    record.status = AbstractionStatus::Rejected;
                    record.failure_count += 1;
                    self.upsert_abstraction(&record)?;
                    rejected += 1;
                    items.push(json!({
                        "id": record.id,
                        "domain": record.domain,
                        "kind": record.kind,
                        "status": "rejected",
                    }));
                }
                CandidateEvalVerdict::Deferred(reason) => {
                    deferred += 1;
                    items.push(json!({
                        "id": record.id,
                        "domain": record.domain,
                        "kind": record.kind,
                        "status": "deferred",
                        "reason": reason,
                    }));
                }
            }
        }

        Ok(json!({
            "examined": examined,
            "promoted": promoted,
            "rejected": rejected,
            "deferred": deferred,
            "items": items,
        }))
    }

    pub fn abstraction(&self, id: &str) -> Result<Option<AbstractionRecord>> {
        self.repo().get(id)
    }

    pub fn abstractions_by_status(
        &self,
        status: AbstractionStatus,
        limit: usize,
    ) -> Result<Vec<AbstractionRecord>> {
        self.repo().by_status(status, limit)
    }

    pub fn active_abstractions(&self, limit: usize) -> Result<Vec<AbstractionRecord>> {
        self.repo().active(limit)
    }

    pub fn increment_reuse(&self, id: &str, success: bool) -> Result<()> {
        self.repo().increment_reuse(id, success)
    }

    pub fn record_evidence(&self, evidence: &AbstractionEvidence) -> Result<()> {
        self.repo().record_evidence(evidence)
    }

    pub fn pending_transfer_opportunities(&self, limit: usize) -> Result<Vec<TransferOpportunity>> {
        self.repo().pending_transfer(limit)
    }

    pub fn upsert_transfer_opportunity(&self, opportunity: &TransferOpportunity) -> Result<()> {
        self.repo().upsert_transfer(opportunity)
    }

    pub fn record_prediction(&self, entry: &PredictionLedgerEntry) -> Result<()> {
        self.repo().record_prediction(entry)
    }

    pub fn transfer_opportunity(&self, id: &str) -> Result<Option<TransferOpportunity>> {
        self.repo().transfer_by_id(id)
    }

    pub fn transfer_opportunities_for_abstraction(
        &self,
        abstraction_id: &str,
        limit: usize,
    ) -> Result<Vec<TransferOpportunity>> {
        self.repo().transfer_for_abstraction(abstraction_id, limit)
    }

    pub fn consume_transfer_result(
        &self,
        abstraction_id: Option<&str>,
        transfer_opportunity_id: Option<&str>,
        solved: bool,
        heldout: bool,
    ) -> Result<Option<AbstractionRecord>> {
        let now = Utc::now().to_rfc3339();
        let mut linked_abstraction_id = abstraction_id.map(str::to_string);

        if let Some(opportunity_id) = transfer_opportunity_id {
            if let Some(mut opportunity) = self.transfer_opportunity(opportunity_id)? {
                if linked_abstraction_id.is_none() {
                    linked_abstraction_id = Some(opportunity.abstraction_id.clone());
                }
                opportunity.status = if heldout {
                    if solved {
                        "verified".to_string()
                    } else {
                        "rejected".to_string()
                    }
                } else {
                    "attempted".to_string()
                };
                opportunity.last_attempt_at = Some(now.clone());
                self.upsert_transfer_opportunity(&opportunity)?;
            }
        }

        let Some(abstraction_id) = linked_abstraction_id else {
            return Ok(None);
        };
        let Some(mut record) = self.abstraction(&abstraction_id)? else {
            return Ok(None);
        };

        record.last_used_at = Some(now.clone());
        if solved {
            record.reuse_count += 1;
        } else {
            record.failure_count += 1;
        }
        if heldout && solved {
            record.last_transfer_at = Some(now.clone());
        }

        let opportunities = self.transfer_opportunities_for_abstraction(&abstraction_id, 256)?;
        apply_transfer_metrics(&mut record, &opportunities);
        if has_minimum_transfer_quota(&opportunities)
            && abstraction_compression_value(&record, &opportunities) >= 0.45
        {
            record.status = AbstractionStatus::TransferVerified;
        }
        self.upsert_abstraction(&record)?;
        Ok(Some(record))
    }

    pub fn retention_tick(&self, limit: usize) -> Result<Value> {
        let mut ids = HashSet::new();
        let mut records = Vec::new();
        for status in [
            AbstractionStatus::TransferQueued,
            AbstractionStatus::TransferVerified,
            AbstractionStatus::Active,
            AbstractionStatus::EvalVerified,
        ] {
            for record in self.abstractions_by_status(status, limit)? {
                if ids.insert(record.id.clone()) {
                    records.push(record);
                }
            }
        }

        let mut promoted_transfer_verified = 0usize;
        let mut promoted_active = 0usize;
        let mut decayed = 0usize;
        let mut demoted = 0usize;
        let mut refreshed = 0usize;

        for mut record in records {
            let original_status = record.status.clone();
            let (prediction_total, _prediction_successes, varied_replay_successes) =
                prediction_stats_for_abstraction(self.db, &record)?;
            if prediction_total > 0 {
                record.retention_pass_rate =
                    varied_replay_successes as f64 / prediction_total.max(1) as f64;
            }
            let opportunities = self.transfer_opportunities_for_abstraction(&record.id, 256)?;
            apply_transfer_metrics(&mut record, &opportunities);
            let active_breadth = has_active_breadth(&record, &opportunities);
            let compression_value = abstraction_compression_value(&record, &opportunities);

            match record.status {
                AbstractionStatus::EvalVerified | AbstractionStatus::TransferQueued
                    if has_minimum_transfer_quota(&opportunities)
                        && compression_value >= 0.45 =>
                {
                    record.status = AbstractionStatus::TransferVerified;
                }
                AbstractionStatus::TransferVerified
                    if record.reuse_count >= 1
                        && record.retention_pass_rate >= 0.5
                        && active_breadth =>
                {
                    if compression_value >= 0.58 {
                        record.status = AbstractionStatus::Active;
                    }
                }
                AbstractionStatus::Active
                    if record.failure_count >= 3
                        && (record.retention_pass_rate < 0.45
                            || !active_breadth
                            || compression_value < 0.48) =>
                {
                    record.status = AbstractionStatus::Decayed;
                }
                AbstractionStatus::TransferVerified
                    if record.failure_count >= 2
                        && (record.transfer_pass_rate < 0.34 || compression_value < 0.36) =>
                {
                    record.status = AbstractionStatus::EvalVerified;
                }
                AbstractionStatus::EvalVerified
                    if record.failure_count >= 3 && record.reuse_count == 0 =>
                {
                    record.status = AbstractionStatus::Decayed;
                }
                _ => {}
            }

            if record.status != original_status || prediction_total > 0 || !opportunities.is_empty()
            {
                match (&original_status, &record.status) {
                    (
                        AbstractionStatus::EvalVerified | AbstractionStatus::TransferQueued,
                        AbstractionStatus::TransferVerified,
                    ) => promoted_transfer_verified += 1,
                    (AbstractionStatus::TransferVerified, AbstractionStatus::Active) => {
                        promoted_active += 1
                    }
                    (_, AbstractionStatus::Decayed) => decayed += 1,
                    (AbstractionStatus::Active | AbstractionStatus::TransferVerified, _) => {
                        demoted += usize::from(record.status != original_status)
                    }
                    _ => {}
                }
                refreshed += 1;
                self.upsert_abstraction(&record)?;
            }
        }

        Ok(json!({
            "examined": ids.len(),
            "refreshed": refreshed,
            "promoted_transfer_verified": promoted_transfer_verified,
            "promoted_active": promoted_active,
            "decayed": decayed,
            "demoted": demoted,
        }))
    }
}

pub fn stable_abstraction_id(kind: &AbstractionKind, domain: &str, canonical_form: &str) -> String {
    let mut hasher = DefaultHasher::new();
    kind.hash(&mut hasher);
    domain.hash(&mut hasher);
    canonical_form.hash(&mut hasher);
    format!("abstraction::{domain}::{:016x}", hasher.finish())
}

fn apply_transfer_metrics(record: &mut AbstractionRecord, opportunities: &[TransferOpportunity]) {
    let attempted = opportunities
        .iter()
        .filter(|op| op.status != "pending")
        .count();
    let verified = opportunities
        .iter()
        .filter(|op| op.status == "verified")
        .count();
    if attempted > 0 {
        record.transfer_pass_rate = verified as f64 / attempted as f64;
    }
}

fn has_active_breadth(record: &AbstractionRecord, opportunities: &[TransferOpportunity]) -> bool {
    let mut verified_domains = HashSet::from([record.domain.clone()]);
    let mut verified_families = HashSet::from([record.representation_family.clone()]);
    for opportunity in opportunities {
        if opportunity.status != "verified" {
            continue;
        }
        verified_domains.insert(opportunity.target_domain.clone());
        verified_families.insert(opportunity.target_representation_family.clone());
    }
    verified_domains.len() >= 2 || verified_families.len() >= 2
}

fn abstraction_compression_value(
    record: &AbstractionRecord,
    opportunities: &[TransferOpportunity],
) -> f64 {
    let support_score = (record.support_count as f64 / 6.0).min(1.0);
    let reuse_score = (record.reuse_count as f64 / 4.0).min(1.0);
    let failure_penalty = (record.failure_count as f64 / 4.0).min(1.0);
    let mut verified_domains = HashSet::from([record.domain.clone()]);
    let mut verified_families = HashSet::from([record.representation_family.clone()]);
    for opportunity in opportunities {
        if opportunity.status != "verified" {
            continue;
        }
        verified_domains.insert(opportunity.target_domain.clone());
        verified_families.insert(opportunity.target_representation_family.clone());
    }
    let breadth_score = (((verified_domains.len().saturating_sub(1)
        + verified_families.len().saturating_sub(1)) as f64)
        / 4.0)
        .min(1.0);
    ((support_score * 0.35)
        + (reuse_score * 0.25)
        + (breadth_score * 0.25)
        + (record.transfer_pass_rate.min(1.0) * 0.15)
        - (failure_penalty * 0.25))
        .clamp(0.0, 1.0)
}

#[derive(Debug, Clone, PartialEq)]
enum CandidateEvalVerdict {
    Verified(f64),
    Rejected,
    Deferred(&'static str),
}

fn candidate_eval_verdict(record: &AbstractionRecord) -> CandidateEvalVerdict {
    let support_ready = match record.kind {
        AbstractionKind::RewriteRule => record.support_count >= 1,
        AbstractionKind::RelationFrame => record.support_count >= 2 || record.confidence >= 0.35,
        AbstractionKind::CausalSchema
        | AbstractionKind::ProcedureSchema
        | AbstractionKind::ConceptSchema => record.support_count >= 2,
    };
    if !support_ready {
        return CandidateEvalVerdict::Deferred("support_below_threshold");
    }

    let answer = record.payload.get("answer");
    let answer_verified = answer
        .and_then(|value| value.get("verified"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let answer_kind = answer
        .and_then(|value| value.get("kind"))
        .and_then(Value::as_str);
    let procedural_steps = answer
        .and_then(|value| value.get("procedural_step_count"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let structural_causal = answer
        .and_then(|value| value.get("structural_causal"))
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let structure_ok = match record.kind {
        AbstractionKind::RewriteRule => {
            record.payload.get("transform_id").is_some() || record.canonical_form.contains("=>")
        }
        AbstractionKind::ProcedureSchema => {
            answer_kind == Some("procedural")
                || procedural_steps > 0
                || record.payload.get("transform_chain").is_some()
        }
        AbstractionKind::CausalSchema => {
            answer_kind == Some("causal")
                || structural_causal
                || record
                    .canonical_form
                    .to_ascii_lowercase()
                    .starts_with("causal::")
        }
        AbstractionKind::RelationFrame => {
            answer_kind == Some("relation")
                || record.payload.get("predicate").is_some()
                || record
                    .canonical_form
                    .to_ascii_lowercase()
                    .starts_with("relation::")
        }
        AbstractionKind::ConceptSchema => {
            answer_kind == Some("concrete_case")
                || record.payload.get("transform").is_some()
                || record
                    .canonical_form
                    .to_ascii_lowercase()
                    .starts_with("concrete_case::")
        }
    };

    if !structure_ok {
        return if record.support_count >= 4 {
            CandidateEvalVerdict::Rejected
        } else {
            CandidateEvalVerdict::Deferred("structure_not_verified")
        };
    }

    if !answer_verified
        && !matches!(
            record.origin,
            AbstractionOrigin::RuleInduction | AbstractionOrigin::Reflection
        )
    {
        return CandidateEvalVerdict::Deferred("missing_verified_support");
    }

    let support_score = (record.support_count as f64 / 6.0).min(1.0);
    let confidence_score = record.confidence.min(1.0);
    let answer_score =
        if answer_verified || matches!(record.origin, AbstractionOrigin::RuleInduction) {
            1.0
        } else {
            0.85
        };
    let eval_pass_rate =
        ((support_score * 0.45) + (confidence_score * 0.20) + (answer_score * 0.35))
            .clamp(0.70, 1.0);
    CandidateEvalVerdict::Verified(eval_pass_rate)
}

fn inferred_structural_role(record: &AbstractionRecord) -> Option<String> {
    record
        .structural_role
        .clone()
        .or_else(|| {
            record
                .payload
                .get("transform_id")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            record
                .payload
                .get("predicate")
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            record
                .payload
                .get("answer")
                .and_then(|value| value.get("kind"))
                .and_then(Value::as_str)
                .map(str::to_string)
        })
        .or_else(|| {
            Some(
                match record.kind {
                    AbstractionKind::RewriteRule => "rewrite_rule",
                    AbstractionKind::ProcedureSchema => "procedure",
                    AbstractionKind::CausalSchema => "causal",
                    AbstractionKind::RelationFrame => "relation",
                    AbstractionKind::ConceptSchema => "concept",
                }
                .to_string(),
            )
        })
}

fn has_minimum_transfer_quota(opportunities: &[TransferOpportunity]) -> bool {
    let mut near_verified = false;
    let mut mid_verified = false;
    let mut far_verified = false;
    for opportunity in opportunities {
        if opportunity.status != "verified" {
            continue;
        }
        match opportunity.distance {
            TransferDistance::Near => near_verified = true,
            TransferDistance::Mid => mid_verified = true,
            TransferDistance::Far => far_verified = true,
        }
    }
    near_verified && mid_verified && far_verified
}

fn prediction_stats_for_abstraction(
    db: &Db,
    record: &AbstractionRecord,
) -> Result<(usize, usize, usize)> {
    let mut stmt = db.conn().prepare(
        "SELECT domain, expression, solved
         FROM prediction_ledger
         WHERE abstraction_id = ?1
         ORDER BY created_at DESC
         LIMIT 256",
    )?;
    let rows = stmt.query_map([record.id.as_str()], |row| {
        Ok((
            row.get::<_, String>(0)?,
            row.get::<_, String>(1)?,
            row.get::<_, bool>(2)?,
        ))
    })?;
    let mut total = 0usize;
    let mut solved = 0usize;
    let mut varied_successes = 0usize;
    for row in rows {
        let (domain, expression, was_solved) = row?;
        total += 1;
        if was_solved {
            solved += 1;
            if retention_event_counts_for_breadth(record, &domain, &expression) {
                varied_successes += 1;
            }
        }
    }
    Ok((total, solved, varied_successes))
}

fn retention_event_counts_for_breadth(
    record: &AbstractionRecord,
    domain: &str,
    expression: &str,
) -> bool {
    let expression_changed = expression.trim() != record.canonical_form.trim();
    let domain_changed = domain != record.domain;
    let representation_changed =
        infer_representation_family(expression) != record.representation_family;
    expression_changed || domain_changed || representation_changed
}

fn infer_representation_family(expression: &str) -> &'static str {
    let lower = expression.to_ascii_lowercase();
    if lower.contains(" because ")
        || lower.contains(" causes ")
        || lower.contains(" leads to ")
        || lower.contains("results in")
    {
        return "causal";
    }
    if lower.contains("first ")
        || lower.contains(" then ")
        || lower.contains("step ")
        || lower.contains("finally ")
    {
        return "procedural";
    }
    if expression.contains('=')
        || expression.contains("->")
        || expression.contains('+')
        || expression.contains('*')
    {
        return "symbolic";
    }
    "grounded"
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::{AbstractionStatus, TransferDistance};

    fn sample_record(status: AbstractionStatus) -> AbstractionRecord {
        AbstractionRecord {
            id: "abstraction::algebra::identity".into(),
            kind: AbstractionKind::RewriteRule,
            status,
            origin: AbstractionOrigin::RuleInduction,
            canonical_form: "x + 0 => x".into(),
            description: "identity".into(),
            domain: "algebra".into(),
            source_domains: vec!["algebra".into()],
            representation_family: "symbolic".into(),
            structural_role: Some("identity".into()),
            prerequisites: vec![],
            invariants: vec!["value_preserved".into()],
            support_count: 2,
            eval_pass_rate: 1.0,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.8,
            novelty: 0.3,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: Some(Utc::now().to_rfc3339()),
            last_transfer_at: None,
            last_used_at: None,
            payload: json!({"lhs": "x+0", "rhs": "x"}),
        }
    }

    #[test]
    fn consume_transfer_result_promotes_to_transfer_verified_after_near_mid_and_far_success() {
        let db = Db::open_in_memory().unwrap();
        let engine = GeneralizationEngine::new(&db);
        engine
            .upsert_abstraction(&sample_record(AbstractionStatus::EvalVerified))
            .unwrap();
        engine
            .upsert_transfer_opportunity(&TransferOpportunity {
                id: "op-near".into(),
                abstraction_id: "abstraction::algebra::identity".into(),
                source_domain: "algebra".into(),
                target_domain: "technology".into(),
                target_representation_family: "grounded".into(),
                mapping: json!({}),
                expected_invariants: vec!["value_preserved".into()],
                distance: TransferDistance::Near,
                confidence: 0.8,
                status: "pending".into(),
                generated_from: "analogy".into(),
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: None,
            })
            .unwrap();
        engine
            .upsert_transfer_opportunity(&TransferOpportunity {
                id: "op-mid".into(),
                abstraction_id: "abstraction::algebra::identity".into(),
                source_domain: "algebra".into(),
                target_domain: "word_problems".into(),
                target_representation_family: "textual".into(),
                mapping: json!({}),
                expected_invariants: vec!["value_preserved".into()],
                distance: TransferDistance::Mid,
                confidence: 0.8,
                status: "pending".into(),
                generated_from: "analogy".into(),
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: None,
            })
            .unwrap();
        engine
            .upsert_transfer_opportunity(&TransferOpportunity {
                id: "op-far".into(),
                abstraction_id: "abstraction::algebra::identity".into(),
                source_domain: "algebra".into(),
                target_domain: "chemistry".into(),
                target_representation_family: "causal".into(),
                mapping: json!({}),
                expected_invariants: vec!["value_preserved".into()],
                distance: TransferDistance::Far,
                confidence: 0.8,
                status: "pending".into(),
                generated_from: "analogy".into(),
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: None,
            })
            .unwrap();

        engine
            .consume_transfer_result(
                Some("abstraction::algebra::identity"),
                Some("op-near"),
                true,
                true,
            )
            .unwrap();
        engine
            .consume_transfer_result(
                Some("abstraction::algebra::identity"),
                Some("op-mid"),
                true,
                true,
            )
            .unwrap();
        engine
            .consume_transfer_result(
                Some("abstraction::algebra::identity"),
                Some("op-far"),
                true,
                true,
            )
            .unwrap();

        let abstraction = engine
            .abstraction("abstraction::algebra::identity")
            .unwrap()
            .unwrap();
        assert_eq!(abstraction.status, AbstractionStatus::TransferVerified);
        assert!(abstraction.transfer_pass_rate >= 1.0);
    }

    #[test]
    fn retention_tick_promotes_transfer_verified_to_active_after_successful_reuse() {
        let db = Db::open_in_memory().unwrap();
        let engine = GeneralizationEngine::new(&db);
        let mut record = sample_record(AbstractionStatus::TransferVerified);
        record.reuse_count = 1;
        record.support_count = 5;
        engine.upsert_abstraction(&record).unwrap();
        engine
            .upsert_transfer_opportunity(&TransferOpportunity {
                id: "verified-mid".into(),
                abstraction_id: "abstraction::algebra::identity".into(),
                source_domain: "algebra".into(),
                target_domain: "technology".into(),
                target_representation_family: "grounded".into(),
                mapping: json!({}),
                expected_invariants: vec!["value_preserved".into()],
                distance: TransferDistance::Mid,
                confidence: 0.8,
                status: "verified".into(),
                generated_from: "analogy".into(),
                created_at: Utc::now().to_rfc3339(),
                last_attempt_at: Some(Utc::now().to_rfc3339()),
            })
            .unwrap();
        engine
            .record_prediction(&PredictionLedgerEntry {
                id: "prediction::1".into(),
                domain: "technology".into(),
                source_kind: "retention_review".into(),
                expression: "identity transfer".into(),
                predicted_answer: None,
                predicted_transform: Some("identity".into()),
                predicted_mechanism: None,
                expected_evidence: vec!["value_preserved".into()],
                actual_answer: Some("success".into()),
                actual_transform: Some("identity".into()),
                actual_mechanism: None,
                observed_evidence: vec!["value_preserved".into()],
                solved: true,
                surprise: 0.1,
                abstraction_id: Some("abstraction::algebra::identity".into()),
                transfer_opportunity_id: None,
                created_at: Utc::now().to_rfc3339(),
            })
            .unwrap();

        let report = engine.retention_tick(32).unwrap();
        assert_eq!(
            report
                .get("promoted_active")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            1
        );
        let abstraction = engine
            .abstraction("abstraction::algebra::identity")
            .unwrap()
            .unwrap();
        assert_eq!(abstraction.status, AbstractionStatus::Active);
        assert!(abstraction.retention_pass_rate >= 1.0);
    }

    #[test]
    fn retention_tick_does_not_reward_same_seed_same_domain_replay() {
        let db = Db::open_in_memory().unwrap();
        let engine = GeneralizationEngine::new(&db);
        let mut record = sample_record(AbstractionStatus::TransferVerified);
        record.reuse_count = 1;
        engine.upsert_abstraction(&record).unwrap();
        engine
            .record_prediction(&PredictionLedgerEntry {
                id: "prediction::same".into(),
                domain: "algebra".into(),
                source_kind: "retention_review".into(),
                expression: "x + 0 => x".into(),
                predicted_answer: None,
                predicted_transform: Some("identity".into()),
                predicted_mechanism: None,
                expected_evidence: vec!["value_preserved".into()],
                actual_answer: Some("success".into()),
                actual_transform: Some("identity".into()),
                actual_mechanism: None,
                observed_evidence: vec!["value_preserved".into()],
                solved: true,
                surprise: 0.1,
                abstraction_id: Some("abstraction::algebra::identity".into()),
                transfer_opportunity_id: None,
                created_at: Utc::now().to_rfc3339(),
            })
            .unwrap();

        let report = engine.retention_tick(32).unwrap();
        assert_eq!(
            report
                .get("promoted_active")
                .and_then(Value::as_u64)
                .unwrap_or(0),
            0
        );
        let abstraction = engine
            .abstraction("abstraction::algebra::identity")
            .unwrap()
            .unwrap();
        assert!(abstraction.retention_pass_rate <= 0.01);
        assert_eq!(abstraction.status, AbstractionStatus::TransferVerified);
    }

    #[test]
    fn eval_verify_pending_promotes_grounded_candidate_with_verified_support() {
        let db = Db::open_in_memory().unwrap();
        let engine = GeneralizationEngine::new(&db);
        engine
            .upsert_abstraction(&AbstractionRecord {
                id: "abstraction::chemistry::causal".into(),
                kind: AbstractionKind::CausalSchema,
                status: AbstractionStatus::Candidate,
                origin: AbstractionOrigin::GroundedSolver,
                canonical_form: "causal::pressure change leads to concentration change".into(),
                description: "verified grounded causal schema".into(),
                domain: "chemistry".into(),
                source_domains: vec!["chemistry".into()],
                representation_family: "causal".into(),
                structural_role: None,
                prerequisites: vec![],
                invariants: vec!["causal".into()],
                support_count: 3,
                eval_pass_rate: 0.0,
                transfer_pass_rate: 0.0,
                retention_pass_rate: 0.0,
                confidence: 0.45,
                novelty: 0.2,
                reuse_count: 0,
                failure_count: 0,
                last_verified_at: None,
                last_transfer_at: None,
                last_used_at: None,
                payload: json!({
                    "answer": {
                        "verified": true,
                        "kind": "causal",
                        "structural_causal": true
                    }
                }),
            })
            .unwrap();

        let report = engine.eval_verify_pending(16).unwrap();
        assert_eq!(report["promoted"], 1);

        let abstraction = engine
            .abstraction("abstraction::chemistry::causal")
            .unwrap()
            .unwrap();
        assert_eq!(abstraction.status, AbstractionStatus::EvalVerified);
        assert_eq!(abstraction.structural_role.as_deref(), Some("causal"));
        assert!(abstraction.eval_pass_rate >= 0.7);
    }
}
