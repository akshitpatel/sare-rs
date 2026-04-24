//! LLM Transform Synthesizer — ports `python/sare/learning/transform_synthesizer.py`.
//!
//! When a domain accumulates enough "stuck" failures (problems that have been
//! attempted repeatedly without success), this module asks the LLM to describe
//! a new transform that could help.  The spec is persisted as a
//! `synthesized_transforms` snapshot entry so it can be reviewed and, in
//! future, compiled into a real transform at build time.

use anyhow::Result;
use chrono::{Duration, Utc};
use sare_core::induction::{InducedTransform, Pattern};
use serde::{Deserialize, Serialize};
use serde_json::json;

use sare_memory::{
    AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionRepo, AbstractionStatus, Db,
    EpisodesRepo, LearnedTransformRepo, LearningRepo, NewLearnedTransform,
};

use crate::eval_harness::{EvalRunner, GroundedEvalRunner, GROUNDED_SUITE_V1, SUITE_V1};
use crate::generalization::stable_abstraction_id;

const STUCK_THRESHOLD: usize = 3;
const AGED_FRONTIER_MINUTES: i64 = 60;
const MAX_SYNTHESIS_PER_CYCLE: usize = 3;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum SynthesisSpecKind {
    SymbolicTransform,
    GroundedCausalSchema,
}

impl Default for SynthesisSpecKind {
    fn default() -> Self {
        Self::SymbolicTransform
    }
}

fn default_source_kind() -> SynthesisSourceKind {
    SynthesisSourceKind::AgedFrontier
}

/// A synthesised transform specification returned by the LLM.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SynthesizedTransformSpec {
    #[serde(default)]
    pub spec_kind: SynthesisSpecKind,
    #[serde(default = "default_source_kind")]
    pub source_kind: SynthesisSourceKind,
    pub id: String,
    pub family: String,
    pub domain: String,
    pub description: String,
    pub trigger_pattern: String,
    pub expected_effect: String,
    pub llm_rationale: String,
    #[serde(default)]
    pub support_count: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub supporting_examples: Vec<String>,
    pub status: SynthesisStatus,
    pub created_at: String,
    pub validation_score: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lhs_json: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rhs_json: Option<String>,
    #[serde(default = "default_arity")]
    pub arity: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cause: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanism: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub invariants: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_kind: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rejection_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub validated_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_solved_baseline: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub eval_solved_after: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_eval_solved_baseline: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grounded_eval_solved_after: Option<i64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum SynthesisStatus {
    #[serde(alias = "pending")]
    Proposed,
    Validated,
    Rejected,
    Promoted,
}

#[derive(Debug, Clone, Default)]
pub struct TransformSynthesizer;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum SynthesisSourceKind {
    GroundedNoCandidate,
    GroundedVerifierMismatch,
    AgedFrontier,
}

impl Default for SynthesisSourceKind {
    fn default() -> Self {
        Self::AgedFrontier
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SynthesisSource {
    pub domain: String,
    pub expressions: Vec<String>,
    pub source_kind: SynthesisSourceKind,
}

impl TransformSynthesizer {
    /// Find domains with `>= STUCK_THRESHOLD` repeated failures and return
    /// a list of (domain, stuck_expressions) pairs.
    pub fn stuck_domains(&self, db: &Db) -> Result<Vec<(String, Vec<String>)>> {
        let failures = EpisodesRepo::new(db).all_recent_failures(500)?;

        // Count failures per (domain, problem).
        let mut counts: std::collections::HashMap<(String, String), usize> =
            std::collections::HashMap::new();
        for ep in &failures {
            *counts
                .entry((ep.domain.clone(), ep.problem.clone()))
                .or_default() += 1;
        }

        // Group into domain → stuck expressions.
        let mut by_domain: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for ((domain, expr), count) in &counts {
            if *count >= STUCK_THRESHOLD {
                by_domain
                    .entry(domain.clone())
                    .or_default()
                    .push(expr.clone());
            }
        }

        let mut result: Vec<(String, Vec<String>)> = by_domain.into_iter().collect();
        result.sort_by(|a, b| b.1.len().cmp(&a.1.len()));
        Ok(result)
    }

    /// Run one synthesis cycle: find stuck domains, call the LLM for each,
    /// persist the resulting specs.  Returns the list of specs generated.
    pub fn run_synthesis_cycle(
        &self,
        db: &Db,
        llm: &crate::llm_bridge::LlmClient,
        sources: &[SynthesisSource],
    ) -> Result<Vec<SynthesizedTransformSpec>> {
        if sources.is_empty() {
            return Ok(vec![]);
        }

        let mut generated = Vec::new();
        let existing_names = existing_transform_names(db)?;

        for source in sources.iter().take(MAX_SYNTHESIS_PER_CYCLE) {
            let synthesis_cases = synthesis_examples(&source.domain, &source.expressions);
            let sample = synthesis_cases.join(", ");
            let prompt = build_synthesis_prompt(
                &source.domain,
                &source.source_kind,
                &synthesis_cases,
                &existing_names,
            );

            let response = match llm.complete_sync(&prompt) {
                Ok(r) => r,
                Err(e) => {
                    tracing::warn!(
                        domain = %source.domain,
                        source = %synthesis_source_label(&source.source_kind),
                        error = %e,
                        "LLM synthesis call failed"
                    );
                    continue;
                }
            };

            let spec = match parse_synthesis_response(
                &response,
                &source.domain,
                &source.source_kind,
                &synthesis_cases,
            ) {
                Ok(spec) => spec,
                Err(error) => {
                    tracing::warn!(
                        domain = %source.domain,
                        source = %synthesis_source_label(&source.source_kind),
                        error = %error,
                        "LLM synthesis response parse failed"
                    );
                    continue;
                }
            };
            self.save_spec(
                db,
                &spec,
                Some(json!({
                    "domain": source.domain,
                    "source_kind": synthesis_source_label(&source.source_kind),
                    "signal_count": source.expressions.len(),
                    "sample": sample,
                })),
            )?;
            generated.push(spec);
        }

        Ok(generated)
    }

    /// Load all persisted synthesis specs from the snapshot table.
    pub fn load_specs(&self, db: &Db) -> Result<Vec<SynthesizedTransformSpec>> {
        let repo = LearningRepo::new(db);
        let rows = repo.snapshots_with_prefix("synth_")?;
        let mut specs = std::collections::HashMap::<String, SynthesizedTransformSpec>::new();
        for row in rows {
            if let Some(v) = row.get("spec") {
                if let Ok(spec) = serde_json::from_value::<SynthesizedTransformSpec>(v.clone()) {
                    specs.entry(spec.id.clone()).or_insert(spec);
                }
            }
        }
        Ok(specs.into_values().collect())
    }

    pub fn evaluate_pending_specs(&self, db: &Db) -> Result<Vec<SynthesizedTransformSpec>> {
        let baseline = EvalRunner::new().run(SUITE_V1, Some(db));
        let grounded_baseline = GroundedEvalRunner::new().run(GROUNDED_SUITE_V1)?;
        let mut updated = Vec::new();
        for mut spec in self.load_specs(db)? {
            if spec.status != SynthesisStatus::Proposed {
                continue;
            }
            spec.eval_solved_baseline = Some(baseline.solved as i64);
            spec.grounded_eval_solved_baseline = Some(grounded_baseline.solved as i64);
            match spec.spec_kind {
                SynthesisSpecKind::SymbolicTransform => {
                    let transform = match compile_spec(&spec) {
                        Ok(transform) => transform,
                        Err(err) => {
                            spec.status = SynthesisStatus::Rejected;
                            spec.rejection_reason = Some(format!("compile failed: {err}"));
                            self.save_spec(db, &spec, None)?;
                            updated.push(spec);
                            continue;
                        }
                    };
                    let eval_after = EvalRunner::new()
                        .with_extra_induced(vec![transform])
                        .run(SUITE_V1, Some(db));
                    let grounded_eval_after = GroundedEvalRunner::new().run(GROUNDED_SUITE_V1)?;
                    spec.eval_solved_after = Some(eval_after.solved as i64);
                    spec.grounded_eval_solved_after = Some(grounded_eval_after.solved as i64);
                    if eval_after.solved < baseline.solved {
                        spec.status = SynthesisStatus::Rejected;
                        spec.rejection_reason = Some(format!(
                            "symbolic held-out regression: baseline={} after={}",
                            baseline.solved, eval_after.solved
                        ));
                    } else if grounded_eval_after.solved < grounded_baseline.solved {
                        spec.status = SynthesisStatus::Rejected;
                        spec.rejection_reason = Some(format!(
                            "grounded held-out regression: baseline={} after={}",
                            grounded_baseline.solved, grounded_eval_after.solved
                        ));
                    } else {
                        spec.status = SynthesisStatus::Validated;
                        let symbolic_delta = (eval_after.solved as f64 - baseline.solved as f64)
                            / baseline.total.max(1) as f64;
                        let grounded_delta = (grounded_eval_after.solved as f64
                            - grounded_baseline.solved as f64)
                            / grounded_baseline.total.max(1) as f64;
                        spec.validation_score = symbolic_delta + grounded_delta;
                        spec.validated_at = Some(chrono::Utc::now().to_rfc3339());
                        spec.rejection_reason = None;
                    }
                }
                SynthesisSpecKind::GroundedCausalSchema => {
                    spec.eval_solved_after = Some(baseline.solved as i64);
                    spec.grounded_eval_solved_after = Some(grounded_baseline.solved as i64);
                    if !grounded_schema_complete(&spec) {
                        spec.status = SynthesisStatus::Rejected;
                        spec.rejection_reason =
                            Some("grounded schema incomplete or malformed".to_string());
                    } else {
                        let support_score = (spec.support_count.max(1) as f64 / 6.0).min(1.0);
                        let invariant_score = if spec.invariants.is_empty() {
                            0.0
                        } else {
                            0.08
                        };
                        let evidence_score = if spec.evidence_kind.is_some() {
                            0.06
                        } else {
                            0.0
                        };
                        let source_bonus = match spec.source_kind {
                            SynthesisSourceKind::GroundedVerifierMismatch => 0.08,
                            SynthesisSourceKind::GroundedNoCandidate => 0.05,
                            SynthesisSourceKind::AgedFrontier => 0.0,
                        };
                        spec.status = SynthesisStatus::Validated;
                        spec.validation_score = (0.58
                            + (support_score * 0.24)
                            + invariant_score
                            + evidence_score
                            + source_bonus)
                            .clamp(0.58, 0.96);
                        spec.validated_at = Some(chrono::Utc::now().to_rfc3339());
                        spec.rejection_reason = None;
                    }
                }
            }
            self.save_spec(db, &spec, None)?;
            updated.push(spec);
        }
        Ok(updated)
    }

    pub fn promote_validated_specs(&self, db: &Db) -> Result<Vec<SynthesizedTransformSpec>> {
        let repo = LearnedTransformRepo::new(db);
        let abstraction_repo = AbstractionRepo::new(db);
        let mut promoted = Vec::new();
        for mut spec in self.load_specs(db)? {
            if spec.status != SynthesisStatus::Validated {
                continue;
            }
            match spec.spec_kind {
                SynthesisSpecKind::SymbolicTransform => {
                    let _ = compile_spec(&spec)?;
                    let row = NewLearnedTransform {
                        transform_id: format!("synth::{}", spec.id),
                        family: spec.family.clone(),
                        lhs_json: spec.lhs_json.clone().unwrap_or_default(),
                        rhs_json: spec.rhs_json.clone().unwrap_or_default(),
                        arity: spec.arity,
                        estimated_delta: spec.validation_score.max(0.1),
                        status: "candidate".into(),
                        support_count: 1,
                        provenance_json: serde_json::to_string(&json!({
                            "source": "synthesizer",
                            "spec_id": spec.id,
                            "domain": spec.domain,
                            "validation_score": spec.validation_score,
                            "eval_solved_baseline": spec.eval_solved_baseline,
                            "eval_solved_after": spec.eval_solved_after,
                            "grounded_eval_solved_baseline": spec.grounded_eval_solved_baseline,
                            "grounded_eval_solved_after": spec.grounded_eval_solved_after,
                            "rejection_reason": spec.rejection_reason,
                        }))?,
                    };
                    let _ = repo.insert(&row)?;
                    repo.promote(
                        &format!("synth::{}", spec.id),
                        spec.eval_solved_baseline.unwrap_or(0),
                        spec.eval_solved_after
                            .unwrap_or(spec.eval_solved_baseline.unwrap_or(0)),
                    )?;
                }
                SynthesisSpecKind::GroundedCausalSchema => {
                    let canonical_form = format!(
                        "causal::{} => {}",
                        spec.cause.clone().unwrap_or_default(),
                        spec.expected_effect
                    );
                    let abstraction = AbstractionRecord {
                        id: stable_abstraction_id(
                            &AbstractionKind::CausalSchema,
                            &spec.domain,
                            &canonical_form,
                        ),
                        kind: AbstractionKind::CausalSchema,
                        status: AbstractionStatus::EvalVerified,
                        origin: AbstractionOrigin::Synthesizer,
                        canonical_form,
                        description: spec.description.clone(),
                        domain: spec.domain.clone(),
                        source_domains: vec![spec.domain.clone()],
                        representation_family: "causal".into(),
                        structural_role: Some("causal_schema".into()),
                        prerequisites: vec![],
                        invariants: spec.invariants.clone(),
                        support_count: spec.support_count.max(1),
                        eval_pass_rate: spec.validation_score.max(0.6),
                        transfer_pass_rate: 0.0,
                        retention_pass_rate: 0.0,
                        confidence: spec.validation_score.min(0.92),
                        novelty: 0.35,
                        reuse_count: 0,
                        failure_count: 0,
                        last_verified_at: Some(Utc::now().to_rfc3339()),
                        last_transfer_at: None,
                        last_used_at: None,
                        payload: json!({
                            "synth_spec_id": spec.id,
                            "answer": {
                                "verified": true,
                                "kind": "causal",
                                "structural_causal": true,
                            },
                            "cause": spec.cause,
                            "effect": spec.expected_effect,
                            "mechanism": spec.mechanism,
                            "invariants": spec.invariants,
                            "evidence_kind": spec.evidence_kind,
                            "supporting_examples": spec.supporting_examples,
                        }),
                    };
                    abstraction_repo.upsert(&abstraction)?;
                }
            }
            spec.status = SynthesisStatus::Promoted;
            spec.promoted_at = Some(chrono::Utc::now().to_rfc3339());
            self.save_spec(db, &spec, None)?;
            promoted.push(spec);
        }
        Ok(promoted)
    }

    pub fn save_spec(
        &self,
        db: &Db,
        spec: &SynthesizedTransformSpec,
        meta: Option<serde_json::Value>,
    ) -> Result<()> {
        LearningRepo::new(db).save_snapshot(
            &format!("synth_{}", spec.id),
            &json!({
                "spec": spec,
                "meta": meta,
            }),
        )?;
        Ok(())
    }

    /// Summary JSON for the dashboard / API.
    pub fn summary_json(&self, db: &Db) -> serde_json::Value {
        let specs = self.load_specs(db).unwrap_or_default();
        let stuck = self.stuck_domains(db).unwrap_or_default();
        json!({
            "synthesized_count": specs.len(),
            "proposed": specs.iter().filter(|s| s.status == SynthesisStatus::Proposed).count(),
            "validated": specs.iter().filter(|s| s.status == SynthesisStatus::Validated).count(),
            "promoted": specs.iter().filter(|s| s.status == SynthesisStatus::Promoted).count(),
            "rejected": specs.iter().filter(|s| s.status == SynthesisStatus::Rejected).count(),
            "stuck_domain_count": stuck.len(),
            "stuck_domains": stuck.iter().map(|(d,e)| json!({"domain": d, "stuck": e.len()})).collect::<Vec<_>>(),
            "recent": specs.iter().take(5).collect::<Vec<_>>(),
        })
    }

    pub fn aged_frontier_sources(&self, db: &Db, limit: usize) -> Result<Vec<SynthesisSource>> {
        let repo = LearningRepo::new(db);
        let cutoff = Utc::now() - Duration::minutes(AGED_FRONTIER_MINUTES);
        let mut by_domain: std::collections::HashMap<String, Vec<String>> =
            std::collections::HashMap::new();
        for task in repo.pending_frontier_tasks(limit as i64)? {
            if task.last_fail_at > cutoff && task.fail_count < 2 {
                continue;
            }
            by_domain
                .entry(task.domain)
                .or_default()
                .push(task.expression);
        }
        let mut out: Vec<SynthesisSource> = by_domain
            .into_iter()
            .map(|(domain, expressions)| SynthesisSource {
                domain,
                expressions: dedupe_expressions(expressions),
                source_kind: SynthesisSourceKind::AgedFrontier,
            })
            .filter(|source| !source.expressions.is_empty())
            .collect();
        out.sort_by(|a, b| {
            b.expressions
                .len()
                .cmp(&a.expressions.len())
                .then_with(|| a.domain.cmp(&b.domain))
        });
        Ok(out)
    }
}

fn build_synthesis_prompt(
    domain: &str,
    source_kind: &SynthesisSourceKind,
    synthesis_cases: &[String],
    existing_names: &[String],
) -> String {
    let existing = if existing_names.is_empty() {
        "none".to_string()
    } else {
        existing_names
            .iter()
            .take(40)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    };
    let cases = if synthesis_cases.is_empty() {
        domain_seed_examples(domain).join(", ")
    } else {
        synthesis_cases.join(", ")
    };
    match source_kind {
        SynthesisSourceKind::AgedFrontier => format!(
            "You are a symbolic AI system. In domain '{domain}', these cases from \
             'aged_frontier' indicate a missing reusable transform: [{cases}]. \
             Existing transforms already in the system (do not duplicate them): [{existing}]. \
             Prefer a transform that generalises across the cases rather than solving one exact string. \
             Reply in this exact format:\n\
             ID: <snake_case_id>\n\
             FAMILY: <transform family>\n\
             TRIGGER: <pattern description>\n\
             EFFECT: <what it does>\n\
             RATIONALE: <one sentence why>\n\
             ARITY: <integer arity>\n\
             LHS_JSON: <optional serialized Pattern JSON>\n\
             RHS_JSON: <optional serialized Pattern JSON>",
        ),
        SynthesisSourceKind::GroundedNoCandidate
        | SynthesisSourceKind::GroundedVerifierMismatch => format!(
            "You are an expert systems architect. In domain '{domain}', these grounded cases \
             indicate a missing causal mechanism: [{cases}]. Existing schemas: [{existing}]. \
             Extract exactly ONE reusable causal schema. Reply with JSON only, no markdown, no prose. \
             Required JSON shape:\n\
             {{\n\
               \"id\": \"<snake_case_id>\",\n\
               \"family\": \"causal_schema\",\n\
               \"cause\": \"<specific action or state>\",\n\
               \"effect\": \"<specific outcome>\",\n\
               \"mechanism\": \"<physical or logical reason>\",\n\
               \"invariants\": [\"<optional invariant>\", \"<optional invariant>\"],\n\
               \"evidence_kind\": \"<optional evidence kind>\"\n\
             }}",
        ),
    }
}

fn existing_transform_names(db: &Db) -> Result<Vec<String>> {
    let repo = LearnedTransformRepo::new(db);
    let mut names = repo
        .list_active()?
        .into_iter()
        .chain(repo.list_candidates()?.into_iter())
        .map(|row| row.transform_id)
        .collect::<Vec<_>>();
    names.extend(
        TransformSynthesizer::default()
            .load_specs(db)?
            .into_iter()
            .map(|spec| spec.id),
    );
    names.sort();
    names.dedup();
    Ok(names)
}

fn synthesis_examples(domain: &str, expressions: &[String]) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    let dynamic = expressions.iter().map(String::as_str);
    let seeds = domain_seed_examples(domain).iter().copied();
    for expr in dynamic.chain(seeds).take(12) {
        let expr = expr.trim();
        if expr.is_empty() {
            continue;
        }
        let key = expr.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(expr.to_string());
        }
        if out.len() >= 8 {
            break;
        }
    }
    out
}

fn domain_seed_examples(domain: &str) -> &'static [&'static str] {
    match domain {
        "algebra" | "mathematics" => &["x + 0", "x * 1", "x - x", "(x + y) + z"],
        "logic" => &["not not a", "a and true", "a or false", "not (a and b)"],
        "physics" => &["F = m * a", "p = m * v", "E = m * c * c"],
        "chemistry" => &["PV = nRT", "rate = k * A * B", "G = H - T * S"],
        "technology" | "code" => &[
            "A retry policy distinguishes transient vs deterministic failure",
            "A cache warms slowly after deploy",
            "A queue scales worker count with coordination cost",
        ],
        _ => &["x + 0", "x * 1", "not not a"],
    }
}

#[derive(Debug, Deserialize)]
struct GroundedCausalResponse {
    id: String,
    family: String,
    cause: String,
    effect: String,
    mechanism: String,
    #[serde(default)]
    invariants: Vec<String>,
    #[serde(default)]
    evidence_kind: Option<String>,
}

fn parse_synthesis_response(
    response: &str,
    domain: &str,
    source_kind: &SynthesisSourceKind,
    synthesis_cases: &[String],
) -> Result<SynthesizedTransformSpec> {
    if matches!(
        source_kind,
        SynthesisSourceKind::GroundedNoCandidate | SynthesisSourceKind::GroundedVerifierMismatch
    ) {
        let cleaned = strip_json_fence(response);
        if cleaned.contains("LHS_JSON:") || cleaned.contains("RHS_JSON:") {
            anyhow::bail!("grounded synthesis returned symbolic transform fields");
        }
        let grounded: GroundedCausalResponse = serde_json::from_str(&cleaned)?;
        if grounded.family.trim() != "causal_schema" {
            anyhow::bail!("grounded synthesis family must be causal_schema");
        }
        let cause = grounded.cause.trim();
        let effect = grounded.effect.trim();
        let mechanism = grounded.mechanism.trim();
        if cause.is_empty() || effect.is_empty() || mechanism.is_empty() || cause == effect {
            anyhow::bail!("grounded synthesis must provide distinct cause/effect/mechanism");
        }
        return Ok(SynthesizedTransformSpec {
            spec_kind: SynthesisSpecKind::GroundedCausalSchema,
            source_kind: source_kind.clone(),
            id: grounded.id.trim().to_string(),
            family: grounded.family.trim().to_string(),
            domain: domain.to_string(),
            description: format!("{cause} -> {effect} because {mechanism}"),
            trigger_pattern: cause.to_string(),
            expected_effect: effect.to_string(),
            llm_rationale: mechanism.to_string(),
            support_count: synthesis_cases.len().max(1),
            supporting_examples: synthesis_cases.to_vec(),
            status: SynthesisStatus::Proposed,
            created_at: chrono::Utc::now().to_rfc3339(),
            validation_score: 0.0,
            lhs_json: None,
            rhs_json: None,
            arity: default_arity(),
            cause: Some(cause.to_string()),
            mechanism: Some(mechanism.to_string()),
            invariants: grounded.invariants,
            evidence_kind: grounded.evidence_kind,
            rejection_reason: None,
            validated_at: None,
            promoted_at: None,
            eval_solved_baseline: None,
            eval_solved_after: None,
            grounded_eval_solved_baseline: None,
            grounded_eval_solved_after: None,
        });
    }

    let mut id = format!("synth_{domain}_{}", uuid_short());
    let mut family = format!("synthesized_{domain}");
    let mut trigger = String::from("unknown");
    let mut effect = String::from("unknown");
    let mut rationale = response.to_string();
    let mut lhs_json = None;
    let mut rhs_json = None;
    let mut arity = default_arity();

    for line in response.lines() {
        if let Some(rest) = line.strip_prefix("ID:") {
            id = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("FAMILY:") {
            family = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("TRIGGER:") {
            trigger = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("EFFECT:") {
            effect = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("RATIONALE:") {
            rationale = rest.trim().to_string();
        } else if let Some(rest) = line.strip_prefix("ARITY:") {
            arity = rest.trim().parse().unwrap_or_else(|_| default_arity());
        } else if let Some(rest) = line.strip_prefix("LHS_JSON:") {
            let v = rest.trim();
            if !v.is_empty() && v != "none" {
                lhs_json = Some(v.to_string());
            }
        } else if let Some(rest) = line.strip_prefix("RHS_JSON:") {
            let v = rest.trim();
            if !v.is_empty() && v != "none" {
                rhs_json = Some(v.to_string());
            }
        }
    }

    Ok(SynthesizedTransformSpec {
        spec_kind: SynthesisSpecKind::SymbolicTransform,
        source_kind: source_kind.clone(),
        id: id.clone(),
        family,
        domain: domain.to_string(),
        description: format!("{trigger} → {effect}"),
        trigger_pattern: trigger,
        expected_effect: effect,
        llm_rationale: rationale,
        support_count: synthesis_cases.len().max(1),
        supporting_examples: synthesis_cases.to_vec(),
        status: SynthesisStatus::Proposed,
        created_at: chrono::Utc::now().to_rfc3339(),
        validation_score: 0.0,
        lhs_json,
        rhs_json,
        arity,
        cause: None,
        mechanism: None,
        invariants: Vec::new(),
        evidence_kind: None,
        rejection_reason: None,
        validated_at: None,
        promoted_at: None,
        eval_solved_baseline: None,
        eval_solved_after: None,
        grounded_eval_solved_baseline: None,
        grounded_eval_solved_after: None,
    })
}

fn default_arity() -> i64 {
    1
}

fn compile_spec(spec: &SynthesizedTransformSpec) -> Result<InducedTransform> {
    if spec.spec_kind != SynthesisSpecKind::SymbolicTransform {
        anyhow::bail!("grounded causal schemas do not compile to induced transforms");
    }
    let lhs_json = spec
        .lhs_json
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing lhs_json"))?;
    let rhs_json = spec
        .rhs_json
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("missing rhs_json"))?;
    let lhs: Pattern = serde_json::from_str(lhs_json)?;
    let rhs: Pattern = serde_json::from_str(rhs_json)?;
    Ok(InducedTransform::new(
        format!("synth::{}", spec.id),
        spec.family.clone(),
        lhs,
        rhs,
        spec.validation_score.max(0.1),
    )
    .map_err(anyhow::Error::msg)?)
}

fn grounded_schema_complete(spec: &SynthesizedTransformSpec) -> bool {
    matches!(spec.spec_kind, SynthesisSpecKind::GroundedCausalSchema)
        && spec
            .cause
            .as_deref()
            .map(str::trim)
            .is_some_and(|v| !v.is_empty())
        && !spec.expected_effect.trim().is_empty()
        && spec
            .mechanism
            .as_deref()
            .map(str::trim)
            .is_some_and(|v| !v.is_empty())
}

fn strip_json_fence(response: &str) -> String {
    let trimmed = response.trim();
    if let Some(rest) = trimmed.strip_prefix("```json") {
        return rest.trim().trim_end_matches("```").trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("```") {
        return rest.trim().trim_end_matches("```").trim().to_string();
    }
    trimmed.to_string()
}

fn uuid_short() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let t = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    format!("{t:08x}")
}

fn synthesis_source_label(source_kind: &SynthesisSourceKind) -> &'static str {
    match source_kind {
        SynthesisSourceKind::GroundedNoCandidate => "grounded_no_candidate",
        SynthesisSourceKind::GroundedVerifierMismatch => "grounded_verifier_mismatch",
        SynthesisSourceKind::AgedFrontier => "aged_frontier",
    }
}

fn dedupe_expressions(expressions: Vec<String>) -> Vec<String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut out = Vec::new();
    for expression in expressions {
        let key = expression.trim().to_ascii_lowercase();
        if seen.insert(key) {
            out.push(expression);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use sare_memory::NewLearnedTransform;

    fn sample_spec(status: SynthesisStatus) -> SynthesizedTransformSpec {
        SynthesizedTransformSpec {
            spec_kind: SynthesisSpecKind::SymbolicTransform,
            source_kind: SynthesisSourceKind::AgedFrontier,
            id: "add_zero_synth".into(),
            family: "synthesized_algebra".into(),
            domain: "algebra".into(),
            description: "x + 0 -> x".into(),
            trigger_pattern: "x + 0".into(),
            expected_effect: "remove additive identity".into(),
            llm_rationale: "identity law".into(),
            support_count: 2,
            supporting_examples: vec!["x + 0".into(), "y + 0".into()],
            status,
            created_at: chrono::Utc::now().to_rfc3339(),
            validation_score: 0.2,
            lhs_json: Some(
                r#"{"Op":{"label":"+","children":[["lhs",{"Var":0}],["rhs",{"Leaf":{"kind":"constant","label":"0"}}]]}}"#
                    .into(),
            ),
            rhs_json: Some(r#"{"Var":0}"#.into()),
            arity: 1,
            cause: None,
            mechanism: None,
            invariants: vec![],
            evidence_kind: None,
            rejection_reason: None,
            validated_at: None,
            promoted_at: None,
            eval_solved_baseline: Some(12),
            eval_solved_after: Some(12),
            grounded_eval_solved_baseline: Some(4),
            grounded_eval_solved_after: Some(4),
        }
    }

    #[test]
    fn evaluate_pending_rejects_missing_patterns() {
        let db = Db::open_in_memory().unwrap();
        let synth = TransformSynthesizer;
        let mut spec = sample_spec(SynthesisStatus::Proposed);
        spec.lhs_json = None;
        synth.save_spec(&db, &spec, None).unwrap();

        let updated = synth.evaluate_pending_specs(&db).unwrap();
        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].status, SynthesisStatus::Rejected);
        assert!(updated[0]
            .rejection_reason
            .as_deref()
            .unwrap_or_default()
            .contains("compile failed"));
    }

    #[test]
    fn synthesis_prompt_includes_existing_transform_names_and_domain_seeds() {
        let db = Db::open_in_memory().unwrap();
        LearnedTransformRepo::new(&db)
            .insert(&NewLearnedTransform {
                transform_id: "candidate::cache_retry".into(),
                family: "technology".into(),
                lhs_json: "{}".into(),
                rhs_json: "{}".into(),
                arity: 1,
                estimated_delta: 0.2,
                status: "candidate".into(),
                support_count: 1,
                provenance_json: "{}".into(),
            })
            .unwrap();
        let existing = existing_transform_names(&db).unwrap();
        let prompt = build_synthesis_prompt(
            "technology",
            &SynthesisSourceKind::AgedFrontier,
            &synthesis_examples("technology", &[]),
            &existing,
        );
        assert!(prompt.contains("candidate::cache_retry"));
        assert!(prompt.contains("Existing transforms already in the system"));
        assert!(prompt.contains("A cache warms slowly after deploy"));
    }

    #[test]
    fn promote_validated_spec_loads_into_learned_registry() {
        let db = Db::open_in_memory().unwrap();
        let synth = TransformSynthesizer;
        let spec = sample_spec(SynthesisStatus::Validated);
        synth.save_spec(&db, &spec, None).unwrap();

        let promoted = synth.promote_validated_specs(&db).unwrap();
        assert_eq!(promoted.len(), 1);
        assert_eq!(promoted[0].status, SynthesisStatus::Promoted);
        assert_eq!(
            LearnedTransformRepo::new(&db).list_active().unwrap().len(),
            1
        );
    }

    #[test]
    fn aged_frontier_sources_only_include_old_or_repeated_frontier_items() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let now = Utc::now();
        repo.upsert_frontier_task(&sare_memory::FrontierTask {
            task_key: "frontier::fresh".into(),
            domain: "technology".into(),
            expression: "fresh retry".into(),
            source_kind: "hard_problem".into(),
            artifact_key: None,
            difficulty: 0.6,
            fail_count: 1,
            last_fail_at: now,
            next_retry_at: now - Duration::minutes(1),
            scaffold_level: 0,
            metadata: serde_json::Value::Null,
        })
        .unwrap();
        repo.upsert_frontier_task(&sare_memory::FrontierTask {
            task_key: "frontier::aged".into(),
            domain: "technology".into(),
            expression: "aged retry".into(),
            source_kind: "hard_problem".into(),
            artifact_key: None,
            difficulty: 0.6,
            fail_count: 2,
            last_fail_at: now - Duration::minutes(AGED_FRONTIER_MINUTES + 5),
            next_retry_at: now - Duration::minutes(1),
            scaffold_level: 1,
            metadata: serde_json::Value::Null,
        })
        .unwrap();

        let sources = TransformSynthesizer.aged_frontier_sources(&db, 8).unwrap();
        assert_eq!(sources.len(), 1);
        assert_eq!(sources[0].source_kind, SynthesisSourceKind::AgedFrontier);
        assert_eq!(sources[0].domain, "technology");
        assert_eq!(sources[0].expressions, vec!["aged retry".to_string()]);
    }

    #[test]
    fn evaluate_pending_records_symbolic_and_grounded_eval_counts() {
        let db = Db::open_in_memory().unwrap();
        let synth = TransformSynthesizer;
        let spec = sample_spec(SynthesisStatus::Proposed);
        synth.save_spec(&db, &spec, None).unwrap();

        let updated = synth.evaluate_pending_specs(&db).unwrap();
        assert_eq!(updated.len(), 1);
        assert!(updated[0].eval_solved_baseline.is_some());
        assert!(updated[0].eval_solved_after.is_some());
        assert!(updated[0].grounded_eval_solved_baseline.is_some());
        assert!(updated[0].grounded_eval_solved_after.is_some());
    }

    #[test]
    fn grounded_synthesizer_prompt_uses_causal_schema_format() {
        let prompt = build_synthesis_prompt(
            "technology",
            &SynthesisSourceKind::GroundedNoCandidate,
            &["A queue scales worker count with coordination cost".into()],
            &[],
        );
        assert!(prompt.contains("\"family\": \"causal_schema\""));
        assert!(prompt.contains("\"cause\""));
        assert!(!prompt.contains("LHS_JSON"));
    }

    #[test]
    fn aged_frontier_synthesizer_prompt_uses_symbolic_transform_format() {
        let prompt = build_synthesis_prompt(
            "algebra",
            &SynthesisSourceKind::AgedFrontier,
            &["x + 0".into()],
            &[],
        );
        assert!(prompt.contains("LHS_JSON"));
        assert!(prompt.contains("RHS_JSON"));
    }

    #[test]
    fn parse_synthesis_response_accepts_grounded_json_and_rejects_symbolic_fields() {
        let grounded = parse_synthesis_response(
            r#"{"id":"queue_depth_cause","family":"causal_schema","cause":"worker lag","effect":"queue depth rises","mechanism":"arrival rate exceeds service rate","invariants":["throughput_constrained"],"evidence_kind":"grounded_relation"}"#,
            "technology",
            &SynthesisSourceKind::GroundedVerifierMismatch,
            &["queue depth rises".into()],
        )
        .unwrap();
        assert_eq!(grounded.spec_kind, SynthesisSpecKind::GroundedCausalSchema);
        assert_eq!(grounded.family, "causal_schema");
        assert_eq!(grounded.cause.as_deref(), Some("worker lag"));
        assert!(parse_synthesis_response(
            "ID: bad\nLHS_JSON: {}\nRHS_JSON: {}",
            "technology",
            &SynthesisSourceKind::GroundedNoCandidate,
            &["queue depth rises".into()],
        )
        .is_err());
    }

    #[test]
    fn grounded_synthesis_validation_does_not_require_pattern_compile() {
        let db = Db::open_in_memory().unwrap();
        let synth = TransformSynthesizer;
        let spec = SynthesizedTransformSpec {
            spec_kind: SynthesisSpecKind::GroundedCausalSchema,
            source_kind: SynthesisSourceKind::GroundedVerifierMismatch,
            id: "queue_depth_cause".into(),
            family: "causal_schema".into(),
            domain: "technology".into(),
            description:
                "worker lag -> queue depth rises because arrival rate exceeds service rate".into(),
            trigger_pattern: "worker lag".into(),
            expected_effect: "queue depth rises".into(),
            llm_rationale: "arrival rate exceeds service rate".into(),
            support_count: 3,
            supporting_examples: vec!["worker lag increases queue depth".into()],
            status: SynthesisStatus::Proposed,
            created_at: chrono::Utc::now().to_rfc3339(),
            validation_score: 0.0,
            lhs_json: None,
            rhs_json: None,
            arity: 1,
            cause: Some("worker lag".into()),
            mechanism: Some("arrival rate exceeds service rate".into()),
            invariants: vec!["throughput_constrained".into()],
            evidence_kind: Some("grounded_relation".into()),
            rejection_reason: None,
            validated_at: None,
            promoted_at: None,
            eval_solved_baseline: None,
            eval_solved_after: None,
            grounded_eval_solved_baseline: None,
            grounded_eval_solved_after: None,
        };
        synth.save_spec(&db, &spec, None).unwrap();

        let updated = synth.evaluate_pending_specs(&db).unwrap();
        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].status, SynthesisStatus::Validated);
        assert!(updated[0].validation_score >= 0.58);
    }

    #[test]
    fn grounded_promoted_spec_creates_eval_verified_abstraction() {
        let db = Db::open_in_memory().unwrap();
        let synth = TransformSynthesizer;
        let spec = SynthesizedTransformSpec {
            spec_kind: SynthesisSpecKind::GroundedCausalSchema,
            source_kind: SynthesisSourceKind::GroundedNoCandidate,
            id: "queue_depth_cause".into(),
            family: "causal_schema".into(),
            domain: "technology".into(),
            description:
                "worker lag -> queue depth rises because arrival rate exceeds service rate".into(),
            trigger_pattern: "worker lag".into(),
            expected_effect: "queue depth rises".into(),
            llm_rationale: "arrival rate exceeds service rate".into(),
            support_count: 2,
            supporting_examples: vec!["worker lag increases queue depth".into()],
            status: SynthesisStatus::Validated,
            created_at: chrono::Utc::now().to_rfc3339(),
            validation_score: 0.74,
            lhs_json: None,
            rhs_json: None,
            arity: 1,
            cause: Some("worker lag".into()),
            mechanism: Some("arrival rate exceeds service rate".into()),
            invariants: vec!["throughput_constrained".into()],
            evidence_kind: Some("grounded_relation".into()),
            rejection_reason: None,
            validated_at: None,
            promoted_at: None,
            eval_solved_baseline: Some(1),
            eval_solved_after: Some(1),
            grounded_eval_solved_baseline: Some(1),
            grounded_eval_solved_after: Some(1),
        };
        synth.save_spec(&db, &spec, None).unwrap();

        let promoted = synth.promote_validated_specs(&db).unwrap();
        assert_eq!(promoted.len(), 1);
        let abstractions = AbstractionRepo::new(&db)
            .by_status(AbstractionStatus::EvalVerified, 8)
            .unwrap();
        assert_eq!(abstractions.len(), 1);
        assert_eq!(abstractions[0].kind, AbstractionKind::CausalSchema);
        assert_eq!(abstractions[0].origin, AbstractionOrigin::Synthesizer);
    }
}
