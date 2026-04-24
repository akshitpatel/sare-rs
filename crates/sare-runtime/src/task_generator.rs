use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};

use anyhow::Result;
use sare_ingest::{variants_for, WorldModelDelta};
use sare_memory::{
    AbstractionKind, AbstractionRepo, AbstractionStatus, ConceptFormationRepo, ConceptRule, Db,
    EpisodesRepo, LearningRepo, LearningTask, TransferDistance, WorldModelRepo,
};
use serde_json::json;

use crate::analogy::AnalogyEngine;
use crate::embeddings::EmbeddingsIndex;
use crate::hypothesis_engine::{HypothesisEngine, HypothesisProbeKind};
use crate::latent_memory::LatentMemory;
use crate::self_model::SelfModelSnapshot;
use crate::text_hygiene::{compact_artifact_probe_text, compact_grounded_claim};

/// InternalTaskGenerator handles the active "push" of learning tasks derived
/// from the system's own cognitive state.
pub struct InternalTaskGenerator;

const MAX_PENDING_CONCEPT_GENERALIZATION: i64 = 160;
const MAX_PENDING_UNCERTAINTY: i64 = 120;
const MAX_PENDING_TRANSFER: i64 = 64;
const MAX_PENDING_CONTRADICTION: i64 = 48;
const MAX_PENDING_GROUNDED_PER_DOMAIN: usize = 96;
const MAX_PENDING_GENERALIZATION_PER_DOMAIN: usize = 48;

impl InternalTaskGenerator {
    pub fn generate_from_candidate_verification(&self, db: &Db) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let Some(snapshot) = repo.latest_snapshot("candidate_verification")? else {
            return Ok(0);
        };

        let summary = snapshot
            .payload
            .get("summary")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let details = snapshot
            .payload
            .get("details")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let mut total = 0usize;

        let blocked_analogies = summary
            .get("analogies")
            .and_then(|v| v.get("blocked"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let verified_semantic_equivalences = summary
            .get("semantic_equivalences")
            .and_then(|v| v.get("verified"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let verified_explanations = summary
            .get("explanations")
            .and_then(|v| v.get("verified"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let verified_causal = summary
            .get("causal_claims")
            .and_then(|v| v.get("verified"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);
        let verified_procedures = summary
            .get("procedures")
            .and_then(|v| v.get("verified"))
            .and_then(serde_json::Value::as_u64)
            .unwrap_or(0);

        if blocked_analogies > 0 {
            total += self.generate_blocked_analogy_repairs(
                db,
                details
                    .get("blocked_analogies")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                blocked_analogies.min(4) as usize,
            )?;
        }
        if verified_semantic_equivalences > 0 {
            total += self.generate_verified_semantic_equivalence_tasks(
                db,
                details
                    .get("verified_semantic_equivalences")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                verified_semantic_equivalences.min(4) as usize,
            )?;
        }
        if verified_explanations > 0 {
            total += self.generate_verified_explanation_tasks(
                db,
                details
                    .get("verified_explanations")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                verified_explanations.min(4) as usize,
            )?;
        }
        if verified_causal > 0 {
            total += self.generate_verified_causal_probes(
                db,
                details
                    .get("verified_causal_claims")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                verified_causal.min(4) as usize,
            )?;
        }
        if verified_procedures > 0 {
            total += self.generate_verified_procedure_tasks(
                db,
                details
                    .get("verified_procedures")
                    .and_then(serde_json::Value::as_array)
                    .cloned()
                    .unwrap_or_default(),
                verified_procedures.min(4) as usize,
            )?;
        }

        Ok(total)
    }

    pub fn generate_from_hypothesis_feedback(&self, db: &Db, spawn_count: usize) -> Result<usize> {
        if spawn_count == 0 {
            return Ok(0);
        }
        let repo = LearningRepo::new(db);
        let Some(snapshot) = repo.latest_snapshot("hypothesis_feedback")? else {
            return Ok(0);
        };
        let events = snapshot
            .payload
            .get("events")
            .and_then(serde_json::Value::as_array)
            .cloned()
            .unwrap_or_default();
        if events.is_empty() {
            return Ok(0);
        }

        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_count.saturating_mul(2));
        if available_budget == 0 {
            return Ok(0);
        }

        let mut created = 0usize;
        let mut seen_domains = HashSet::new();
        for event in events {
            let solved = event
                .get("solved")
                .and_then(serde_json::Value::as_bool)
                .unwrap_or(false);
            if solved {
                continue;
            }
            let Some(domain) = event.get("domain").and_then(serde_json::Value::as_str) else {
                continue;
            };
            if !seen_domains.insert(domain.to_string()) {
                continue;
            }
            let target_domain = if symbolic_bias_domain(domain) {
                pick_non_symbolic_neighbor(db, domain).unwrap_or_else(|| "knowledge".to_string())
            } else {
                diversify_domains(&[
                    domain.to_string(),
                    "knowledge".to_string(),
                    "code".to_string(),
                ])
                .into_iter()
                .find(|candidate| candidate != domain)
                .unwrap_or_else(|| "knowledge".to_string())
            };
            for seed in candidate_expressions_for_domain(db, &target_domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "hypothesis-followup::{}::{}::{}",
                        domain,
                        target_domain,
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!("hypothesis_followup::{}::{}", domain, target_domain),
                    suite_name: format!("hypothesis_followup::{}->{}", domain, target_domain),
                    priority: 2.45,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "hypothesis_followup",
                        "source_domain": domain,
                        "target_domain_family": domain_family(&seed.domain),
                        "source_domain_family": domain_family(domain),
                        "generalization_target": seed.origin,
                        "mutation_family": seed.mutation_family,
                    }),
                })?;
                created += 1;
                break;
            }
            if created >= available_budget {
                break;
            }
        }

        Ok(created)
    }

    pub fn generate_from_contradictions(
        &self,
        db: &Db,
        domain: &str,
        conflicts: &[(String, String)],
        spawn_count: usize,
    ) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "contradiction_probe", MAX_PENDING_CONTRADICTION);
        if available_budget == 0 {
            return Ok(0);
        }
        let seeds = candidate_expressions_for_domain(db, domain, spawn_count.max(conflicts.len()))?;
        let mut count = 0;

        for ((left, right), seed) in conflicts.iter().zip(seeds.into_iter()) {
            if count >= available_budget {
                break;
            }
            repo.upsert_learning_task(&LearningTask {
                task_key: format!(
                    "probe::contradiction::{}::{}::{}",
                    left,
                    right,
                    stable_token(&seed.expression)
                ),
                domain: seed.domain.clone(),
                expression: seed.expression.clone(),
                source_kind: "contradiction_probe".into(),
                artifact_key: format!("contradiction::{}::{}::{}", seed.domain, left, right),
                suite_name: "world_model_validation".into(),
                priority: 2.5,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "contradiction_probe",
                    "source_belief": left,
                    "source_belief_right": right,
                    "conflict_pair": [left, right],
                    "generalization_target": seed.origin,
                    "mutation_family": seed.mutation_family,
                    "target_domain": seed.domain,
                }),
            })?;
            count += 1;
        }
        Ok(count)
    }

    pub fn generate_from_promotions(
        &self,
        db: &Db,
        promoted_keys: &[String],
        spawn_per_promotion: usize,
    ) -> Result<usize> {
        if spawn_per_promotion == 0 {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let available_budget = remaining_generation_budget(
            &repo,
            "concept_generalization",
            MAX_PENDING_CONCEPT_GENERALIZATION,
        );
        if available_budget == 0 {
            return Ok(0);
        }
        let concept_repo = ConceptFormationRepo::new(db);
        let concept_scores = concept_repo.concept_scores(200)?;
        let split_suggestions = concept_repo.split_suggestions(200)?;
        let merge_suggestions = concept_repo.merge_suggestions(200)?;
        let all_concepts = concept_repo.top_concepts(200)?;
        let episodes = EpisodesRepo::new(db).recent_successes(300)?;
        let mut count = 0;

        for promoted in promoted_keys {
            let matching: Vec<_> = all_concepts
                .iter()
                .filter(|concept| {
                    concept.concept_name == *promoted
                        || concept.transform_chain.iter().any(|step| step == promoted)
                })
                .take(2)
                .cloned()
                .collect();

            for concept in matching {
                let concept_strength = concept_scores
                    .iter()
                    .find(|score| {
                        score.domain == concept.domain && score.concept_name == concept.concept_name
                    })
                    .map(|score| score.strength)
                    .unwrap_or(0.0);
                if concept_strength < 0.35 {
                    continue;
                }
                concept_repo.set_concept_state(
                    &concept.domain,
                    &concept.concept_name,
                    "generalizing",
                )?;
                let transfer_score = concept_scores
                    .iter()
                    .find(|score| {
                        score.domain == concept.domain && score.concept_name == concept.concept_name
                    })
                    .map(|score| score.transfer_score)
                    .unwrap_or(0.0);
                let representation_score = concept_scores
                    .iter()
                    .find(|score| {
                        score.domain == concept.domain && score.concept_name == concept.concept_name
                    })
                    .map(|score| score.representation_score)
                    .unwrap_or(0.0);
                let mut spawned = 0usize;
                let concept_budget = (((spawn_per_promotion as f64) * (0.5 + concept_strength))
                    .round() as usize)
                    .min(available_budget.saturating_sub(count))
                    .max(1);
                if concept_budget == 0 {
                    break;
                }
                let mut used_target_domains = HashSet::new();
                let broad_budget = if symbolic_bias_domain(&concept.domain) {
                    concept_budget.max(2).saturating_mul(3) / 4
                } else {
                    concept_budget.div_ceil(2)
                }
                .min(concept_budget);
                if broad_budget > 0 {
                    let cross_repr_spawned = self.generate_cross_representation_transfer_probes(
                        db,
                        &concept,
                        &mut used_target_domains,
                        broad_budget,
                    )?;
                    spawned += cross_repr_spawned;
                    count += cross_repr_spawned;
                }
                if spawned < broad_budget {
                    let semantic_spawned = self.generate_semantic_transfer_probes(
                        db,
                        &concept,
                        &mut used_target_domains,
                        broad_budget.saturating_sub(spawned),
                    )?;
                    spawned += semantic_spawned;
                    count += semantic_spawned;
                }
                let transfer_spawned =
                    self.generate_transfer_probes(db, &concept, (concept_budget / 2).max(1))?;
                spawned += transfer_spawned;
                count += transfer_spawned;
                let abstraction_wins = if symbolic_bias_domain(&concept.domain) {
                    strong_cross_representation_signal(
                        &concept.domain,
                        transfer_score,
                        representation_score,
                        used_target_domains.len(),
                        spawned,
                    )
                } else {
                    strong_cross_representation_signal(
                        &concept.domain,
                        transfer_score,
                        representation_score,
                        used_target_domains.len(),
                        spawned,
                    ) || spawned >= broad_budget.max(1)
                        || (transfer_score >= 0.7 && representation_score >= 0.72)
                };
                let local_budget = local_mutation_budget(
                    &concept.domain,
                    concept_strength,
                    transfer_score,
                    representation_score,
                    if abstraction_wins {
                        concept_budget.saturating_sub(spawned)
                    } else {
                        0
                    },
                );
                if local_budget > 0 {
                    let mut local_spawned = 0usize;
                    for episode in episodes.iter().filter(|episode| {
                        episode.domain == concept.domain
                            && episode.transforms.iter().any(|step| {
                                concept.transform_chain.iter().any(|known| known == step)
                            })
                    }) {
                        for variant in variants_for(&episode.domain, &episode.problem) {
                            if local_spawned >= local_budget {
                                break;
                            }
                            repo.upsert_learning_task(&LearningTask {
                                task_key: format!(
                                    "gen::promotion::{}::{}",
                                    concept.concept_name,
                                    stable_token(&variant)
                                ),
                                domain: episode.domain.clone(),
                                expression: variant.clone(),
                                source_kind: "concept_generalization".into(),
                                artifact_key: format!(
                                    "promotion::{}::{}",
                                    concept.domain, concept.concept_name
                                ),
                                suite_name: "concept_stress_test".into(),
                                priority: 2.2,
                                heldout: true,
                                status: "pending".into(),
                                attempts: 0,
                                successes: 0,
                                last_result: json!({
                                    "generator_kind": "concept_generalization",
                                    "source_concept": concept.concept_name,
                                    "generalization_target": episode.problem,
                                    "mutation_family": mutation_family(&episode.problem, &variant),
                                    "origin_domain": concept.domain,
                                    "transfer_score": transfer_score,
                                    "representation_score": representation_score,
                                }),
                            })?;
                            local_spawned += 1;
                            spawned += 1;
                            count += 1;
                        }
                        if local_spawned >= local_budget {
                            break;
                        }
                    }
                }
                if count >= available_budget {
                    break;
                }
            }
            if count >= available_budget {
                break;
            }
        }

        count += self.generate_from_split_merge_signals(
            db,
            &split_suggestions,
            &merge_suggestions,
            available_budget.saturating_sub(count),
        )?;

        Ok(count)
    }

    pub fn generate_from_surprise(
        &self,
        db: &Db,
        domain: &str,
        surprise: f64,
        spawn_count: usize,
    ) -> Result<usize> {
        if surprise <= 0.0 || spawn_count == 0 {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "uncertainty_reduction", MAX_PENDING_UNCERTAINTY);
        if available_budget == 0 {
            return Ok(0);
        }
        let mut count = 0;
        for seed in candidate_expressions_for_domain(db, domain, spawn_count.min(available_budget))?
        {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!(
                    "probe::surprise::{}::{}",
                    seed.domain,
                    stable_token(&seed.expression)
                ),
                domain: seed.domain.clone(),
                expression: seed.expression.clone(),
                source_kind: "uncertainty_reduction".into(),
                artifact_key: format!("surprise::{}::{}", seed.domain, stable_token(&seed.origin)),
                suite_name: "domain_exploration".into(),
                priority: 1.5 + (surprise * 0.1),
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "uncertainty_reduction",
                    "observed_surprise": surprise,
                    "generalization_target": seed.origin,
                    "mutation_family": seed.mutation_family,
                }),
            })?;
            count += 1;
            if count >= available_budget {
                break;
            }
        }
        Ok(count)
    }

    pub fn tick_generation(
        &self,
        db: &Db,
        self_model: &SelfModelSnapshot,
        wm_delta: &WorldModelDelta,
        promoted_keys: &[String],
        spawn_per_promotion: usize,
        surprise_spawn_count: usize,
    ) -> Result<usize> {
        let mut total = self.generate_from_candidate_verification(db)?;
        total += self.generate_from_transfer_opportunities(db, surprise_spawn_count.max(2))?;

        if !wm_delta.contradictions_found.is_empty() {
            for domain in affected_domains(self_model, wm_delta) {
                total += self.generate_from_contradictions(
                    db,
                    &domain,
                    &wm_delta.contradictions_found,
                    surprise_spawn_count.max(1),
                )?;
            }
        }

        if wm_delta.surprise_score > 0.0
            || !wm_delta.beliefs_weakened.is_empty()
            || wm_delta.facts_added > 0
        {
            for domain in affected_domains(self_model, wm_delta) {
                total += self.generate_from_surprise(
                    db,
                    &domain,
                    wm_delta
                        .surprise_score
                        .max(1.0 + wm_delta.magnitude() * 0.1),
                    surprise_spawn_count,
                )?;
            }
        }

        total += self.generate_from_hypotheses(
            db,
            &affected_domains(self_model, wm_delta),
            wm_delta,
            surprise_spawn_count.max(2),
        )?;
        total += self.generate_world_model_repair_tasks(
            db,
            &affected_domains(self_model, wm_delta),
            wm_delta,
            surprise_spawn_count.max(2),
        )?;

        if !promoted_keys.is_empty() {
            total += self.generate_from_promotions(db, promoted_keys, spawn_per_promotion)?;
        }

        total +=
            self.generate_distribution_shift_probes(db, self_model, surprise_spawn_count.max(2))?;
        total += self.generate_cross_representation_followups(
            db,
            self_model,
            surprise_spawn_count.max(2),
        )?;

        for score in &self_model.weak_domains {
            if score.solve_rate < 0.4 {
                total +=
                    self.generate_from_surprise(db, &score.domain, 3.0, surprise_spawn_count)?;
            }
        }

        total += self.generate_from_hypothesis_feedback(db, surprise_spawn_count)?;
        total += self.generate_from_semantic_memory(db, self_model, surprise_spawn_count)?;
        total += self.generate_from_latent_memory(db, self_model, surprise_spawn_count)?;

        Ok(total)
    }

    pub fn generate_from_transfer_opportunities(
        &self,
        db: &Db,
        spawn_count: usize,
    ) -> Result<usize> {
        if spawn_count == 0 {
            return Ok(0);
        }
        let abstraction_repo = AbstractionRepo::new(db);
        let abstractions = abstraction_repo.by_status(AbstractionStatus::EvalVerified, 64)?;

        let analogy = AnalogyEngine::load_or_default(db)?;
        let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
        let latent = LatentMemory::load(db)
            .ok()
            .filter(|memory| !memory.prototypes.is_empty())
            .unwrap_or_else(|| LatentMemory::rebuild_from_memory(db, 2_000).unwrap_or_default());

        let mut projected = 0usize;
        for abstraction in abstractions
            .iter()
            .take(spawn_count.saturating_mul(4).max(8))
        {
            let opportunities = analogy.project_from_abstraction(abstraction, &embeddings, &latent);
            if opportunities.is_empty() {
                continue;
            }
            let mut projected_any = false;
            for opportunity in opportunities.into_iter().take(3) {
                abstraction_repo.upsert_transfer(&opportunity)?;
                projected += 1;
                projected_any = true;
            }
            if projected_any {
                let mut updated = abstraction.clone();
                if updated.status == AbstractionStatus::EvalVerified {
                    updated.status = AbstractionStatus::TransferQueued;
                    abstraction_repo.upsert(&updated)?;
                }
            }
        }

        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_count.saturating_mul(2).max(2));
        if available_budget == 0 {
            return Ok(0);
        }
        let pending_ops = abstraction_repo.pending_transfer(96)?;
        let pending_transfer_tasks = repo.pending_tasks_by_source("transfer_probe", 512)?;
        let mut per_abstraction = HashMap::<String, usize>::new();
        let mut per_abstraction_distance = HashMap::<(String, String), usize>::new();
        let mut per_target_domain = HashMap::<String, usize>::new();
        let mut per_distance = HashMap::<String, usize>::new();
        let mut per_domain_pair = HashMap::<String, usize>::new();
        let mut abstraction_target_pairs = HashSet::<String>::new();
        let mut existing_expressions = HashSet::<String>::new();
        for task in &pending_transfer_tasks {
            if let Some(artifact_key) = task.artifact_key.strip_prefix("abstraction_transfer::") {
                let mut parts = artifact_key.rsplitn(3, "::");
                let distance = parts.next();
                let target_domain = parts.next();
                let abstraction_id = parts.next();
                if let (Some(target_domain), Some(abstraction_id)) = (target_domain, abstraction_id)
                {
                    *per_abstraction
                        .entry(abstraction_id.to_string())
                        .or_default() += 1;
                    *per_target_domain
                        .entry(target_domain.to_string())
                        .or_default() += 1;
                    if let Some(distance) = distance {
                        *per_distance.entry(distance.to_string()).or_default() += 1;
                        *per_abstraction_distance
                            .entry((abstraction_id.to_string(), distance.to_string()))
                            .or_default() += 1;
                    }
                    abstraction_target_pairs.insert(format!("{abstraction_id}::{target_domain}"));
                }
            }
            if let (Some(source_domain), Some(target_domain)) = (
                task.last_result
                    .get("source_domain")
                    .and_then(|v| v.as_str()),
                task.last_result
                    .get("target_domain")
                    .and_then(|v| v.as_str()),
            ) {
                *per_domain_pair
                    .entry(format!("{source_domain}::{target_domain}"))
                    .or_default() += 1;
            }
            existing_expressions.insert(format!("{}::{}", task.domain, task.expression));
        }

        let mut pending_ops = pending_ops;
        pending_ops.sort_by(|a, b| {
            transfer_distance_priority(&b.distance)
                .cmp(&transfer_distance_priority(&a.distance))
                .then_with(|| {
                    a.target_domain
                        .cmp(&b.target_domain)
                        .then_with(|| a.abstraction_id.cmp(&b.abstraction_id))
                })
                .then_with(|| {
                    b.confidence
                        .partial_cmp(&a.confidence)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
        });

        let mut created = 0usize;
        let mut emitted = Vec::new();
        for opportunity in pending_ops {
            if created >= available_budget {
                break;
            }
            if per_abstraction
                .get(&opportunity.abstraction_id)
                .copied()
                .unwrap_or(0)
                >= 2
            {
                continue;
            }
            let distance_key = transfer_distance_label(&opportunity.distance).to_string();
            if per_abstraction_distance
                .get(&(opportunity.abstraction_id.clone(), distance_key.clone()))
                .copied()
                .unwrap_or(0)
                >= 1
            {
                continue;
            }
            if per_target_domain
                .get(&opportunity.target_domain)
                .copied()
                .unwrap_or(0)
                >= MAX_PENDING_GENERALIZATION_PER_DOMAIN
            {
                continue;
            }
            let domain_pair_key = format!(
                "{}::{}",
                opportunity.source_domain, opportunity.target_domain
            );
            if per_domain_pair.get(&domain_pair_key).copied().unwrap_or(0) >= 1 {
                continue;
            }
            if transfer_distance_saturated(&per_distance, &opportunity.distance) {
                continue;
            }
            let abstraction_target_key = format!(
                "{}::{}",
                opportunity.abstraction_id, opportunity.target_domain
            );
            if abstraction_target_pairs.contains(&abstraction_target_key) {
                continue;
            }
            if !can_queue_source_domain_task(
                &repo,
                "transfer_probe",
                &opportunity.target_domain,
                MAX_PENDING_GENERALIZATION_PER_DOMAIN,
            )? {
                continue;
            }
            let Some(abstraction) = abstraction_repo.get(&opportunity.abstraction_id)? else {
                continue;
            };
            let Some(task) = build_abstraction_transfer_task(
                db,
                &existing_expressions,
                &abstraction,
                &opportunity,
            )?
            else {
                continue;
            };
            repo.upsert_learning_task(&task)?;
            existing_expressions.insert(format!("{}::{}", task.domain, task.expression));
            *per_abstraction
                .entry(opportunity.abstraction_id.clone())
                .or_default() += 1;
            *per_target_domain
                .entry(opportunity.target_domain.clone())
                .or_default() += 1;
            *per_distance.entry(distance_key.clone()).or_default() += 1;
            *per_abstraction_distance
                .entry((opportunity.abstraction_id.clone(), distance_key))
                .or_default() += 1;
            *per_domain_pair.entry(domain_pair_key).or_default() += 1;
            abstraction_target_pairs.insert(abstraction_target_key);
            emitted.push(json!({
                "abstraction_id": opportunity.abstraction_id,
                "target_domain": opportunity.target_domain,
                "distance": format!("{:?}", opportunity.distance).to_ascii_lowercase(),
                "task_key": task.task_key,
            }));
            created += 1;
        }

        if projected > 0 || created > 0 {
            repo.save_snapshot(
                "transfer_opportunity_generation",
                &json!({
                    "projected": projected,
                    "created": created,
                    "items": emitted,
                }),
            )?;
        }

        Ok(created)
    }

    fn generate_from_hypotheses(
        &self,
        db: &Db,
        domains: &[String],
        wm_delta: &WorldModelDelta,
        spawn_count: usize,
    ) -> Result<usize> {
        if spawn_count == 0 {
            return Ok(0);
        }

        let engine = HypothesisEngine;
        let probes = engine.propose(db, domains, wm_delta, spawn_count)?;
        if probes.is_empty() {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let contradiction_budget =
            remaining_generation_budget(&repo, "contradiction_probe", MAX_PENDING_CONTRADICTION);
        let uncertainty_budget =
            remaining_generation_budget(&repo, "uncertainty_reduction", MAX_PENDING_UNCERTAINTY);

        let mut contradiction_used = 0usize;
        let mut uncertainty_used = 0usize;
        let mut created = 0usize;
        let mut emitted = Vec::new();

        for probe in probes {
            match probe.kind {
                HypothesisProbeKind::ContradictionResolution => {
                    if contradiction_used >= contradiction_budget {
                        continue;
                    }
                    for seed in candidate_expressions_for_domain(db, &probe.domain, 1)? {
                        repo.upsert_learning_task(&LearningTask {
                            task_key: format!(
                                "hypothesis::contra::{}::{}",
                                stable_token(&probe.focus_key),
                                stable_token(&seed.expression)
                            ),
                            domain: seed.domain.clone(),
                            expression: seed.expression.clone(),
                            source_kind: "contradiction_probe".into(),
                            artifact_key: format!(
                                "hypothesis::contradiction::{}::{}",
                                probe.domain,
                                stable_token(&probe.focus_key)
                            ),
                            suite_name: "hypothesis_resolution".into(),
                            priority: probe.priority,
                            heldout: true,
                            status: "pending".into(),
                            attempts: 0,
                            successes: 0,
                            last_result: json!({
                                "generator_kind": "hypothesis_probe",
                                "probe_kind": "contradiction_resolution",
                                "source_belief": probe.focus_key,
                                "source_belief_right": probe.counterpart,
                                "rationale": probe.rationale,
                                "generalization_target": seed.origin,
                                "mutation_family": seed.mutation_family,
                            }),
                        })?;
                        emitted.push(json!({
                            "domain": probe.domain,
                            "kind": "contradiction_resolution",
                            "focus_key": probe.focus_key,
                            "counterpart": probe.counterpart,
                            "priority": probe.priority,
                        }));
                        contradiction_used += 1;
                        created += 1;
                    }
                }
                HypothesisProbeKind::BeliefStressTest
                | HypothesisProbeKind::CausalMechanismTest => {
                    if uncertainty_used >= uncertainty_budget {
                        continue;
                    }
                    for seed in candidate_expressions_for_domain(db, &probe.domain, 1)? {
                        repo.upsert_learning_task(&LearningTask {
                            task_key: format!(
                                "hypothesis::uncertainty::{}::{}",
                                stable_token(&probe.focus_key),
                                stable_token(&seed.expression)
                            ),
                            domain: seed.domain.clone(),
                            expression: seed.expression.clone(),
                            source_kind: "uncertainty_reduction".into(),
                            artifact_key: format!(
                                "hypothesis::{}::{}",
                                match probe.kind {
                                    HypothesisProbeKind::BeliefStressTest => "belief",
                                    HypothesisProbeKind::CausalMechanismTest => "causal",
                                    HypothesisProbeKind::ContradictionResolution => "contradiction",
                                },
                                stable_token(&probe.focus_key)
                            ),
                            suite_name: "hypothesis_validation".into(),
                            priority: probe.priority,
                            heldout: true,
                            status: "pending".into(),
                            attempts: 0,
                            successes: 0,
                            last_result: json!({
                                "generator_kind": "hypothesis_probe",
                                "probe_kind": match probe.kind {
                                    HypothesisProbeKind::BeliefStressTest => "belief_stress_test",
                                    HypothesisProbeKind::CausalMechanismTest => "causal_mechanism_test",
                                    HypothesisProbeKind::ContradictionResolution => "contradiction_resolution",
                                },
                                "source_belief": probe.focus_key,
                                "source_effect": probe.counterpart,
                                "rationale": probe.rationale,
                                "generalization_target": seed.origin,
                                "mutation_family": seed.mutation_family,
                            }),
                        })?;
                        emitted.push(json!({
                            "domain": probe.domain,
                            "kind": match probe.kind {
                                HypothesisProbeKind::BeliefStressTest => "belief_stress_test",
                                HypothesisProbeKind::CausalMechanismTest => "causal_mechanism_test",
                                HypothesisProbeKind::ContradictionResolution => "contradiction_resolution",
                            },
                            "focus_key": probe.focus_key,
                            "counterpart": probe.counterpart,
                            "priority": probe.priority,
                        }));
                        uncertainty_used += 1;
                        created += 1;
                    }
                }
            }
        }

        repo.save_snapshot(
            "hypothesis_generation",
            &json!({
                "domains": domains,
                "created": created,
                "contradiction_probes": contradiction_used,
                "uncertainty_probes": uncertainty_used,
                "probes": emitted,
            }),
        )?;

        Ok(created)
    }

    fn generate_world_model_repair_tasks(
        &self,
        db: &Db,
        domains: &[String],
        wm_delta: &WorldModelDelta,
        spawn_count: usize,
    ) -> Result<usize> {
        if spawn_count == 0 || domains.is_empty() {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let world_repo = WorldModelRepo::new(db);
        let grounded_budget =
            remaining_generation_budget(&repo, "grounded_review", MAX_PENDING_UNCERTAINTY)
                .min(spawn_count);
        let uncertainty_budget =
            remaining_generation_budget(&repo, "uncertainty_reduction", MAX_PENDING_UNCERTAINTY)
                .min(spawn_count.saturating_mul(2));
        if grounded_budget == 0 && uncertainty_budget == 0 {
            return Ok(0);
        }

        let mut grounded_created = 0usize;
        let mut uncertainty_created = 0usize;
        let mut emitted = Vec::new();

        for domain in domains {
            let gap = world_repo.causal_gap_report(domain)?;
            let touched_by_delta = wm_delta.domains_affected.iter().any(|d| d == domain)
                || !wm_delta.beliefs_weakened.is_empty()
                || !wm_delta.contradictions_found.is_empty();
            let structural_pressure = gap.gap_score >= 0.35
                || gap.mirrored_belief_ratio >= 0.35
                || gap.unsupported_facts > 0
                || gap.weak_causal_links > 0
                || touched_by_delta;
            if !structural_pressure {
                continue;
            }

            if grounded_created < grounded_budget
                && can_queue_source_domain_task(
                    &repo,
                    "grounded_review",
                    domain,
                    MAX_PENDING_GROUNDED_PER_DOMAIN,
                )?
            {
                for belief in world_repo.beliefs_by_domain(domain)?.into_iter() {
                    if grounded_created >= grounded_budget {
                        break;
                    }
                    let mirrored = belief.strength.starts_with("bootstrap_hypothesis_from_")
                        || belief.strength.starts_with("seeded_from_");
                    if !mirrored && belief.evidence_against == 0 && belief.confidence >= 0.62 {
                        continue;
                    }
                    let Some(expression) = belief_probe_expression(
                        domain,
                        &belief.subject,
                        &belief.predicate,
                        &belief.value,
                    ) else {
                        continue;
                    };
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "world-model::belief::{}::{}",
                            stable_token(domain),
                            stable_token(&belief.key)
                        ),
                        domain: domain.clone(),
                        expression,
                        source_kind: "grounded_review".into(),
                        artifact_key: format!("world_model::belief::{}", stable_token(&belief.key)),
                        suite_name: "world_model_repair".into(),
                        priority: 2.2 + gap.gap_score.min(0.5) + gap.mirrored_belief_ratio.min(0.4),
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "world_model_repair",
                            "repair_kind": "belief_grounding",
                            "belief_key": belief.key,
                            "gap_score": gap.gap_score,
                            "mirrored_belief_ratio": gap.mirrored_belief_ratio,
                            "unsupported_facts": gap.unsupported_facts,
                            "weak_causal_links": gap.weak_causal_links,
                        }),
                    })?;
                    grounded_created += 1;
                    emitted.push(json!({
                        "domain": domain,
                        "kind": "belief_grounding",
                        "key": belief.key,
                    }));
                }
            }

            if grounded_created < grounded_budget
                && can_queue_source_domain_task(
                    &repo,
                    "grounded_review",
                    domain,
                    MAX_PENDING_GROUNDED_PER_DOMAIN,
                )?
            {
                for fact in world_repo.facts_by_domain(domain)?.into_iter() {
                    if grounded_created >= grounded_budget || gap.unsupported_facts <= 0 {
                        break;
                    }
                    let Some(expression) =
                        fact_probe_expression(domain, &fact.subject, &fact.predicate, &fact.value)
                    else {
                        continue;
                    };
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "world-model::fact::{}::{}",
                            stable_token(domain),
                            stable_token(&fact.key)
                        ),
                        domain: domain.clone(),
                        expression,
                        source_kind: "grounded_review".into(),
                        artifact_key: format!("world_model::fact::{}", stable_token(&fact.key)),
                        suite_name: "world_model_repair".into(),
                        priority: 2.0 + gap.gap_score.min(0.45),
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "world_model_repair",
                            "repair_kind": "fact_grounding",
                            "fact_key": fact.key,
                            "gap_score": gap.gap_score,
                            "unsupported_facts": gap.unsupported_facts,
                        }),
                    })?;
                    grounded_created += 1;
                    emitted.push(json!({
                        "domain": domain,
                        "kind": "fact_grounding",
                        "key": fact.key,
                    }));
                }
            }

            if uncertainty_created < uncertainty_budget
                && can_queue_source_domain_task(
                    &repo,
                    "uncertainty_reduction",
                    domain,
                    MAX_PENDING_GROUNDED_PER_DOMAIN,
                )?
            {
                for link in world_repo.causal_links_for_domain(domain)?.into_iter() {
                    if uncertainty_created >= uncertainty_budget {
                        break;
                    }
                    if link.confidence >= 0.8 && link.evidence_count >= 3 {
                        continue;
                    }
                    let Some(expression) =
                        causal_probe_expression(domain, &link.cause, &link.effect)
                    else {
                        continue;
                    };
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "world-model::causal::{}::{}",
                            stable_token(domain),
                            stable_token(&format!("{}->{}", link.cause, link.effect))
                        ),
                        domain: domain.clone(),
                        expression,
                        source_kind: "uncertainty_reduction".into(),
                        artifact_key: format!(
                            "world_model::causal::{}",
                            stable_token(&format!("{}->{}", link.cause, link.effect))
                        ),
                        suite_name: "world_model_repair".into(),
                        priority: 2.1 + gap.gap_score.min(0.5) + (0.8 - link.confidence).max(0.0),
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "world_model_repair",
                            "repair_kind": "causal_mechanism",
                            "cause": link.cause,
                            "effect": link.effect,
                            "gap_score": gap.gap_score,
                            "weak_causal_links": gap.weak_causal_links,
                            "mirrored_belief_ratio": gap.mirrored_belief_ratio,
                        }),
                    })?;
                    uncertainty_created += 1;
                    emitted.push(json!({
                        "domain": domain,
                        "kind": "causal_mechanism",
                        "cause": link.cause,
                        "effect": link.effect,
                    }));
                }
            }
        }

        let created = grounded_created + uncertainty_created;
        if created > 0 {
            repo.save_snapshot(
                "world_model_repair_generation",
                &json!({
                    "domains": domains,
                    "created": created,
                    "grounded_repairs": grounded_created,
                    "uncertainty_repairs": uncertainty_created,
                    "items": emitted,
                }),
            )?;
        }

        Ok(created)
    }

    fn generate_distribution_shift_probes(
        &self,
        db: &Db,
        self_model: &SelfModelSnapshot,
        limit: usize,
    ) -> Result<usize> {
        if limit == 0 {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(limit.saturating_mul(2));
        if available_budget == 0 {
            return Ok(0);
        }

        let mut episodes = EpisodesRepo::new(db).recent_successes((limit * 12).max(48) as i64)?;
        episodes.sort_by(|a, b| {
            episode_generalization_priority(self_model, b)
                .partial_cmp(&episode_generalization_priority(self_model, a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut created = 0usize;
        let mut seen = HashSet::new();
        let mut emitted = Vec::new();
        for episode in episodes {
            let Some(seed_expression) = canonical_followup_seed(&episode.problem) else {
                continue;
            };
            for variant in distribution_shift_variants(db, &episode.domain, &seed_expression) {
                if created >= available_budget {
                    break;
                }
                let signature = format!("{}::{}", variant.domain, variant.expression);
                if !seen.insert(signature) {
                    continue;
                }
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "distribution-shift::{}::{}",
                        stable_token(&seed_expression),
                        stable_token(&variant.expression)
                    ),
                    domain: variant.domain.clone(),
                    expression: variant.expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!(
                        "distribution_shift::{}::{}",
                        episode.domain,
                        stable_token(&seed_expression)
                    ),
                    suite_name: format!("distribution_shift::{}", episode.domain),
                    priority: 2.15 + variant.priority_bonus,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "distribution_shift_probe",
                        "variant_of": seed_expression,
                        "variant_kind": variant.variant_kind,
                        "heldout_variant": true,
                        "source_domain": episode.domain,
                        "target_domain_family": domain_family(&variant.domain),
                        "source_domain_family": domain_family(&episode.domain),
                        "source_representation": representation_family_for_expression(&seed_expression),
                        "target_representation": variant.representation_family,
                        "mutation_family": "distribution_shift",
                    }),
                })?;
                emitted.push(json!({
                    "source_domain": episode.domain,
                    "target_domain": variant.domain,
                    "variant_kind": variant.variant_kind,
                }));
                created += 1;
            }
            if created >= available_budget {
                break;
            }
        }

        if created > 0 {
            repo.save_snapshot(
                "distribution_shift_generation",
                &json!({
                    "created": created,
                    "variants": emitted,
                }),
            )?;
        }

        Ok(created)
    }

    fn generate_cross_representation_followups(
        &self,
        db: &Db,
        self_model: &SelfModelSnapshot,
        limit: usize,
    ) -> Result<usize> {
        if limit == 0 {
            return Ok(0);
        }

        let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(limit.saturating_mul(2));
        if available_budget == 0 {
            return Ok(0);
        }

        let mut episodes = EpisodesRepo::new(db).recent_successes((limit * 10).max(40) as i64)?;
        episodes.sort_by(|a, b| {
            episode_generalization_priority(self_model, b)
                .partial_cmp(&episode_generalization_priority(self_model, a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let mut created = 0usize;
        let mut seen = HashSet::new();
        let mut emitted = Vec::new();
        for episode in episodes {
            let Some(seed_expression) = canonical_followup_seed(&episode.problem) else {
                continue;
            };
            let query_family = representation_family_for_expression(&seed_expression);
            for hit in embeddings.query_cross_representation(&seed_expression, &episode.domain, 4) {
                if created >= available_budget {
                    break;
                }
                if hit.representation_family == query_family && hit.domain == episode.domain {
                    continue;
                }
                let target_domain = if symbolic_bias_domain(&hit.domain) {
                    pick_non_symbolic_neighbor(db, &hit.domain)
                        .unwrap_or_else(|| hit.domain.clone())
                } else {
                    hit.domain.clone()
                };
                let Some(expression) = cross_representation_prompt(
                    &seed_expression,
                    &episode.domain,
                    &target_domain,
                    &hit.representation_family,
                ) else {
                    continue;
                };
                let signature = format!("{}::{}", target_domain, expression);
                if !seen.insert(signature) {
                    continue;
                }
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "cross-followup::{}::{}::{}",
                        stable_token(&seed_expression),
                        stable_token(&target_domain),
                        stable_token(&expression)
                    ),
                    domain: target_domain.clone(),
                    expression: expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!(
                        "cross_followup::{}::{}",
                        episode.domain,
                        stable_token(&seed_expression)
                    ),
                    suite_name: format!("cross_representation_followup::{}", episode.domain),
                    priority: 2.2
                        + hit.transfer_value.min(0.45)
                        + hit.learning_value.min(0.25)
                        + if hit.representation_family != query_family {
                            0.15
                        } else {
                            0.0
                        },
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "cross_representation_followup",
                        "variant_of": seed_expression,
                        "heldout_variant": true,
                        "source_domain": episode.domain,
                        "semantic_match": hit.id,
                        "semantic_score": hit.score,
                        "semantic_learning_value": hit.learning_value,
                        "semantic_transfer_value": hit.transfer_value,
                        "source_representation": query_family,
                        "target_representation": hit.representation_family,
                        "source_domain_family": domain_family(&episode.domain),
                        "target_domain_family": domain_family(&target_domain),
                        "mutation_family": "cross_representation_followup",
                    }),
                })?;
                emitted.push(json!({
                    "source_domain": episode.domain,
                    "target_domain": target_domain,
                    "target_representation": hit.representation_family,
                    "semantic_score": hit.score,
                }));
                created += 1;
            }
            if created >= available_budget {
                break;
            }
        }

        if created > 0 {
            repo.save_snapshot(
                "cross_representation_followup_generation",
                &json!({
                    "created": created,
                    "items": emitted,
                }),
            )?;
        }

        Ok(created)
    }

    fn generate_transfer_probes(
        &self,
        db: &Db,
        concept: &ConceptRule,
        spawn_budget: usize,
    ) -> Result<usize> {
        if spawn_budget == 0 {
            return Ok(0);
        }

        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_budget);
        if available_budget == 0 {
            return Ok(0);
        }
        let episodes = EpisodesRepo::new(db).recent_successes(300)?;
        let mut count = 0;
        let mut used_target_domains = HashSet::new();
        if count < available_budget {
            count += self.generate_cross_representation_transfer_probes(
                db,
                concept,
                &mut used_target_domains,
                available_budget.saturating_sub(count),
            )?;
        }
        if count < available_budget {
            count += self.generate_semantic_transfer_probes(
                db,
                concept,
                &mut used_target_domains,
                available_budget.saturating_sub(count),
            )?;
        }
        if count < available_budget {
            let mut candidates: Vec<_> = episodes
                .into_iter()
                .filter(|episode| {
                    episode.domain != concept.domain
                        && episode
                            .transforms
                            .iter()
                            .any(|step| concept.transform_chain.iter().any(|known| known == step))
                })
                .collect();
            candidates.sort_by(|a, b| {
                target_domain_score(&concept.domain, &b.domain)
                    .partial_cmp(&target_domain_score(&concept.domain, &a.domain))
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for episode in candidates {
                if !used_target_domains.insert(episode.domain.clone()) {
                    continue;
                }
                let seed_expression = canonical_followup_seed(&episode.problem)
                    .unwrap_or_else(|| episode.problem.clone());
                for variant in variants_for(&episode.domain, &seed_expression) {
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "transfer::{}::{}::{}",
                            concept.concept_name,
                            episode.domain,
                            stable_token(&variant)
                        ),
                        domain: episode.domain.clone(),
                        expression: variant.clone(),
                        source_kind: "transfer_probe".into(),
                        artifact_key: format!(
                            "transfer::{}::{}::{}",
                            concept.domain, episode.domain, concept.concept_name
                        ),
                        suite_name: format!("transfer::{}->{}", concept.domain, episode.domain),
                        priority: 1.95,
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "transfer_probe",
                            "source_concept": concept.concept_name,
                            "source_domain": concept.domain,
                            "target_domain_family": domain_family(&episode.domain),
                            "source_domain_family": domain_family(&concept.domain),
                            "generalization_target": seed_expression,
                            "mutation_family": mutation_family(&seed_expression, &variant),
                        }),
                    })?;
                    count += 1;
                    if count >= available_budget {
                        return Ok(count);
                    }
                }
            }
        }
        Ok(count)
    }

    fn generate_cross_representation_transfer_probes(
        &self,
        db: &Db,
        concept: &ConceptRule,
        used_target_domains: &mut HashSet<String>,
        remaining_budget: usize,
    ) -> Result<usize> {
        if remaining_budget == 0 {
            return Ok(0);
        }
        let repo = LearningRepo::new(db);
        let source_representation = domain_family(&concept.domain);
        let candidate_domains = [
            "knowledge",
            "encyclopedia",
            "technology",
            "code",
            "word_problems",
            "physics",
            "chemistry",
        ];
        let mut created = 0usize;

        for domain in candidate_domains {
            if domain == concept.domain || used_target_domains.contains(domain) {
                continue;
            }
            let mut artifacts = repo.artifact_records_for_domain(domain, 24)?;
            artifacts.sort_by(|a, b| {
                b.verified
                    .cmp(&a.verified)
                    .then_with(|| {
                        b.priority_boost
                            .partial_cmp(&a.priority_boost)
                            .unwrap_or(std::cmp::Ordering::Equal)
                    })
                    .then_with(|| b.reused_in_solving.cmp(&a.reused_in_solving))
            });

            for artifact in artifacts {
                let target_representation =
                    representation_family_from_source_kind(&artifact.source_kind);
                if target_representation == source_representation {
                    continue;
                }
                let Some(expression) =
                    artifact_probe_expression(&artifact.payload, &artifact.title)
                else {
                    continue;
                };
                let target_domain = artifact.domain.clone();
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "cross-repr::{}::{}::{}",
                        concept.concept_name,
                        target_domain,
                        stable_token(&expression)
                    ),
                    domain: target_domain.clone(),
                    expression: expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!(
                        "cross_repr::{}::{}::{}",
                        concept.domain, target_domain, concept.concept_name
                    ),
                    suite_name: format!("cross_repr::{}->{}", concept.domain, target_domain),
                    priority: 2.35,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "cross_representation_transfer",
                        "source_concept": concept.concept_name,
                        "source_domain": concept.domain,
                        "source_domain_family": source_representation,
                        "target_domain_family": domain_family(&target_domain),
                        "source_representation": source_representation,
                        "target_representation": target_representation,
                        "target_source_kind": artifact.source_kind,
                        "generalization_target": artifact.title,
                        "mutation_family": "cross_representation",
                    }),
                })?;
                used_target_domains.insert(target_domain);
                created += 1;
                break;
            }

            if created >= remaining_budget {
                break;
            }
        }

        Ok(created)
    }
}

impl InternalTaskGenerator {
    fn generate_blocked_analogy_repairs(
        &self,
        db: &Db,
        blocked: Vec<serde_json::Value>,
        spawn_count: usize,
    ) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_count);
        if available_budget == 0 {
            return Ok(0);
        }

        let mut count = 0usize;
        for item in blocked.into_iter().take(available_budget) {
            let domain = item
                .get("domain")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("knowledge");
            let source = item
                .get("source")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("analogy");
            let target = item
                .get("target")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("repair");
            for seed in candidate_expressions_for_domain(db, domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "repair::analogy::{}::{}",
                        stable_token(source),
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!(
                        "repair::analogy::{}::{}",
                        stable_token(source),
                        stable_token(target)
                    ),
                    suite_name: "analogy_repair".into(),
                    priority: 2.4,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "analogy_repair",
                        "source_analogy": source,
                        "target_analogy": target,
                        "generalization_target": seed.origin,
                        "mutation_family": seed.mutation_family,
                    }),
                })?;
                count += 1;
            }
        }
        Ok(count)
    }

    fn generate_verified_causal_probes(
        &self,
        db: &Db,
        claims: Vec<serde_json::Value>,
        spawn_count: usize,
    ) -> Result<usize> {
        let mut total = 0usize;
        for claim in claims.into_iter().take(spawn_count) {
            let domain = claim
                .get("domain")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("knowledge");
            let cause = claim
                .get("cause")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("cause");
            total += self.generate_from_surprise(db, domain, 2.5, 1)?;
            let repo = LearningRepo::new(db);
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("probe::causal::{}::{}", stable_token(domain), stable_token(cause)),
                domain: domain.into(),
                expression: cause.into(),
                source_kind: "uncertainty_reduction".into(),
                artifact_key: format!("causal::{}", stable_token(cause)),
                suite_name: "causal_probe".into(),
                priority: 2.3,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "causal_probe",
                    "source_cause": cause,
                    "source_effect": claim.get("effect").and_then(serde_json::Value::as_str).unwrap_or("effect"),
                }),
            })?;
            total += 1;
        }
        Ok(total)
    }

    fn generate_verified_semantic_equivalence_tasks(
        &self,
        db: &Db,
        items: Vec<serde_json::Value>,
        spawn_count: usize,
    ) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "grounded_review", MAX_PENDING_UNCERTAINTY)
                .min(spawn_count);
        if available_budget == 0 {
            return Ok(0);
        }

        let mut count = 0usize;
        for item in items.into_iter().take(available_budget) {
            let domain = item
                .get("domain")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("knowledge");
            if !can_queue_source_domain_task(
                &repo,
                "grounded_review",
                domain,
                MAX_PENDING_GROUNDED_PER_DOMAIN,
            )? {
                continue;
            }
            let left = item
                .get("left")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("left");
            let right = item
                .get("right")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("right");
            repo.upsert_learning_task(&LearningTask {
                task_key: format!(
                    "semantic-followup::{}::{}",
                    stable_token(left),
                    stable_token(right)
                ),
                domain: domain.into(),
                expression: grounded_relation_check_prompt(domain, &format!("{left} == {right}")),
                source_kind: "grounded_review".into(),
                artifact_key: format!(
                    "semantic_followup::{}::{}",
                    stable_token(left),
                    stable_token(right)
                ),
                suite_name: "semantic_equivalence_followup".into(),
                priority: 2.1,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "semantic_equivalence_followup",
                    "left": left,
                    "right": right,
                }),
            })?;
            count += 1;
        }
        Ok(count)
    }

    fn generate_verified_procedure_tasks(
        &self,
        db: &Db,
        procedures: Vec<serde_json::Value>,
        spawn_count: usize,
    ) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let available_budget = remaining_generation_budget(
            &repo,
            "concept_generalization",
            MAX_PENDING_CONCEPT_GENERALIZATION,
        )
        .min(spawn_count);
        if available_budget == 0 {
            return Ok(0);
        }

        let mut count = 0usize;
        for procedure in procedures.into_iter().take(available_budget) {
            let domain = procedure
                .get("domain")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("technology");
            if !can_queue_source_domain_task(
                &repo,
                "concept_generalization",
                domain,
                MAX_PENDING_GENERALIZATION_PER_DOMAIN,
            )? {
                continue;
            }
            let name = procedure
                .get("name")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("procedure");
            for seed in candidate_expressions_for_domain(db, domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "procedure::heldout::{}::{}",
                        stable_token(name),
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "concept_generalization".into(),
                    artifact_key: format!("procedure::{}", stable_token(name)),
                    suite_name: "procedure_generalization".into(),
                    priority: 2.1,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "procedure_followup",
                        "source_procedure": name,
                        "generalization_target": seed.origin,
                        "mutation_family": seed.mutation_family,
                    }),
                })?;
                count += 1;
            }
        }
        Ok(count)
    }

    fn generate_verified_explanation_tasks(
        &self,
        db: &Db,
        items: Vec<serde_json::Value>,
        spawn_count: usize,
    ) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "grounded_review", MAX_PENDING_UNCERTAINTY)
                .min(spawn_count);
        if available_budget == 0 {
            return Ok(0);
        }

        let mut count = 0usize;
        for item in items.into_iter().take(available_budget) {
            let domain = item
                .get("domain")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("knowledge");
            if !can_queue_source_domain_task(
                &repo,
                "grounded_review",
                domain,
                MAX_PENDING_GROUNDED_PER_DOMAIN,
            )? {
                continue;
            }
            let Some(subject) = item
                .get("subject")
                .and_then(serde_json::Value::as_str)
                .and_then(compact_grounded_claim)
            else {
                continue;
            };
            let Some(explanation) = item
                .get("explanation")
                .and_then(serde_json::Value::as_str)
                .and_then(compact_grounded_claim)
            else {
                continue;
            };
            repo.upsert_learning_task(&LearningTask {
                task_key: format!(
                    "explanation-followup::{}::{}",
                    stable_token(&subject),
                    stable_token(&explanation)
                ),
                domain: domain.into(),
                expression: grounded_causal_check_prompt(
                    domain,
                    &format!("{subject} because {explanation}"),
                ),
                source_kind: "grounded_review".into(),
                artifact_key: format!(
                    "explanation_followup::{}::{}",
                    stable_token(&subject),
                    stable_token(&explanation)
                ),
                suite_name: "explanation_followup".into(),
                priority: 2.15,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "generator_kind": "explanation_followup",
                    "subject": subject,
                    "explanation": explanation,
                }),
            })?;
            count += 1;
        }
        Ok(count)
    }

    fn generate_from_split_merge_signals(
        &self,
        db: &Db,
        split_suggestions: &[sare_memory::ConceptSplitSuggestion],
        merge_suggestions: &[sare_memory::ConceptMergeSuggestion],
        remaining_budget: usize,
    ) -> Result<usize> {
        if remaining_budget == 0 {
            return Ok(0);
        }
        let repo = LearningRepo::new(db);
        let available_budget = remaining_generation_budget(
            &repo,
            "concept_generalization",
            MAX_PENDING_CONCEPT_GENERALIZATION,
        )
        .min(remaining_budget);
        if available_budget == 0 {
            return Ok(0);
        }

        let mut count = 0usize;
        for split in split_suggestions.iter().take(available_budget) {
            for seed in candidate_expressions_for_domain(db, &split.domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "split::repair::{}::{}",
                        stable_token(&split.concept_name),
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "concept_generalization".into(),
                    artifact_key: format!("split::{}", stable_token(&split.concept_name)),
                    suite_name: "concept_split_repair".into(),
                    priority: 2.35,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "concept_split_repair",
                        "source_concept": split.concept_name,
                        "reason": split.reason,
                        "generalization_target": seed.origin,
                    }),
                })?;
                count += 1;
                if count >= available_budget {
                    return Ok(count);
                }
            }
        }

        for merge in merge_suggestions
            .iter()
            .take(available_budget.saturating_sub(count))
        {
            let merged_name = merge.concepts.join("_");
            for seed in candidate_expressions_for_domain(db, &merge.domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "merge::probe::{}::{}",
                        stable_token(&merged_name),
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!("merge::{}", stable_token(&merged_name)),
                    suite_name: "concept_merge_probe".into(),
                    priority: 2.15,
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "concept_merge_probe",
                        "concepts": merge.concepts,
                        "overlap_score": merge.overlap_score,
                        "generalization_target": seed.origin,
                    }),
                })?;
                count += 1;
                if count >= available_budget {
                    return Ok(count);
                }
            }
        }

        Ok(count)
    }

    fn generate_semantic_transfer_probes(
        &self,
        db: &Db,
        concept: &ConceptRule,
        used_target_domains: &mut HashSet<String>,
        remaining_budget: usize,
    ) -> Result<usize> {
        if remaining_budget == 0 {
            return Ok(0);
        }
        let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
        let query = format!("{} {}", concept.domain, concept.transform_chain.join(" "));
        let mut semantic_domains = Vec::new();
        for hit in embeddings.query_hybrid(&query, &concept.domain, 24, true) {
            if hit.domain != concept.domain
                && !used_target_domains.contains(&hit.domain)
                && (hit.transfer_value >= 0.22 || hit.learning_value >= 0.30)
            {
                semantic_domains.push(hit);
            }
        }
        semantic_domains.sort_by(|a, b| {
            let a_score = target_domain_score(&concept.domain, &a.domain)
                + a.transfer_value
                + a.learning_value * 0.5;
            let b_score = target_domain_score(&concept.domain, &b.domain)
                + b.transfer_value
                + b.learning_value * 0.5;
            b_score
                .partial_cmp(&a_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let repo = LearningRepo::new(db);
        let mut count = 0usize;
        for hit in semantic_domains
            .into_iter()
            .take(remaining_budget.saturating_mul(2))
        {
            let domain = hit.domain.clone();
            if !used_target_domains.insert(domain.clone()) {
                continue;
            }
            for seed in candidate_expressions_for_domain(db, &domain, 1)? {
                repo.upsert_learning_task(&LearningTask {
                    task_key: format!(
                        "semantic-transfer::{}::{}::{}",
                        concept.concept_name,
                        domain,
                        stable_token(&seed.expression)
                    ),
                    domain: seed.domain.clone(),
                    expression: seed.expression.clone(),
                    source_kind: "transfer_probe".into(),
                    artifact_key: format!(
                        "transfer::{}::{}::{}",
                        concept.domain, seed.domain, concept.concept_name
                    ),
                    suite_name: format!("semantic_transfer::{}->{}", concept.domain, seed.domain),
                    priority: 2.15 + hit.transfer_value.min(0.5) + hit.learning_value.min(0.35),
                    heldout: true,
                    status: "pending".into(),
                    attempts: 0,
                    successes: 0,
                    last_result: json!({
                        "generator_kind": "semantic_transfer_probe",
                        "source_concept": concept.concept_name,
                        "source_domain": concept.domain,
                        "source_domain_family": domain_family(&concept.domain),
                        "target_domain_family": domain_family(&seed.domain),
                        "generalization_target": seed.origin,
                        "mutation_family": seed.mutation_family,
                        "semantic_score": hit.score,
                        "semantic_learning_value": hit.learning_value,
                        "semantic_transfer_value": hit.transfer_value,
                        "semantic_source_kind": hit.source_kind,
                        "semantic_representation_family": hit.representation_family,
                    }),
                })?;
                count += 1;
                break;
            }
            if count >= remaining_budget {
                break;
            }
        }
        Ok(count)
    }

    fn generate_from_semantic_memory(
        &self,
        db: &Db,
        self_model: &SelfModelSnapshot,
        spawn_count: usize,
    ) -> Result<usize> {
        if spawn_count == 0 {
            return Ok(0);
        }
        let embeddings = EmbeddingsIndex::load_ready(db, 2_000)?;
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_count.saturating_mul(2));
        if available_budget == 0 {
            return Ok(0);
        }

        let mut created = 0usize;
        for domain_score in self_model.weak_domains.iter().take(3) {
            let query = format!("{} weak {}", domain_score.domain, domain_score.domain);
            let mut added_domains = HashSet::new();
            for hit in embeddings.query_hybrid(&query, &domain_score.domain, 12, true) {
                let target_domain = hit.domain.clone();
                if target_domain == domain_score.domain
                    || !added_domains.insert(target_domain.clone())
                    || domain_family(&target_domain) == domain_family(&domain_score.domain)
                    || (hit.transfer_value < 0.18 && hit.learning_value < 0.25)
                {
                    continue;
                }
                for seed in candidate_expressions_for_domain(db, &target_domain, 1)? {
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "semantic-memory::{}::{}::{}",
                            domain_score.domain,
                            target_domain,
                            stable_token(&seed.expression)
                        ),
                        domain: seed.domain.clone(),
                        expression: seed.expression.clone(),
                        source_kind: "transfer_probe".into(),
                        artifact_key: format!(
                            "transfer::{}::{}::semantic_memory",
                            domain_score.domain, seed.domain
                        ),
                        suite_name: format!(
                            "semantic_memory_transfer::{}->{}",
                            domain_score.domain, seed.domain
                        ),
                        priority: 2.0
                            + hit.score.min(0.35)
                            + hit.transfer_value.min(0.45)
                            + hit.learning_value.min(0.30),
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "semantic_memory_transfer",
                            "source_domain": domain_score.domain,
                            "target_domain_family": domain_family(&seed.domain),
                            "source_domain_family": domain_family(&domain_score.domain),
                            "semantic_match": hit.id,
                            "semantic_score": hit.score,
                            "semantic_representation_family": hit.representation_family,
                            "semantic_source_kind": hit.source_kind,
                            "semantic_learning_value": hit.learning_value,
                            "semantic_transfer_value": hit.transfer_value,
                            "generalization_target": seed.origin,
                            "mutation_family": seed.mutation_family,
                        }),
                    })?;
                    created += 1;
                    break;
                }
                if created >= available_budget {
                    return Ok(created);
                }
            }
        }
        Ok(created)
    }

    fn generate_from_latent_memory(
        &self,
        db: &Db,
        self_model: &SelfModelSnapshot,
        spawn_count: usize,
    ) -> Result<usize> {
        if spawn_count == 0 {
            return Ok(0);
        }
        let latent = LatentMemory::load(db).unwrap_or_default();
        if latent.prototypes.is_empty() {
            return Ok(0);
        }
        let repo = LearningRepo::new(db);
        let available_budget =
            remaining_generation_budget(&repo, "transfer_probe", MAX_PENDING_TRANSFER)
                .min(spawn_count);
        if available_budget == 0 {
            return Ok(0);
        }
        let mut created = 0usize;
        for weak in self_model.weak_domains.iter().take(3) {
            let query = format!("{} {}", weak.domain, weak.domain);
            for proto in latent.query(&weak.domain, &query, 4) {
                if proto.domain == weak.domain {
                    continue;
                }
                for seed in candidate_expressions_for_domain(db, &proto.domain, 1)? {
                    repo.upsert_learning_task(&LearningTask {
                        task_key: format!(
                            "latent-memory::{}::{}::{}",
                            weak.domain,
                            proto.domain,
                            stable_token(&seed.expression)
                        ),
                        domain: seed.domain.clone(),
                        expression: seed.expression.clone(),
                        source_kind: "transfer_probe".into(),
                        artifact_key: format!(
                            "transfer::{}::{}::latent_memory",
                            weak.domain, seed.domain
                        ),
                        suite_name: format!(
                            "latent_memory_transfer::{}->{}",
                            weak.domain, seed.domain
                        ),
                        priority: 2.0
                            + proto.average_confidence.min(0.35)
                            + proto.learning_value.min(0.35)
                            + proto.transfer_value.min(0.45),
                        heldout: true,
                        status: "pending".into(),
                        attempts: 0,
                        successes: 0,
                        last_result: json!({
                            "generator_kind": "latent_memory_transfer",
                            "source_domain": weak.domain,
                            "target_domain_family": domain_family(&seed.domain),
                            "source_domain_family": domain_family(&weak.domain),
                            "latent_representation_family": proto.representation_family,
                            "latent_domain_family": proto.domain_family,
                            "latent_support": proto.support,
                            "latent_learning_value": proto.learning_value,
                            "latent_transfer_value": proto.transfer_value,
                            "latent_keywords": proto.keywords,
                            "generalization_target": seed.origin,
                            "mutation_family": seed.mutation_family,
                        }),
                    })?;
                    created += 1;
                    break;
                }
                if created >= available_budget {
                    return Ok(created);
                }
            }
        }
        Ok(created)
    }
}

#[derive(Debug, Clone)]
struct ExpressionSeed {
    domain: String,
    expression: String,
    origin: String,
    mutation_family: String,
}

#[derive(Debug, Clone)]
struct FollowupVariant {
    domain: String,
    expression: String,
    variant_kind: String,
    representation_family: String,
    priority_bonus: f64,
}

fn candidate_expressions_for_domain(
    db: &Db,
    domain: &str,
    limit: usize,
) -> Result<Vec<ExpressionSeed>> {
    let repo = LearningRepo::new(db);
    let mut seeds = Vec::new();
    let symbolic_source = symbolic_bias_domain(domain);
    let target_domain = if symbolic_source {
        pick_non_symbolic_neighbor(db, domain).unwrap_or_else(|| "knowledge".to_string())
    } else {
        domain.to_string()
    };
    if target_domain != "general" {
        for artifact in repo.artifact_records_for_domain(&target_domain, limit as i64)? {
            if let Some(expr) = artifact
                .payload
                .get("expression")
                .and_then(serde_json::Value::as_str)
            {
                append_seed_variants(&mut seeds, &target_domain, expr, limit);
                if seeds.len() >= limit {
                    return Ok(seeds);
                }
            }
        }
    }

    for episode in EpisodesRepo::new(db).recent_successes((limit * 8).max(64) as i64)? {
        if target_domain != "general" && episode.domain != target_domain {
            continue;
        }
        if symbolic_source && symbolic_bias_domain(&episode.domain) {
            continue;
        }
        append_seed_variants(&mut seeds, &episode.domain, &episode.problem, limit);
        if seeds.len() >= limit {
            return Ok(seeds);
        }
    }

    Ok(seeds)
}

fn append_seed_variants(seeds: &mut Vec<ExpressionSeed>, domain: &str, expr: &str, limit: usize) {
    let mut variants = variants_for(domain, expr);
    if variants.is_empty() {
        variants.push(expr.to_string());
    }
    for variant in variants {
        if should_skip_followup_seed(domain, &variant) {
            continue;
        }
        if seeds.iter().any(|seed| seed.expression == variant) {
            continue;
        }
        seeds.push(ExpressionSeed {
            domain: domain.to_string(),
            expression: variant.clone(),
            origin: expr.to_string(),
            mutation_family: mutation_family(expr, &variant),
        });
        if seeds.len() >= limit {
            break;
        }
    }
}

fn build_abstraction_transfer_task(
    db: &Db,
    existing_expressions: &HashSet<String>,
    abstraction: &sare_memory::AbstractionRecord,
    opportunity: &sare_memory::TransferOpportunity,
) -> Result<Option<LearningTask>> {
    let seeds = candidate_expressions_for_domain(db, &opportunity.target_domain, 6)?;
    for seed in seeds {
        let base =
            canonical_followup_seed(&seed.expression).unwrap_or_else(|| seed.expression.clone());
        let Some(expression) = abstraction_transfer_prompt(abstraction, opportunity, &base) else {
            continue;
        };
        let dedupe_key = format!("{}::{}", opportunity.target_domain, expression);
        if existing_expressions.contains(&dedupe_key) {
            continue;
        }
        return Ok(Some(LearningTask {
            task_key: format!(
                "abstraction-transfer::{}::{}::{}",
                opportunity.id,
                opportunity.target_domain,
                stable_token(&expression)
            ),
            domain: opportunity.target_domain.clone(),
            expression: expression.clone(),
            source_kind: "transfer_probe".into(),
            artifact_key: format!(
                "abstraction_transfer::{}::{}::{}",
                opportunity.abstraction_id,
                opportunity.target_domain,
                transfer_distance_label(&opportunity.distance)
            ),
            suite_name: format!(
                "abstraction_transfer::{}::{}",
                opportunity.source_domain, opportunity.target_domain
            ),
            priority: 2.5 + opportunity.confidence.min(1.0),
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({
                "generator_kind": "abstraction_transfer",
                "abstraction_id": opportunity.abstraction_id,
                "transfer_opportunity_id": opportunity.id,
                "source_domain": opportunity.source_domain,
                "target_domain": opportunity.target_domain,
                "source_domain_family": domain_family(&opportunity.source_domain),
                "target_domain_family": domain_family(&opportunity.target_domain),
                "target_representation_family": opportunity.target_representation_family,
                "distance": transfer_distance_label(&opportunity.distance),
                "generalization_target": base,
                "mutation_family": "abstraction_transfer",
                "abstraction_kind": format!("{:?}", abstraction.kind),
            }),
        }));
    }
    Ok(None)
}

fn abstraction_transfer_prompt(
    abstraction: &sare_memory::AbstractionRecord,
    opportunity: &sare_memory::TransferOpportunity,
    base_expression: &str,
) -> Option<String> {
    if base_expression.trim().is_empty() {
        return None;
    }
    let target_domain = &opportunity.target_domain;
    let base = base_expression.trim();
    let prompt = match abstraction.kind {
        AbstractionKind::RewriteRule => {
            if domain_family(target_domain) == "symbolic"
                || opportunity.target_representation_family == "symbolic"
            {
                base.to_string()
            } else {
                grounded_relation_check_prompt(target_domain, base)
            }
        }
        AbstractionKind::ProcedureSchema => grounded_procedure_check_prompt(target_domain, base),
        AbstractionKind::CausalSchema => grounded_causal_check_prompt(target_domain, base),
        AbstractionKind::RelationFrame => grounded_relation_check_prompt(target_domain, base),
        AbstractionKind::ConceptSchema => {
            if opportunity.distance == TransferDistance::Far {
                grounded_concrete_case_prompt(target_domain, base)
            } else {
                grounded_relation_check_prompt(target_domain, base)
            }
        }
    };
    Some(prompt)
}

fn distribution_shift_variants(db: &Db, domain: &str, expr: &str) -> Vec<FollowupVariant> {
    let text = expr.trim();
    if text.is_empty() {
        return Vec::new();
    }
    let source_family = representation_family_for_expression(text);
    let shifted_domain = if symbolic_bias_domain(domain) {
        pick_non_symbolic_neighbor(db, domain).unwrap_or_else(|| "knowledge".to_string())
    } else {
        domain.to_string()
    };
    let evidence_prompt = if text.ends_with('?') {
        format!("Using evidence, {}", text.trim_end_matches('?'))
    } else {
        format!("Using evidence, explain why {text}")
    };

    let mut variants = Vec::new();
    if source_family == "symbolic" || symbolic_bias_domain(domain) || looks_formulaic(text) {
        if !supports_grounded_probe(text, domain) {
            return Vec::new();
        }
        variants.push(FollowupVariant {
            domain: shifted_domain.clone(),
            expression: grounded_relation_check_prompt(&shifted_domain, text),
            variant_kind: "paraphrase".into(),
            representation_family: "textual".into(),
            priority_bonus: 0.25,
        });
        variants.push(FollowupVariant {
            domain: shifted_domain.clone(),
            expression: grounded_concrete_case_prompt(&shifted_domain, text),
            variant_kind: "transfer".into(),
            representation_family: "grounded".into(),
            priority_bonus: 0.32,
        });
    } else {
        let answerable = grounded_prompt_from_focus(&shifted_domain, text);
        variants.push(FollowupVariant {
            domain: domain.to_string(),
            expression: grounded_relation_check_prompt(domain, text),
            variant_kind: "paraphrase".into(),
            representation_family: "textual".into(),
            priority_bonus: 0.18,
        });
        variants.push(FollowupVariant {
            domain: shifted_domain.clone(),
            expression: grounded_concrete_case_prompt(&shifted_domain, text),
            variant_kind: "transfer".into(),
            representation_family: if shifted_domain == domain {
                "grounded".into()
            } else {
                domain_family(&shifted_domain).into()
            },
            priority_bonus: 0.26,
        });
        variants.push(FollowupVariant {
            domain: domain.to_string(),
            expression: answerable
                .or_else(|| Some(evidence_prompt))
                .unwrap_or_default(),
            variant_kind: "evidence".into(),
            representation_family: "grounded".into(),
            priority_bonus: 0.22,
        });
    }

    dedupe_followup_variants(variants)
}

fn cross_representation_prompt(
    expr: &str,
    source_domain: &str,
    target_domain: &str,
    target_representation: &str,
) -> Option<String> {
    if !supports_cross_representation_followup(expr, source_domain, target_representation) {
        return None;
    }
    match target_representation {
        "code" => Some(format!(
            "Identify the implementation pattern for this {} idea in code: {}",
            source_domain, expr
        )),
        "causal" => Some(grounded_causal_check_prompt(target_domain, expr)),
        "procedural" => Some(grounded_procedure_check_prompt(target_domain, expr)),
        "grounded" => Some(grounded_concrete_case_prompt(target_domain, expr)),
        "symbolic" => Some(grounded_relation_check_prompt(target_domain, expr)),
        _ => Some(format!(
            "Grounded relation check: restate the concrete entities and relation for this {} idea: {}",
            source_domain, expr
        )),
    }
}

fn affected_domains(self_model: &SelfModelSnapshot, wm_delta: &WorldModelDelta) -> Vec<String> {
    if !wm_delta.domains_affected.is_empty() {
        return diversify_domains(&wm_delta.domains_affected);
    }
    let domains: Vec<String> = self_model
        .weak_domains
        .iter()
        .filter(|score| !symbolic_bias_domain(&score.domain) || score.solve_rate < 0.45)
        .take(3)
        .map(|score| score.domain.clone())
        .collect();
    if domains.is_empty() {
        vec!["general".into()]
    } else {
        diversify_domains(&domains)
    }
}

fn diversify_domains(domains: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for domain in domains {
        if !out.iter().any(|d| d == domain) {
            out.push(domain.clone());
        }
    }
    if out.iter().all(|domain| symbolic_bias_domain(domain)) {
        for fallback in ["technology", "knowledge", "code", "encyclopedia"] {
            if !out.iter().any(|d| d == fallback) {
                out.push(fallback.to_string());
                if out.len() >= 3 {
                    break;
                }
            }
        }
    }
    out
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn local_mutation_budget(
    domain: &str,
    concept_strength: f64,
    transfer_score: f64,
    representation_score: f64,
    remaining_budget: usize,
) -> usize {
    if remaining_budget == 0 {
        return 0;
    }
    if symbolic_bias_domain(domain) {
        if concept_strength < 0.72 || transfer_score < 0.82 || representation_score < 0.78 {
            return 0;
        }
        return remaining_budget.min(1);
    }
    if concept_strength < 0.35 {
        return 0;
    }
    if transfer_score < 0.3 && representation_score < 0.3 {
        return remaining_budget.min(1);
    }
    remaining_budget.min(remaining_budget.saturating_sub(remaining_budget / 3))
}

fn strong_cross_representation_signal(
    domain: &str,
    transfer_score: f64,
    representation_score: f64,
    target_domains: usize,
    broad_tasks_spawned: usize,
) -> bool {
    if symbolic_bias_domain(domain) {
        transfer_score >= 0.82
            && representation_score >= 0.78
            && target_domains >= 2
            && broad_tasks_spawned >= 2
    } else {
        transfer_score >= 0.68
            && representation_score >= 0.64
            && target_domains >= 1
            && broad_tasks_spawned >= 1
    }
}

fn pick_non_symbolic_neighbor(db: &Db, domain: &str) -> Option<String> {
    let repo = LearningRepo::new(db);
    let pending_tasks = repo.pending_learning_tasks(256).ok()?;
    let mut ranked = vec![
        ("code", 0i64),
        ("technology", 0),
        ("knowledge", 0),
        ("encyclopedia", 0),
        ("word_problems", 0),
        ("physics", 0),
        ("chemistry", 0),
    ];
    for (candidate, pending) in &mut ranked {
        *pending = pending_tasks_for_domain(&pending_tasks, candidate);
    }
    ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    ranked
        .into_iter()
        .map(|(candidate, _)| candidate)
        .find(|candidate| *candidate != domain)
        .map(str::to_string)
}

fn pending_tasks_for_domain(tasks: &[sare_memory::LearningTask], domain: &str) -> i64 {
    tasks.iter().filter(|task| task.domain == domain).count() as i64
}

fn mutation_family(origin: &str, variant: &str) -> String {
    if origin == variant {
        "identity".into()
    } else if origin.chars().any(|ch| ch.is_ascii_digit()) {
        "numeric_perturbation".into()
    } else if origin.contains("and") || origin.contains("or") || origin.contains("not") {
        "logic_mutation".into()
    } else {
        "structural_variant".into()
    }
}

fn stable_token(text: &str) -> String {
    let mut hasher = DefaultHasher::new();
    text.hash(&mut hasher);
    format!("{:016x}", hasher.finish())
}

fn domain_family(domain: &str) -> &'static str {
    match domain {
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory" => {
            "symbolic"
        }
        "physics" | "chemistry" | "biology" => "scientific",
        "code" | "technology" => "technical",
        "knowledge" | "encyclopedia" | "word_problems" => "grounded",
        _ => "general",
    }
}

fn transfer_distance_label(distance: &TransferDistance) -> &'static str {
    match distance {
        TransferDistance::Near => "near",
        TransferDistance::Mid => "mid",
        TransferDistance::Far => "far",
    }
}

fn transfer_distance_priority(distance: &TransferDistance) -> usize {
    match distance {
        TransferDistance::Far => 3,
        TransferDistance::Mid => 2,
        TransferDistance::Near => 1,
    }
}

fn transfer_distance_saturated(
    per_distance: &HashMap<String, usize>,
    distance: &TransferDistance,
) -> bool {
    let near = per_distance.get("near").copied().unwrap_or(0);
    let mid = per_distance.get("mid").copied().unwrap_or(0);
    let far = per_distance.get("far").copied().unwrap_or(0);
    match distance {
        TransferDistance::Near => near >= (mid + far).max(2),
        TransferDistance::Mid => mid > (far + 2),
        TransferDistance::Far => false,
    }
}

fn representation_family_for_expression(text: &str) -> &'static str {
    let lower = text.to_ascii_lowercase();
    if lower.contains(" because ")
        || lower.contains(" causes ")
        || lower.contains(" leads to ")
        || lower.contains(" results in ")
        || lower.contains(" produces ")
    {
        return "causal";
    }
    if lower.contains("first ")
        || lower.contains(" then ")
        || lower.contains(" finally ")
        || lower.contains("step ")
    {
        return "procedural";
    }
    if looks_formulaic(text) || text.contains('=') || text.contains('+') || text.contains("->") {
        return "symbolic";
    }
    "textual"
}

fn looks_formulaic(text: &str) -> bool {
    let compact = text.trim();
    if compact.is_empty() || compact.len() > 96 {
        return false;
    }
    let has_operator = compact.contains('=')
        || compact.contains('+')
        || compact.contains('-')
        || compact.contains('*')
        || compact.contains('/')
        || compact.contains('^');
    let punctuation_ratio = compact
        .chars()
        .filter(|ch| !ch.is_ascii_alphanumeric() && !ch.is_ascii_whitespace())
        .count() as f64
        / compact.len() as f64;
    has_operator && punctuation_ratio >= 0.05
}

fn supports_grounded_probe(expr: &str, domain: &str) -> bool {
    let text = expr.trim();
    if text.is_empty() {
        return false;
    }
    if !looks_formulaic(text) && !symbolic_bias_domain(domain) {
        return true;
    }
    if matches!(domain, "logic" | "mathematics" | "arithmetic" | "algebra") {
        return false;
    }
    let lower = text.to_ascii_lowercase();
    if [
        "pressure",
        "volume",
        "temperature",
        "enthalpy",
        "energy",
        "velocity",
        "force",
        "mass",
        "cache",
        "queue",
        "latency",
        "throughput",
        "replica",
        "retry",
        "concentration",
        "rate",
        "diffusion",
        "reaction",
        "ph",
        "mole",
        "pv",
        "nrt",
        "delta_h",
        "delta_g",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return true;
    }
    let alpha_tokens: Vec<_> = text
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()))
        .collect();
    let meaningful = alpha_tokens.iter().filter(|token| token.len() > 1).count();
    meaningful >= 2
}

fn supports_cross_representation_followup(
    expr: &str,
    source_domain: &str,
    target_representation: &str,
) -> bool {
    let source_family = representation_family_for_expression(expr);
    if target_representation == "symbolic" {
        return true;
    }
    if source_family == "symbolic" || symbolic_bias_domain(source_domain) || looks_formulaic(expr) {
        return supports_grounded_probe(expr, source_domain);
    }
    true
}

fn should_skip_followup_seed(domain: &str, expr: &str) -> bool {
    !symbolic_bias_domain(domain) && looks_formulaic(expr) && !supports_grounded_probe(expr, domain)
}

fn episode_generalization_priority(
    self_model: &SelfModelSnapshot,
    episode: &sare_memory::Episode,
) -> f64 {
    let weak_priority = self_model
        .weak_domains
        .iter()
        .find(|row| row.domain == episode.domain)
        .map(|row| row.priority)
        .unwrap_or(0.2);
    let non_symbolic_bonus = if symbolic_bias_domain(&episode.domain) {
        0.0
    } else {
        0.35
    };
    let transform_bonus = (episode.transforms.len().min(4) as f64) * 0.08;
    let metadata_bonus = episode
        .metadata
        .get("heldout_variant")
        .and_then(serde_json::Value::as_bool)
        .map(|heldout| if heldout { 0.3 } else { 0.0 })
        .unwrap_or(0.0);
    weak_priority + non_symbolic_bonus + transform_bonus + metadata_bonus
}

fn dedupe_followup_variants(variants: Vec<FollowupVariant>) -> Vec<FollowupVariant> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for variant in variants {
        let key = format!("{}::{}", variant.domain, variant.expression);
        if seen.insert(key) {
            out.push(variant);
        }
    }
    out
}

fn target_domain_score(source_domain: &str, target_domain: &str) -> f64 {
    let same_family = domain_family(source_domain) == domain_family(target_domain);
    let target_symbolic = domain_family(target_domain) == "symbolic";
    match (same_family, target_symbolic) {
        (false, false) => 3.0,
        (false, true) => 2.0,
        (true, false) => 1.5,
        (true, true) => 0.5,
    }
}

fn representation_family_from_source_kind(source_kind: &str) -> &'static str {
    match source_kind {
        "file_learning" | "dataset" | "failure_replay" | "hard_problem" => "symbolic",
        "book" | "wikipedia" | "simplewiki" => "textual",
        "github" | "code" => "code",
        "grounded_review" | "uncertainty_reduction" => "grounded",
        _ => "general",
    }
}

fn artifact_probe_expression(payload: &serde_json::Value, title: &str) -> Option<String> {
    compact_artifact_probe_text(title, payload)
}

fn belief_probe_expression(
    domain: &str,
    subject: &str,
    predicate: &str,
    value: &str,
) -> Option<String> {
    let seed = if value.trim().is_empty() {
        format!("{subject} {predicate}")
    } else {
        format!("{subject} {predicate} {value}")
    };
    compact_grounded_claim(&seed).map(|compact| grounded_relation_check_prompt(domain, &compact))
}

fn fact_probe_expression(
    domain: &str,
    subject: &str,
    predicate: &str,
    value: &str,
) -> Option<String> {
    let seed = if value.trim().is_empty() {
        format!("{subject} {predicate}")
    } else {
        format!("{subject} {predicate} {value}")
    };
    compact_grounded_claim(&seed).map(|compact| grounded_relation_check_prompt(domain, &compact))
}

fn causal_probe_expression(domain: &str, cause: &str, effect: &str) -> Option<String> {
    let cause = compact_grounded_claim(cause)?;
    let effect = compact_grounded_claim(effect)?;
    Some(grounded_causal_check_prompt(
        domain,
        &format!("{cause} leads to {effect}"),
    ))
}

fn grounded_prompt_from_focus(domain: &str, expression: &str) -> Option<String> {
    let trimmed = compact_grounded_claim(expression)?;
    let lower = trimmed.to_ascii_lowercase();
    if [
        "first ",
        " then ",
        " next ",
        " finally ",
        "step",
        "procedure",
        "workflow",
        "rollback",
        "invariant",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return Some(grounded_procedure_check_prompt(domain, &trimmed));
    }
    if [
        "because",
        "causes",
        "leads to",
        "results in",
        "why ",
        "how ",
        "mechanism",
        "constrain",
        "affect",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return Some(grounded_causal_check_prompt(domain, &trimmed));
    }
    if [
        "real-world",
        "real world",
        "concrete case",
        "case study",
        "implementation pattern",
        "example",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        return Some(grounded_concrete_case_prompt(domain, &trimmed));
    }
    Some(grounded_relation_check_prompt(domain, &trimmed))
}

fn canonical_followup_seed(expression: &str) -> Option<String> {
    let mut current = expression.trim().to_string();
    for _ in 0..8 {
        let next = unwrap_followup_prompt(&current);
        if next == current {
            break;
        }
        current = next;
    }
    let trimmed = current.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn unwrap_followup_prompt(expression: &str) -> String {
    let trimmed = expression.trim();
    let lower = trimmed.to_ascii_lowercase();
    if let Some(rest) = trimmed.strip_prefix("Restate this idea in different words:") {
        return rest.trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("Using evidence, explain why") {
        return rest.trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded relation check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded causal check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded procedure check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Grounded concrete-case check:") {
        if let Some((_, rhs)) = rest.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply the same idea to a fresh ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply this ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Explain in words what relationship ") {
        if let Some(core) = rest.strip_suffix(" expresses") {
            return core.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Give a real-world case where ") {
        if let Some(core) = rest.strip_suffix(" matters") {
            return core.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Write the core relationship symbolically for:") {
        return rest.trim().to_string();
    }
    if lower.starts_with("identify the implementation pattern for this ")
        && lower.contains(" in code:")
    {
        if let Some((_, rhs)) = trimmed.rsplit_once(':') {
            return rhs.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn grounded_relation_check_prompt(domain: &str, expression: &str) -> String {
    format!(
        "Grounded relation check: identify the concrete entities and relation for this {} claim: {}",
        domain,
        expression.trim()
    )
}

fn grounded_causal_check_prompt(domain: &str, expression: &str) -> String {
    format!(
        "Grounded causal check: identify cause, effect, and mechanism for this {} claim: {}",
        domain,
        expression.trim()
    )
}

fn grounded_procedure_check_prompt(domain: &str, expression: &str) -> String {
    format!(
        "Grounded procedure check: identify ordered steps and the preserved invariant for this {} task: {}",
        domain,
        expression.trim()
    )
}

fn grounded_concrete_case_prompt(domain: &str, expression: &str) -> String {
    format!(
        "Grounded concrete-case check: name one real {} case and the governing relation for: {}",
        domain,
        expression.trim()
    )
}

fn remaining_generation_budget(
    repo: &LearningRepo<'_>,
    source_kind: &str,
    max_pending: i64,
) -> usize {
    let pending = repo
        .source_task_counts(32)
        .ok()
        .and_then(|rows| {
            rows.into_iter()
                .find(|row| row.source_kind == source_kind)
                .map(|row| row.pending)
        })
        .unwrap_or(0);
    max_pending.saturating_sub(pending) as usize
}

fn can_queue_source_domain_task(
    repo: &LearningRepo<'_>,
    source_kind: &str,
    domain: &str,
    cap: usize,
) -> Result<bool> {
    let pending = repo.pending_tasks_by_source(source_kind, 512)?;
    let count = pending.iter().filter(|task| task.domain == domain).count();
    Ok(count < cap)
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use sare_memory::{
        AbstractionKind, AbstractionOrigin, AbstractionRecord, AbstractionRepo, AbstractionStatus,
        Belief, CausalLink, Fact, WorldModelRepo,
    };

    #[test]
    fn strong_cross_representation_signal_is_stricter_for_symbolic_domains() {
        assert!(!strong_cross_representation_signal(
            "mathematics",
            0.9,
            0.85,
            1,
            1
        ));
        assert!(strong_cross_representation_signal(
            "mathematics",
            0.84,
            0.8,
            2,
            2
        ));
        assert!(strong_cross_representation_signal(
            "technology",
            0.7,
            0.65,
            1,
            1
        ));
    }

    #[test]
    fn local_mutation_budget_hard_clamps_symbolic_without_strong_scores() {
        assert_eq!(local_mutation_budget("mathematics", 0.7, 0.78, 0.77, 3), 0);
        assert_eq!(local_mutation_budget("mathematics", 0.8, 0.84, 0.8, 3), 1);
        assert!(local_mutation_budget("technology", 0.4, 0.4, 0.35, 3) > 0);
    }

    #[test]
    fn world_model_repair_generation_queues_grounding_and_causal_probes() {
        let db = Db::open_in_memory().unwrap();
        let world_repo = WorldModelRepo::new(&db);
        world_repo
            .upsert_fact(&Fact {
                domain: "biology".into(),
                subject: "cell_membrane".into(),
                predicate: "regulates".into(),
                value: "transport".into(),
                key: "cell_membrane_regulates_transport".into(),
                confidence: 0.7,
                trust: 0.7,
                evidence_for: 1,
                evidence_against: 0,
                strength: "grounded".into(),
                valid_until: None,
                source: "test".into(),
            })
            .unwrap();
        world_repo
            .upsert_belief(&Belief {
                domain: "biology".into(),
                subject: "cell_membrane".into(),
                predicate: "controls".into(),
                value: "diffusion".into(),
                key: "cell_membrane_controls_diffusion".into(),
                confidence: 0.41,
                evidence_for: 1,
                evidence_against: 1,
                strength: "seeded_from_fact".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();
        world_repo
            .upsert_causal(&CausalLink {
                domain: "biology".into(),
                cause: "membrane_damage".into(),
                effect: "diffusion_changes".into(),
                mechanism: "weak_link".into(),
                confidence: 0.42,
                evidence_count: 1,
                last_observed: Some(Utc::now()),
            })
            .unwrap();

        let wm_delta = WorldModelDelta {
            domains_affected: vec!["biology".into()],
            beliefs_weakened: vec!["cell_membrane_controls_diffusion".into()],
            ..WorldModelDelta::default()
        };

        let created = InternalTaskGenerator
            .generate_world_model_repair_tasks(&db, &["biology".into()], &wm_delta, 2)
            .unwrap();
        assert!(created >= 2);

        let repo = LearningRepo::new(&db);
        let grounded = repo.pending_tasks_by_source("grounded_review", 32).unwrap();
        let uncertainty = repo
            .pending_tasks_by_source("uncertainty_reduction", 32)
            .unwrap();

        assert!(grounded.iter().any(|task| {
            task.last_result
                .get("generator_kind")
                .and_then(serde_json::Value::as_str)
                == Some("world_model_repair")
        }));
        assert!(uncertainty.iter().any(|task| {
            task.last_result
                .get("repair_kind")
                .and_then(serde_json::Value::as_str)
                == Some("causal_mechanism")
        }));
    }

    #[test]
    fn generate_verified_explanation_tasks_skips_worked_solution_blobs() {
        let db = Db::open_in_memory().unwrap();
        let created = InternalTaskGenerator
            .generate_verified_explanation_tasks(
                &db,
                vec![json!({
                    "domain": "logic",
                    "subject": "### 1. Problem Statement Solve x",
                    "explanation": "Solution Strategy: We will solve for y and then convert back to x. Final Answer: 4"
                })],
                1,
            )
            .unwrap();
        assert_eq!(created, 0);
        let pending = LearningRepo::new(&db)
            .pending_tasks_by_source("grounded_review", 8)
            .unwrap();
        assert!(pending.is_empty());
    }

    #[test]
    fn distribution_shift_probes_generate_heldout_variants() {
        let db = Db::open_in_memory().unwrap();
        EpisodesRepo::new(&db)
            .insert(&sare_memory::Episode {
                uuid: uuid::Uuid::new_v4(),
                created_at: Utc::now(),
                domain: "biology".into(),
                problem: "cell membranes control diffusion".into(),
                solved: true,
                steps: 3,
                final_energy: Some(1.0),
                transforms: vec!["explain".into()],
                signature: None,
                metadata: serde_json::json!({}),
            })
            .unwrap();

        let mut self_model = SelfModelSnapshot::default();
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "biology".into(),
                solve_rate: 0.58,
                pending_tasks: 0,
                unstable_concept_count: 0,
                priority: 1.2,
            });

        let created = InternalTaskGenerator
            .generate_distribution_shift_probes(&db, &self_model, 2)
            .unwrap();
        assert!(created > 0);

        let tasks = LearningRepo::new(&db)
            .pending_tasks_by_source("transfer_probe", 32)
            .unwrap();
        assert!(tasks.iter().any(|task| {
            task.last_result
                .get("generator_kind")
                .and_then(serde_json::Value::as_str)
                == Some("distribution_shift_probe")
        }));
    }

    #[test]
    fn cross_representation_followups_use_semantic_representation_shift() {
        let db = Db::open_in_memory().unwrap();
        EpisodesRepo::new(&db)
            .insert(&sare_memory::Episode {
                uuid: uuid::Uuid::new_v4(),
                created_at: Utc::now(),
                domain: "chemistry".into(),
                problem: "PV = nRT".into(),
                solved: true,
                steps: 2,
                final_energy: Some(1.0),
                transforms: vec!["rewrite".into()],
                signature: None,
                metadata: serde_json::json!({}),
            })
            .unwrap();
        let repo = LearningRepo::new(&db);
        repo.upsert_artifact(&sare_memory::ArtifactRecord {
            artifact_key: "artifact::knowledge::eq".into(),
            domain: "knowledge".into(),
            source_kind: "book".into(),
            source_locator: "test://book".into(),
            title: "Gas state relationship".into(),
            verified: true,
            priority_boost: 1.0,
            reused_in_solving: 2,
            heldout_target_wins: 2,
            heldout_target_tests: 2,
            free_solve_gain: 1.0,
            payload: serde_json::json!({"expression":"pressure volume temperature amount of gas relationship"}),
        })
        .unwrap();

        let created = InternalTaskGenerator
            .generate_cross_representation_followups(&db, &SelfModelSnapshot::default(), 2)
            .unwrap();
        assert!(created > 0);

        let tasks = repo.pending_tasks_by_source("transfer_probe", 32).unwrap();
        assert!(tasks.iter().any(|task| {
            task.last_result
                .get("generator_kind")
                .and_then(serde_json::Value::as_str)
                == Some("cross_representation_followup")
        }));
    }

    #[test]
    fn distribution_shift_skips_semantically_empty_symbolic_formulae() {
        let db = Db::open_in_memory().unwrap();
        EpisodesRepo::new(&db)
            .insert(&sare_memory::Episode {
                uuid: uuid::Uuid::new_v4(),
                created_at: Utc::now(),
                domain: "technology".into(),
                problem: "x * 1083".into(),
                solved: true,
                steps: 1,
                final_energy: Some(1.0),
                transforms: vec!["rewrite".into()],
                signature: None,
                metadata: serde_json::json!({}),
            })
            .unwrap();

        let created = InternalTaskGenerator
            .generate_distribution_shift_probes(&db, &SelfModelSnapshot::default(), 2)
            .unwrap();
        assert_eq!(created, 0);
    }

    #[test]
    fn cross_representation_followups_skip_semantically_empty_symbolic_formulae() {
        let db = Db::open_in_memory().unwrap();
        EpisodesRepo::new(&db)
            .insert(&sare_memory::Episode {
                uuid: uuid::Uuid::new_v4(),
                created_at: Utc::now(),
                domain: "technology".into(),
                problem: "x * 1083".into(),
                solved: true,
                steps: 1,
                final_energy: Some(1.0),
                transforms: vec!["rewrite".into()],
                signature: None,
                metadata: serde_json::json!({}),
            })
            .unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&sare_memory::ArtifactRecord {
                artifact_key: "artifact::knowledge::formula".into(),
                domain: "knowledge".into(),
                source_kind: "book".into(),
                source_locator: "test://book".into(),
                title: "Formula note".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 1,
                heldout_target_wins: 1,
                heldout_target_tests: 1,
                free_solve_gain: 0.5,
                payload: serde_json::json!({"expression":"technology multiplier relationship"}),
            })
            .unwrap();

        let created = InternalTaskGenerator
            .generate_cross_representation_followups(&db, &SelfModelSnapshot::default(), 2)
            .unwrap();
        assert_eq!(created, 0);
    }

    #[test]
    fn canonical_followup_seed_strips_nested_prompt_wrappers() {
        let seed = canonical_followup_seed(
            "Restate this idea in different words: Apply the same idea to a fresh encyclopedia case: Apply this knowledge idea to a concrete encyclopedia case: cell membranes control diffusion",
        )
        .unwrap();
        assert_eq!(seed, "cell membranes control diffusion");
    }

    #[test]
    fn surprise_generation_skips_semantically_empty_symbolic_formulae() {
        let db = Db::open_in_memory().unwrap();
        EpisodesRepo::new(&db)
            .insert(&sare_memory::Episode {
                uuid: uuid::Uuid::new_v4(),
                created_at: Utc::now(),
                domain: "technology".into(),
                problem: "x * 1083".into(),
                solved: true,
                steps: 1,
                final_energy: Some(1.0),
                transforms: vec!["rewrite".into()],
                signature: None,
                metadata: serde_json::json!({}),
            })
            .unwrap();

        let created = InternalTaskGenerator
            .generate_from_surprise(&db, "technology", 2.5, 2)
            .unwrap();
        assert_eq!(created, 0);
    }

    #[test]
    fn eval_verified_abstraction_emits_transfer_task() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&sare_memory::ArtifactRecord {
                artifact_key: "artifact::technology::pipeline".into(),
                domain: "technology".into(),
                source_kind: "book".into(),
                source_locator: "test://book".into(),
                title: "Pipeline note".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 2,
                heldout_target_wins: 1,
                heldout_target_tests: 1,
                free_solve_gain: 0.3,
                payload: serde_json::json!({
                    "expression": "A request pipeline trades latency for throughput when batching is enabled"
                }),
            })
            .unwrap();
        let abstraction = AbstractionRecord {
            id: "abstraction::algebra::identity".into(),
            kind: AbstractionKind::RewriteRule,
            status: AbstractionStatus::EvalVerified,
            origin: AbstractionOrigin::RuleInduction,
            canonical_form: "x + 0 => x".into(),
            description: "additive identity".into(),
            domain: "algebra".into(),
            source_domains: vec!["algebra".into()],
            representation_family: "symbolic".into(),
            structural_role: Some("identity".into()),
            prerequisites: vec![],
            invariants: vec!["value_preserved".into()],
            support_count: 3,
            eval_pass_rate: 1.0,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.8,
            novelty: 0.4,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: None,
            last_transfer_at: None,
            last_used_at: None,
            payload: serde_json::json!({"transform_id": "add_zero_elim"}),
        };
        AbstractionRepo::new(&db).upsert(&abstraction).unwrap();

        let created = InternalTaskGenerator
            .generate_from_transfer_opportunities(&db, 2)
            .unwrap();
        assert!(created >= 1);

        let tasks = LearningRepo::new(&db)
            .pending_tasks_by_source("transfer_probe", 32)
            .unwrap();
        assert!(tasks.iter().any(|task| {
            task.artifact_key
                .starts_with("abstraction_transfer::abstraction::algebra::identity::")
                && task.suite_name == "abstraction_transfer::algebra::technology"
        }));
    }

    #[test]
    fn repeated_generation_dedupes_abstraction_transfer_tasks() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .upsert_artifact(&sare_memory::ArtifactRecord {
                artifact_key: "artifact::technology::queue".into(),
                domain: "technology".into(),
                source_kind: "book".into(),
                source_locator: "test://book".into(),
                title: "Queue note".into(),
                verified: true,
                priority_boost: 1.0,
                reused_in_solving: 1,
                heldout_target_wins: 1,
                heldout_target_tests: 2,
                free_solve_gain: 0.2,
                payload: serde_json::json!({
                    "expression": "A service scales worker count with queue depth"
                }),
            })
            .unwrap();
        AbstractionRepo::new(&db)
            .upsert(&AbstractionRecord {
                id: "abstraction::algebra::identity".into(),
                kind: AbstractionKind::RewriteRule,
                status: AbstractionStatus::EvalVerified,
                origin: AbstractionOrigin::RuleInduction,
                canonical_form: "x + 0 => x".into(),
                description: "additive identity".into(),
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
                confidence: 0.7,
                novelty: 0.4,
                reuse_count: 0,
                failure_count: 0,
                last_verified_at: None,
                last_transfer_at: None,
                last_used_at: None,
                payload: serde_json::json!({"transform_id": "add_zero_elim"}),
            })
            .unwrap();

        let first = InternalTaskGenerator
            .generate_from_transfer_opportunities(&db, 2)
            .unwrap();
        let second = InternalTaskGenerator
            .generate_from_transfer_opportunities(&db, 2)
            .unwrap();
        assert!(first >= 1);
        assert_eq!(second, 0);
    }

    #[test]
    fn transfer_generation_limits_near_when_mid_and_far_are_scarce() {
        let mut per_distance = HashMap::new();
        per_distance.insert("near".to_string(), 2);
        per_distance.insert("mid".to_string(), 0);
        per_distance.insert("far".to_string(), 0);
        assert!(transfer_distance_saturated(
            &per_distance,
            &TransferDistance::Near
        ));
        assert!(!transfer_distance_saturated(
            &per_distance,
            &TransferDistance::Far
        ));
    }
}
