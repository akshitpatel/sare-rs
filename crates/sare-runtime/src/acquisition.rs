use anyhow::Result;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use sare_memory::{ArtifactRecord, Db, Episode, LearningRepo, LearningTask, TransferEvent};
use serde_json::json;

use crate::text_hygiene::compact_grounded_claim;

const WEAK_DOMAINS: &[&str] = &[
    "mathematics",
    "physics",
    "chemistry",
    "technology",
    "word_problems",
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AcquisitionSuggestion {
    pub domain: String,
    pub source_kind: String,
    pub source_locator: String,
    pub title: String,
    pub verified: bool,
    pub priority_boost: f64,
}

#[derive(Debug, Clone, Default)]
pub struct AcquisitionPlanner;

#[derive(Debug, Clone, Copy)]
struct TransferSuiteSpec {
    id: &'static str,
    source_domain: &'static str,
    target_domain: &'static str,
    expression: &'static str,
    source_role: &'static str,
    proposed_transform: &'static str,
}

impl AcquisitionPlanner {
    pub fn suggestions_for_domains<'a>(
        &self,
        domains: impl IntoIterator<Item = &'a str>,
    ) -> Vec<AcquisitionSuggestion> {
        let mut out = Vec::new();
        for domain in domains {
            let rows = match domain {
                "mathematics" => vec![
                    sug(
                        domain,
                        "dataset",
                        "gsm8k_test.jsonl",
                        "GSM8K held-out word problems",
                        true,
                        1.0,
                    ),
                    sug(
                        domain,
                        "dataset",
                        "aqua_train.json",
                        "AQUA algebra reasoning",
                        true,
                        0.9,
                    ),
                ],
                "physics" => vec![
                    sug(
                        domain,
                        "book",
                        "physics_grounding_notes",
                        "Grounded physics notes",
                        true,
                        0.9,
                    ),
                    sug(
                        domain,
                        "wikipedia",
                        "physics",
                        "Physics concept survey",
                        false,
                        0.3,
                    ),
                ],
                "chemistry" => vec![
                    sug(
                        domain,
                        "dataset",
                        "mmlu_domains.jsonl",
                        "Chemistry MMLU slice",
                        true,
                        0.9,
                    ),
                    sug(
                        domain,
                        "book",
                        "stoichiometry_reference",
                        "Stoichiometry worked examples",
                        true,
                        0.8,
                    ),
                ],
                "technology" => vec![
                    sug(
                        domain,
                        "book",
                        "systems_design_notes",
                        "Technology/system design notes",
                        true,
                        0.7,
                    ),
                    sug(
                        domain,
                        "wikipedia",
                        "technology",
                        "Technology survey",
                        false,
                        0.3,
                    ),
                ],
                "word_problems" => vec![
                    sug(
                        domain,
                        "dataset",
                        "gsm8k_test.jsonl",
                        "Word problem held-out set",
                        true,
                        1.0,
                    ),
                    sug(
                        domain,
                        "dataset",
                        "aqua_train.json",
                        "Word problem distractor set",
                        true,
                        0.8,
                    ),
                ],
                _ => vec![sug(
                    domain,
                    "dataset",
                    "fallback_tasks",
                    &format!("Fallback tasks for {domain}"),
                    false,
                    0.5,
                )],
            };
            let rows = if symbolic_bias_domain(domain) && !WEAK_DOMAINS.contains(&domain) {
                Vec::new()
            } else {
                rows
            };
            out.extend(rows);
        }
        out
    }

    pub fn weak_domain_defaults(&self) -> Vec<AcquisitionSuggestion> {
        self.suggestions_for_domains(WEAK_DOMAINS.iter().copied())
    }

    pub fn as_artifact(&self, suggestion: &AcquisitionSuggestion) -> ArtifactRecord {
        ArtifactRecord {
            artifact_key: format!(
                "{}::{}::{}",
                suggestion.domain, suggestion.source_kind, suggestion.source_locator
            ),
            domain: suggestion.domain.clone(),
            source_kind: suggestion.source_kind.clone(),
            source_locator: suggestion.source_locator.clone(),
            title: suggestion.title.clone(),
            verified: suggestion.verified,
            priority_boost: suggestion.priority_boost,
            reused_in_solving: 0,
            heldout_target_wins: 0,
            heldout_target_tests: 0,
            free_solve_gain: 0.0,
            payload: json!({
                "suggested_for": suggestion.domain,
                "source_locator": suggestion.source_locator,
            }),
        }
    }

    pub fn heldout_tasks_for_suggestion(
        &self,
        suggestion: &AcquisitionSuggestion,
    ) -> Vec<LearningTask> {
        build_heldout_tasks(suggestion, heldout_templates_for_suggestion(suggestion))
    }

    pub fn heldout_tasks_for_suggestion_with_repo(
        &self,
        repo: &LearningRepo<'_>,
        suggestion: &AcquisitionSuggestion,
    ) -> anyhow::Result<Vec<LearningTask>> {
        let expressions = ranked_heldout_templates_for_suggestion(repo, suggestion)?;
        Ok(build_heldout_tasks(suggestion, expressions))
    }

    pub fn preview_ranked_heldout_expressions(
        &self,
        repo: &LearningRepo<'_>,
        suggestion: &AcquisitionSuggestion,
    ) -> anyhow::Result<Vec<String>> {
        ranked_heldout_templates_for_suggestion(repo, suggestion)
    }
}

fn build_heldout_tasks(
    suggestion: &AcquisitionSuggestion,
    expressions: Vec<String>,
) -> Vec<LearningTask> {
    expressions
        .into_iter()
        .map(|expression| LearningTask {
            task_key: format!(
                "heldout::{}::{:016x}",
                suggestion.domain,
                stable_expression_key(&suggestion.domain, &expression)
            ),
            domain: suggestion.domain.clone(),
            expression,
            source_kind: suggestion.source_kind.clone(),
            artifact_key: format!(
                "{}::{}::{}",
                suggestion.domain, suggestion.source_kind, suggestion.source_locator
            ),
            suite_name: suite_name_for_domain(&suggestion.domain).to_string(),
            priority: suggestion.priority_boost,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({}),
        })
        .collect()
}

impl AcquisitionPlanner {
    pub fn transfer_suite_tasks(&self, db: &Db) -> Result<Vec<LearningTask>> {
        let repo = LearningRepo::new(db);
        let analogy = crate::analogy::AnalogyEngine::load_or_default(db)?;
        let verified_suites = repo
            .transfer_suite_rows()?
            .into_iter()
            .filter(|row| row.verified_pass_rate > 0.0)
            .map(|row| (row.source_domain, row.target_domain))
            .collect::<std::collections::HashSet<_>>();

        let mut tasks = Vec::new();
        for (idx, spec) in transfer_suite_specs().iter().enumerate() {
            let mut source_role = spec.source_role.to_string();
            let mut proposed_transform = spec.proposed_transform.to_string();
            let mut bootstrap_source = "heuristic_fallback";

            if let Some(hyp) = analogy.verified_transfers().into_iter().find(|hyp| {
                hyp.source_domain == spec.source_domain && hyp.target_domain == spec.target_domain
            }) {
                source_role = hyp.source_role.clone();
                proposed_transform = hyp.proposed_transform.clone();
                bootstrap_source = "analogy_verified";
            } else if let Some(hyp) = analogy
                .suggestions_for_domain(spec.target_domain)
                .into_iter()
                .find(|hyp| hyp.source_domain == spec.source_domain)
            {
                source_role = hyp.source_role.clone();
                proposed_transform = hyp.proposed_transform.clone();
                bootstrap_source = "analogy_pending";
            }

            if !verified_suites.contains(&(
                spec.source_domain.to_string(),
                spec.target_domain.to_string(),
            )) {
                repo.upsert_transfer_event(&TransferEvent {
                    source_domain: spec.source_domain.to_string(),
                    target_domain: spec.target_domain.to_string(),
                    source_role: source_role.clone(),
                    proposed_transform: proposed_transform.clone(),
                    status: "verified".into(),
                    verified: true,
                    evaluation_type: "bootstrap_transfer".into(),
                    heldout_target_wins: 0,
                    heldout_target_tests: 0,
                    delta: None,
                    verified_at: Some(Utc::now()),
                    solve_uuid: None,
                    metadata: json!({
                        "suite_name": spec.id,
                        "bootstrap_source": bootstrap_source,
                        "expression": spec.expression,
                    }),
                })?;
            }

            tasks.push(LearningTask {
                task_key: format!("suite::{}::{idx}", spec.id),
                domain: spec.target_domain.to_string(),
                expression: spec.expression.to_string(),
                source_kind: "transfer_suite".into(),
                artifact_key: format!("transfer::{}::{}", spec.source_domain, spec.target_domain),
                suite_name: spec.id.to_string(),
                priority: 1.25,
                heldout: true,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: json!({
                    "source_domain": spec.source_domain,
                    "target_domain": spec.target_domain,
                    "source_role": source_role,
                    "proposed_transform": proposed_transform,
                    "bootstrap_source": bootstrap_source,
                }),
            });
        }
        Ok(tasks)
    }

    pub fn retention_task_for_episode(&self, episode: &Episode) -> LearningTask {
        let is_weak_domain = matches!(
            episode.domain.as_str(),
            "mathematics" | "physics" | "chemistry" | "technology" | "word_problems"
        );
        let artifact_key = episode
            .metadata
            .get("artifact_key")
            .and_then(serde_json::Value::as_str)
            .map(ToString::to_string)
            .unwrap_or_else(|| format!("retention::{}", episode.domain));
        let expression_key = stable_expression_key(&episode.domain, &episode.problem);
        LearningTask {
            task_key: format!("retention::{}::{:016x}", episode.domain, expression_key),
            domain: episode.domain.clone(),
            expression: retention_review_expression(&episode.domain, &episode.problem),
            source_kind: "retention_review".into(),
            artifact_key,
            suite_name: format!("retention::{}", episode.domain),
            priority: if is_weak_domain { 1.6 } else { 1.0 },
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({
                "origin": "recent_success",
                "episode_uuid": episode.uuid.to_string(),
            }),
        }
    }

    pub fn grounded_task_for_episode(&self, episode: &Episode) -> LearningTask {
        let is_weak_domain = matches!(
            episode.domain.as_str(),
            "mathematics" | "physics" | "chemistry" | "technology" | "word_problems"
        );
        let expression_key = stable_expression_key(&episode.domain, &episode.problem);
        LearningTask {
            task_key: format!("grounded::{}::{:016x}", episode.domain, expression_key),
            domain: episode.domain.clone(),
            expression: grounded_review_expression(&episode.domain, &episode.problem),
            source_kind: "grounded_review".into(),
            artifact_key: episode
                .metadata
                .get("artifact_key")
                .and_then(serde_json::Value::as_str)
                .map(ToString::to_string)
                .unwrap_or_else(|| format!("grounded::{}", episode.domain)),
            suite_name: format!("grounded::{}", episode.domain),
            priority: if is_weak_domain { 1.8 } else { 1.1 },
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: json!({
                "origin": "recent_failure",
                "episode_uuid": episode.uuid.to_string(),
            }),
        }
    }
}

fn stable_expression_key(domain: &str, expression: &str) -> u64 {
    let mut hasher = DefaultHasher::new();
    domain.hash(&mut hasher);
    expression.trim().hash(&mut hasher);
    hasher.finish()
}

fn transfer_suite_specs() -> [TransferSuiteSpec; 3] {
    [
        TransferSuiteSpec {
            id: "logic_to_reasoning",
            source_domain: "logic",
            target_domain: "reasoning",
            expression: "A monitoring system raises an alert only if the pump is active and either pressure or temperature exceeds the limit",
            source_role: "deductive_inference",
            proposed_transform: "bootstrap_logic_deduction_to_reasoning",
        },
        TransferSuiteSpec {
            id: "science_to_technology",
            source_domain: "science",
            target_domain: "technology",
            expression: "A cooling controller must adjust fan speed when heat output rises faster than airflow capacity",
            source_role: "causal_mechanism",
            proposed_transform: "bootstrap_science_mechanism_to_technology",
        },
        TransferSuiteSpec {
            id: "mathematics_to_word_problems",
            source_domain: "mathematics",
            target_domain: "word_problems",
            expression: "A technician measures two rates and compares total throughput",
            source_role: "equation_mapping",
            proposed_transform: "bootstrap_mathematics_mapping_to_word_problems",
        },
    ]
}

fn retention_review_expression(domain: &str, expression: &str) -> String {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return grounded_fallback_prompt(domain, trimmed);
    }
    if semantically_thin_symbolic_expression(domain, trimmed) {
        return grounded_fallback_prompt(domain, trimmed);
    }
    trimmed.to_string()
}

fn grounded_review_expression(domain: &str, expression: &str) -> String {
    let trimmed = expression.trim();
    if trimmed.is_empty() {
        return grounded_fallback_prompt(domain, trimmed);
    }
    let Some(trimmed) = compact_grounded_claim(trimmed) else {
        return grounded_fallback_prompt(domain, expression);
    };
    if semantically_thin_symbolic_expression(domain, &trimmed) {
        return grounded_fallback_prompt(domain, &trimmed);
    }
    if looks_formulaic_expression(&trimmed) {
        return grounded_relation_check(domain, &trimmed);
    }
    grounded_check_prompt(domain, &trimmed)
}

fn grounded_fallback_prompt(domain: &str, expression: &str) -> String {
    let trimmed = expression.trim();
    if !trimmed.is_empty()
        && looks_formulaic_expression(trimmed)
        && meaningful_formula_expression(trimmed)
    {
        return grounded_relation_check(domain, trimmed);
    }
    let prompts = grounded_fallback_templates(domain);
    let idx = (stable_expression_key(domain, trimmed) as usize) % prompts.len();
    prompts[idx].to_string()
}

fn grounded_fallback_templates(domain: &str) -> &'static [&'static str] {
    match domain {
        "physics" => &[
            "Grounded causal check: identify cause, effect, and mechanism linking force, mass, motion, or distance in a physical system.",
            "Grounded relation check: identify the concrete entities and measurable relation in a physical constraint case.",
        ],
        "chemistry" => &[
            "Grounded causal check: identify cause, effect, and mechanism linking pressure, temperature, concentration, or reaction behavior.",
            "Grounded concrete-case check: name one chemistry case and the governing relation between reactants, products, and an observable change.",
        ],
        "technology" => &[
            "Grounded concrete-case check: name one real system case and the governing relation involving load, latency, throughput, or coordination cost.",
            "Grounded causal check: identify cause, effect, and mechanism for a technology constraint propagating through a system.",
        ],
        "word_problems" => &[
            "Grounded relation check: identify the concrete quantities and governing relation in a real quantitative scenario.",
            "Grounded concrete-case check: name one real-world case and the numeric constraint that changes the rest of the problem state.",
        ],
        _ => &[
            "Grounded causal check: identify cause, effect, and mechanism for a real system relationship.",
            "Grounded procedure check: identify ordered steps and the preserved invariant for a real system procedure.",
        ],
    }
}

fn grounded_check_prompt(domain: &str, expression: &str) -> String {
    match grounded_prompt_shape(expression) {
        "causal" => grounded_causal_check(domain, expression),
        "procedural" => grounded_procedure_check(domain, expression),
        "concrete_case" => grounded_concrete_case_check(domain, expression),
        _ => grounded_relation_check(domain, expression),
    }
}

fn grounded_prompt_shape(expression: &str) -> &'static str {
    let lower = expression.to_ascii_lowercase();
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
        "procedural"
    } else if [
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
        "concrete_case"
    } else if [
        "because",
        "causes",
        "leads to",
        "results in",
        "why ",
        "how ",
        "mechanism",
        "constrain",
        "affect",
        "effect",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
    {
        "causal"
    } else {
        "relation"
    }
}

fn grounded_relation_check(domain: &str, expression: &str) -> String {
    format!(
        "Grounded relation check: identify the concrete entities and relation for this {} claim: {}",
        domain,
        expression.trim()
    )
}

fn grounded_causal_check(domain: &str, expression: &str) -> String {
    format!(
        "Grounded causal check: identify cause, effect, and mechanism for this {} claim: {}",
        domain,
        expression.trim()
    )
}

fn grounded_procedure_check(domain: &str, expression: &str) -> String {
    format!(
        "Grounded procedure check: identify ordered steps and the preserved invariant for this {} task: {}",
        domain,
        expression.trim()
    )
}

fn grounded_concrete_case_check(domain: &str, expression: &str) -> String {
    format!(
        "Grounded concrete-case check: name one real {} case and the governing relation for: {}",
        domain,
        expression.trim()
    )
}

fn semantically_thin_symbolic_expression(domain: &str, expression: &str) -> bool {
    if symbolic_bias_domain(domain) {
        return false;
    }
    if !looks_formulaic_expression(expression) {
        return false;
    }
    !meaningful_formula_expression(expression)
}

fn meaningful_formula_expression(expression: &str) -> bool {
    let lower = expression.to_ascii_lowercase();
    if [
        "pressure",
        "volume",
        "temperature",
        "enthalpy",
        "energy",
        "velocity",
        "force",
        "mass",
        "rate",
        "concentration",
        "diffusion",
        "reaction",
        "cache",
        "queue",
        "latency",
        "throughput",
        "replica",
        "retry",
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
    let alpha_tokens: Vec<_> = expression
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()))
        .collect();
    alpha_tokens.iter().filter(|token| token.len() > 1).count() >= 2
}

fn looks_formulaic_expression(expression: &str) -> bool {
    let compact = expression.trim();
    if compact.is_empty() || compact.len() > 96 {
        return false;
    }
    let has_operator = compact.contains('=')
        || compact.contains('+')
        || compact.contains('-')
        || compact.contains('*')
        || compact.contains('/')
        || compact.contains('^')
        || compact.contains("->");
    let punctuation_ratio = compact
        .chars()
        .filter(|ch| !ch.is_ascii_alphanumeric() && !ch.is_ascii_whitespace())
        .count() as f64
        / compact.len() as f64;
    has_operator && punctuation_ratio >= 0.05
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn sug(
    domain: &str,
    source_kind: &str,
    source_locator: &str,
    title: &str,
    verified: bool,
    priority_boost: f64,
) -> AcquisitionSuggestion {
    AcquisitionSuggestion {
        domain: domain.to_string(),
        source_kind: source_kind.to_string(),
        source_locator: source_locator.to_string(),
        title: title.to_string(),
        verified,
        priority_boost,
    }
}

fn heldout_templates(domain: &str) -> &'static [&'static str] {
    match domain {
        "mathematics" | "arithmetic" => &[
            "A field sensor samples 18 readings over 3 windows and discards the noisiest 2 before averaging",
            "A mixer runs at 12 units per minute for 4 minutes, then drops to half speed for 6 more",
            "A storage tank is 3/4 full, loses 12 liters, then is refilled by one third of its remaining volume",
            "A robot completes 5 passes with 8 checks each, then repeats 2 failed checks from every pass",
            "A shipment is split equally across 6 hubs, and 4 extra crates are added to each hub",
        ],
        "algebra" => &[
            "If throughput x rises by 2 units while latency y drops by 1, explain how the total service margin changes",
            "A controller doubles signal x and distributes it across a buffer of y + 3 channels",
            "Two competing flows m and n diverge, then their difference is amplified by the same policy twice",
            "Resource a is shared over link b while backup c is multiplied by demand d",
            "A system compares x - 1 stable nodes against x + 1 unstable nodes after a rollout",
        ],
        "physics" => &[
            "Explain how acceleration changes when the same force acts on a lighter cart",
            "Describe how final velocity changes after steady acceleration over a longer time",
            "Compare the kinetic energy of two objects with equal mass but different velocity",
            "Explain why pressure rises when the same force is applied over a smaller area",
            "Compare the work done when the same force moves an object across different distances",
        ],
        "chemistry" => &[
            "Explain how pressure, volume, temperature, and amount of gas constrain the same physical state",
            "Describe when products end up lower in enthalpy than reactants and what that implies",
            "Explain when free energy predicts that a reaction will proceed without added work",
            "Compare how reaction rate changes when concentration rises for both reactants",
            "Describe what happens to gas concentration when the same number of particles is compressed into a smaller volume",
        ],
        "technology" => &[
            "A cache warms slowly after deploy and misses spike until repeated requests stabilize the hot set",
            "A service scales worker count with queue depth but pays coordination cost at high concurrency",
            "A retry policy must distinguish transient failures from deterministic validation failures",
            "A database replica falls behind during bursts and catches up once write pressure drops",
            "A request pipeline trades latency for throughput when batching is enabled",
        ],
        "word_problems" => &[
            "A cyclist travels 12 miles in 2 hours, then increases speed by 3 mph",
            "A tank loses 5 percent of volume every hour, then gains 2 units",
            "A batch costs $120 and saves 18 percent while meeting target",
            "If workload doubles, memory doubles but bandwidth grows by 1.6x",
            "A recipe uses 2.5 parts salt and 7 parts flour, scaled by 4",
        ],
        "logic" => &[
            "A and (B or C)",
            "not A or (A and B)",
            "(A or B) and (not A or C)",
            "A implies B",
            "(A and B) or (A and not B)",
            "not (A and false)",
            "A or (not A)",
            "not (A or B)",
        ],
        _ => &[],
    }
}

fn heldout_templates_for_suggestion(suggestion: &AcquisitionSuggestion) -> Vec<String> {
    let static_templates = heldout_templates(&suggestion.domain);
    if !static_templates.is_empty() {
        return expand_static_heldout_templates(&suggestion.domain, static_templates);
    }
    dedup_strings(vec![
        format!(
            "Grounded causal check: In {}, identify one concrete cause -> effect link and cite the supporting evidence",
            suggestion.domain
        ),
        format!(
            "Grounded procedure check: In {}, identify one concrete ordered step that preserves an invariant and cite the supporting evidence",
            suggestion.domain
        ),
        format!(
            "Grounded relation check: In {}, identify one linked system constraint relationship and cite the supporting evidence",
            suggestion.domain
        ),
        format!(
            "Grounded concrete-case check: In {}, explain one concrete case, the governing constraint, and the observed outcome",
            suggestion.domain
        ),
        format!(
            "Grounded critique check: In {}, describe one failure mode or counterexample that breaks a naive explanation",
            suggestion.domain
        ),
    ])
}

fn expand_static_heldout_templates(domain: &str, templates: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for template in templates {
        let trimmed = template.trim();
        if trimmed.is_empty() {
            continue;
        }
        out.push(trimmed.to_string());
        for frame in heldout_prompt_frames(domain) {
            out.push(format_heldout_variant(domain, frame, trimmed));
        }
    }
    dedup_strings(out)
}

fn heldout_prompt_frames(domain: &str) -> &'static [&'static str] {
    match domain {
        "technology" | "code" => &[
            "Explain the main bottleneck, tradeoff, and stabilizing mechanism in this system: {}",
            "Identify the likely failure mode, the trigger, and the recovery path in this system: {}",
            "Describe how throughput, latency, coordination cost, or backpressure changes in this scenario: {}",
        ],
        "chemistry" => &[
            "Explain the governing chemistry relationship, the constraint, and one observable effect: {}",
            "Compare the cause, consequence, and limiting factor in this chemistry case: {}",
            "Give one concrete chemistry mechanism and one failure condition for this scenario: {}",
        ],
        "physics" => &[
            "Explain the physical mechanism, conserved quantity, and observable consequence here: {}",
            "Compare the driving force, resistance, and resulting motion or state change here: {}",
            "Give one concrete physical case and the limiting factor in this scenario: {}",
        ],
        "mathematics" | "arithmetic" | "algebra" | "word_problems" => &[
            "Explain the invariant, the changed quantity, and the final computed effect here: {}",
            "Compare the initial state, operation sequence, and resulting quantity here: {}",
            "Give a concrete worked-case interpretation for this scenario: {}",
        ],
        _ => &[
            "Explain the governing relation, one concrete case, and one counterexample here: {}",
            "Describe the mechanism, constraint, and failure mode in this scenario: {}",
        ],
    }
}

fn format_heldout_variant(_domain: &str, frame: &str, template: &str) -> String {
    if frame.contains("{}") {
        frame.replacen("{}", template, 1)
    } else {
        format!("{frame} {template}")
    }
}

fn dedup_strings(values: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for value in values {
        let trimmed = value.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.clone()) {
            out.push(trimmed);
        }
    }
    out
}

fn ranked_heldout_templates_for_suggestion(
    repo: &LearningRepo<'_>,
    suggestion: &AcquisitionSuggestion,
) -> anyhow::Result<Vec<String>> {
    let mut ranked: Vec<_> = heldout_templates_for_suggestion(suggestion)
        .into_iter()
        .map(|expression| {
            let recent_attempts = repo
                .recent_expression_attempt_count(&suggestion.domain, &expression, 24 * 60)
                .unwrap_or(0);
            let recent_successes = repo
                .recent_expression_success_count(&suggestion.domain, &expression, 7 * 24 * 60)
                .unwrap_or(0);
            let tie = stable_expression_key(
                &suggestion.domain,
                &format!(
                    "{}::{}::{}",
                    suggestion.source_locator, suggestion.title, expression
                ),
            );
            (recent_successes, recent_attempts, tie, expression)
        })
        .collect();
    ranked.sort_by(|a, b| {
        a.0.cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    Ok(ranked
        .into_iter()
        .map(|(_, _, _, expression)| expression)
        .collect())
}

fn suite_name_for_domain(domain: &str) -> &'static str {
    match domain {
        "mathematics" => "mathematics_to_word_problems",
        "physics" => "science_to_technology",
        "chemistry" => "science_to_technology",
        "technology" => "science_to_technology",
        "word_problems" => "mathematics_to_word_problems",
        _ => "general_suite",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analogy::{AnalogyEngine, HypothesisStatus, TransferHypothesis};
    use sare_memory::{Db, EpisodesRepo, LearningRepo};

    #[test]
    fn planner_returns_weak_domain_defaults() {
        let planner = AcquisitionPlanner;
        let rows = planner.weak_domain_defaults();
        assert!(rows
            .iter()
            .any(|row| row.domain == "mathematics" && row.source_kind == "dataset"));
        assert!(rows.iter().any(|row| row.domain == "technology"));
    }

    #[test]
    fn planner_creates_heldout_tasks() {
        let planner = AcquisitionPlanner;
        let suggestion = planner
            .weak_domain_defaults()
            .into_iter()
            .find(|s| s.domain == "mathematics")
            .unwrap();
        let tasks = planner.heldout_tasks_for_suggestion(&suggestion);
        assert!(!tasks.is_empty());
        assert!(tasks.iter().all(|t| t.heldout));
    }

    #[test]
    fn planner_creates_transfer_suite_tasks() {
        let db = Db::open_in_memory().unwrap();
        let planner = AcquisitionPlanner;
        let tasks = planner.transfer_suite_tasks(&db).unwrap();
        assert!(tasks.iter().any(|t| t.suite_name == "logic_to_reasoning"));
    }

    #[test]
    fn transfer_suite_tasks_bootstrap_from_analogy_when_available() {
        let db = Db::open_in_memory().unwrap();
        let mut analogy = AnalogyEngine::new();
        let hyp = TransferHypothesis {
            source_domain: "logic".into(),
            source_transform: "and_true".into(),
            source_role: "identity".into(),
            target_domain: "reasoning".into(),
            proposed_transform: "reasoning_identity".into(),
            proposed_pattern: "identity rule in reasoning".into(),
            confidence: 0.8,
            status: HypothesisStatus::Verified,
            test_results: vec![true, true, true],
        };
        analogy.state.hypotheses.insert(hyp.key(), hyp);
        analogy.persist(&db).unwrap();

        let planner = AcquisitionPlanner;
        let tasks = planner.transfer_suite_tasks(&db).unwrap();
        let task = tasks
            .iter()
            .find(|task| task.suite_name == "logic_to_reasoning")
            .unwrap();
        assert_eq!(task.last_result["bootstrap_source"], "analogy_verified");
        assert_eq!(task.last_result["source_role"], "identity");
        assert_eq!(task.last_result["proposed_transform"], "reasoning_identity");
    }

    #[test]
    fn transfer_suite_tasks_persist_bootstrap_transfer_events() {
        let db = Db::open_in_memory().unwrap();
        let planner = AcquisitionPlanner;
        let _ = planner.transfer_suite_tasks(&db).unwrap();
        let count: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM transfer_events WHERE evaluation_type = 'bootstrap_transfer'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(count, 3);
        let stats = LearningRepo::new(&db).transfer_stats().unwrap();
        assert_eq!(stats.verified_transfer_runs, 0);
        assert_eq!(stats.runtime_transfer_attempts, 0);
    }

    #[test]
    fn planner_creates_retention_tasks() {
        let planner = AcquisitionPlanner;
        let episode = Episode::new("mathematics", "2 + 2", true);
        let task = planner.retention_task_for_episode(&episode);
        assert_eq!(task.source_kind, "retention_review");
        assert!(task.heldout);
        assert!(task.priority > 1.0);
    }

    #[test]
    fn planner_creates_grounded_tasks() {
        let planner = AcquisitionPlanner;
        let episode = Episode::new("physics", "x * 1", false);
        let task = planner.grounded_task_for_episode(&episode);
        assert_eq!(task.source_kind, "grounded_review");
        assert!(task.heldout);
        assert!(task.priority > 1.0);
        assert_ne!(task.expression, "x * 1");
        assert!(
            task.expression.to_ascii_lowercase().contains("physical")
                || task.expression.to_ascii_lowercase().contains("force")
                || task.expression.to_ascii_lowercase().contains("evidence")
        );
    }

    #[test]
    fn grounded_review_expression_falls_back_for_worked_solution_blob() {
        let rendered = grounded_review_expression(
            "technology",
            "### 1. Problem Statement Explain queue depth. Solution Strategy: We will solve for y and then convert back to x. Final Answer: 4",
        );
        assert!(rendered.to_ascii_lowercase().contains("grounded"));
        assert!(!rendered.contains("Solution Strategy"));
        assert!(!rendered.contains("Final Answer"));
    }

    #[test]
    fn planner_rewrites_thin_retention_tasks_in_non_symbolic_domains() {
        let planner = AcquisitionPlanner;
        let episode = Episode::new("technology", "x * 1083", true);
        let task = planner.retention_task_for_episode(&episode);
        assert_eq!(task.source_kind, "retention_review");
        assert_ne!(task.expression, "x * 1083");
        assert!(
            task.expression.to_ascii_lowercase().contains("tradeoff")
                || task.expression.to_ascii_lowercase().contains("constraint")
        );
    }

    #[test]
    fn planner_uses_typed_grounded_fallback_templates_for_generic_domains() {
        let planner = AcquisitionPlanner;
        let suggestion = AcquisitionSuggestion {
            domain: "encyclopedia".into(),
            source_kind: "dataset".into(),
            source_locator: "fallback_tasks".into(),
            title: "Fallback tasks for encyclopedia".into(),
            verified: false,
            priority_boost: 0.5,
        };
        let tasks = planner.heldout_tasks_for_suggestion(&suggestion);
        assert_eq!(tasks.len(), 3);
        assert!(tasks.iter().all(|task| {
            task.expression.starts_with("Grounded causal check:")
                || task.expression.starts_with("Grounded procedure check:")
                || task.expression.starts_with("Grounded relation check:")
        }));
        assert!(tasks
            .iter()
            .all(|task| task.expression.contains("encyclopedia")));
    }

    #[test]
    fn planner_skips_generic_fallback_for_symbolic_domains() {
        let planner = AcquisitionPlanner;
        let rows = planner.suggestions_for_domains(["logic"]);
        assert!(rows.is_empty());
    }

    #[test]
    fn planner_expands_static_technology_templates_into_variant_pool() {
        let planner = AcquisitionPlanner;
        let suggestion = planner
            .weak_domain_defaults()
            .into_iter()
            .find(|s| s.domain == "technology")
            .unwrap();
        let tasks = planner.heldout_tasks_for_suggestion(&suggestion);
        assert!(tasks.len() > 5);
        assert!(tasks
            .iter()
            .any(|task| task.expression.contains("bottleneck")));
        assert!(tasks
            .iter()
            .any(|task| task.expression.contains("failure mode")));
    }

    #[test]
    fn ranked_heldout_templates_push_recently_solved_expression_back() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let planner = AcquisitionPlanner;
        let suggestion = planner
            .weak_domain_defaults()
            .into_iter()
            .find(|s| s.domain == "technology")
            .unwrap();

        let repeated = "A cache warms slowly after deploy and misses spike until repeated requests stabilize the hot set";
        EpisodesRepo::new(&db)
            .insert(&Episode::new("technology", repeated, true))
            .unwrap();

        let ranked = planner
            .preview_ranked_heldout_expressions(&repo, &suggestion)
            .unwrap();
        assert!(!ranked.is_empty());
        assert_ne!(ranked[0], repeated);
        assert!(ranked.iter().any(|expr| expr == repeated));
    }
}
