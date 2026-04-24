use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateGraph {
    pub source_path: String,
    pub source_kind: String,
    pub concepts: Vec<CandidateConcept>,
    pub semantic_equivalences: Vec<CandidateSemanticEquivalence>,
    pub explanations: Vec<CandidateExplanation>,
    pub relations: Vec<CandidateRelation>,
    pub causal_claims: Vec<CandidateCausalClaim>,
    pub procedures: Vec<CandidateProcedure>,
    pub analogies: Vec<CandidateAnalogy>,
    pub inconsistencies: Vec<CandidateInconsistency>,
    pub tasks: Vec<CandidateTask>,
    pub facts: Vec<CandidateFact>,
}

impl CandidateGraph {
    pub fn from_chunks(path: &Path, chunks: &[String]) -> Self {
        let source_kind = infer_source_kind(path);
        let mut graph = Self {
            source_path: path.display().to_string(),
            source_kind,
            concepts: Vec::new(),
            semantic_equivalences: Vec::new(),
            explanations: Vec::new(),
            relations: Vec::new(),
            causal_claims: Vec::new(),
            procedures: Vec::new(),
            analogies: Vec::new(),
            inconsistencies: Vec::new(),
            tasks: Vec::new(),
            facts: Vec::new(),
        };

        for chunk in chunks {
            graph.facts.extend(extract_fact_candidates(chunk));
            graph.tasks.extend(extract_task_candidates(chunk));
            graph
                .semantic_equivalences
                .extend(extract_semantic_equivalence_candidates(chunk));
            graph
                .explanations
                .extend(extract_explanation_candidates(chunk));
            graph.relations.extend(extract_relation_candidates(chunk));
            graph.causal_claims.extend(extract_causal_candidates(chunk));
            graph.procedures.extend(extract_procedure_candidates(chunk));
            graph.analogies.extend(extract_analogy_candidates(chunk));
            graph
                .inconsistencies
                .extend(extract_inconsistency_candidates(chunk));
            graph.concepts.extend(extract_concept_candidates(chunk));
        }

        graph
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateFact {
    pub domain: String,
    pub subject: String,
    pub predicate: String,
    pub value: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateTask {
    pub domain: String,
    pub expression: String,
    pub origin: String,
    pub expected: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateConcept {
    pub domain: String,
    pub label: String,
    pub evidence: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateSemanticEquivalence {
    pub domain: String,
    pub left: String,
    pub right: String,
    pub relation: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateExplanation {
    pub domain: String,
    pub subject: String,
    pub explanation: String,
    pub marker: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateRelation {
    pub domain: String,
    pub lhs: String,
    pub relation: String,
    pub rhs: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateCausalClaim {
    pub domain: String,
    pub cause: String,
    pub effect: String,
    pub mechanism: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateProcedure {
    pub domain: String,
    pub name: String,
    pub steps: Vec<String>,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateAnalogy {
    pub domain: String,
    pub source: String,
    pub target: String,
    pub mapping: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateInconsistency {
    pub domain: String,
    pub left: String,
    pub right: String,
    pub reason: String,
    pub confidence: f64,
}

fn extract_fact_candidates(chunk: &str) -> Vec<CandidateFact> {
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let lower = chunk.to_ascii_lowercase();
    let pairs = [(" is ", "is"), (" are ", "are"), (" means ", "means")];
    for (needle, predicate) in pairs {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let subject = chunk[..lhs.len()].trim();
            let value = chunk[(lhs.len() + needle.len())..].trim();
            if subject.len() >= 2
                && value.len() >= 2
                && subject.len() <= 140
                && value.len() <= 220
                && !is_noisy_candidate_text(subject)
                && !is_noisy_candidate_text(value)
            {
                return vec![CandidateFact {
                    domain: infer_domain_from_text(chunk),
                    subject: subject.to_string(),
                    predicate: predicate.to_string(),
                    value: value.to_string(),
                    confidence: 0.62,
                }];
            }
        }
    }
    Vec::new()
}

fn extract_task_candidates(chunk: &str) -> Vec<CandidateTask> {
    let trimmed = chunk.trim();
    if trimmed.is_empty() || is_noisy_candidate_text(trimmed) {
        return Vec::new();
    }
    let mut out = Vec::new();
    if let Some(candidate) = parse_math_candidate(trimmed) {
        out.push(candidate);
    }
    if let Some(candidate) = parse_logic_candidate(trimmed) {
        out.push(candidate);
    }
    out
}

fn extract_relation_candidates(chunk: &str) -> Vec<CandidateRelation> {
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let patterns = [(" relates to ", "relates_to"), (" maps to ", "maps_to")];
    for (needle, rel) in patterns {
        if let Some((lhs, _rhs)) = chunk.to_ascii_lowercase().split_once(needle) {
            let left = chunk[..lhs.len()].trim();
            let right = chunk[(lhs.len() + needle.len())..].trim();
            if left.len() >= 2 && right.len() >= 2 {
                return vec![CandidateRelation {
                    domain: infer_domain_from_text(chunk),
                    lhs: left.to_string(),
                    relation: rel.to_string(),
                    rhs: right.to_string(),
                    confidence: 0.55,
                }];
            }
        }
    }
    Vec::new()
}

fn extract_semantic_equivalence_candidates(chunk: &str) -> Vec<CandidateSemanticEquivalence> {
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let patterns = [
        (" means ", "means"),
        (" is another name for ", "alias"),
        (" is also called ", "alias"),
        (" can be called ", "alias"),
        (" refers to ", "refers_to"),
        (" is defined as ", "defined_as"),
    ];
    let lower = chunk.to_ascii_lowercase();
    for (needle, relation) in patterns {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let left = chunk[..lhs.len()].trim();
            let right = chunk[(lhs.len() + needle.len())..].trim();
            if left.len() >= 2 && right.len() >= 2 {
                return vec![CandidateSemanticEquivalence {
                    domain: infer_domain_from_text(chunk),
                    left: left.to_string(),
                    right: right.to_string(),
                    relation: relation.to_string(),
                    confidence: 0.61,
                }];
            }
        }
    }
    Vec::new()
}

fn extract_explanation_candidates(chunk: &str) -> Vec<CandidateExplanation> {
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let lower = chunk.to_ascii_lowercase();
    let patterns = [
        (" explains why ", "explains_why"),
        (" happens because ", "happens_because"),
        (" occurs because ", "occurs_because"),
        (" works because ", "works_because"),
        (" is caused by ", "is_caused_by"),
    ];
    for (needle, marker) in patterns {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let subject = chunk[..lhs.len()].trim();
            let explanation = chunk[(lhs.len() + needle.len())..].trim();
            if subject.len() >= 3
                && explanation.len() >= 3
                && subject.len() <= 140
                && explanation.len() <= 220
                && !is_noisy_candidate_text(subject)
                && !is_noisy_candidate_text(explanation)
            {
                return vec![CandidateExplanation {
                    domain: infer_domain_from_text(chunk),
                    subject: subject.to_string(),
                    explanation: explanation.to_string(),
                    marker: marker.to_string(),
                    confidence: 0.6,
                }];
            }
        }
    }
    Vec::new()
}

fn extract_causal_candidates(chunk: &str) -> Vec<CandidateCausalClaim> {
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let mut out = Vec::new();
    let patterns = [
        (" because ", "because"),
        (" leads to ", "leads_to"),
        (" causes ", "causes"),
        (" results in ", "results_in"),
        (" therefore ", "therefore"),
    ];
    for (needle, mechanism) in patterns {
        if let Some((lhs, _rhs)) = chunk.to_ascii_lowercase().split_once(needle) {
            let cause = chunk[..lhs.len()].trim();
            let effect = chunk[(lhs.len() + needle.len())..].trim();
            if cause.len() >= 2
                && effect.len() >= 2
                && cause.len() <= 220
                && effect.len() <= 220
                && !is_noisy_candidate_text(cause)
                && !is_noisy_candidate_text(effect)
            {
                out.push(CandidateCausalClaim {
                    domain: infer_domain_from_text(chunk),
                    cause: cause.to_string(),
                    effect: effect.to_string(),
                    mechanism: mechanism.to_string(),
                    confidence: 0.58,
                });
            }
        }
    }
    if let Some((lhs, rhs)) = chunk.split_once(" then ") {
        let cause = lhs.trim_start_matches("if ").trim();
        let effect = rhs.trim();
        if cause.len() >= 2 && effect.len() >= 2 {
            out.push(CandidateCausalClaim {
                domain: infer_domain_from_text(chunk),
                cause: cause.to_string(),
                effect: effect.to_string(),
                mechanism: "conditional_chain".into(),
                confidence: 0.6,
            });
        }
    }
    out
}

fn extract_procedure_candidates(chunk: &str) -> Vec<CandidateProcedure> {
    let lower = chunk.to_ascii_lowercase();
    if is_noisy_candidate_text(chunk) {
        return Vec::new();
    }
    let delimited_steps: Vec<String> = chunk
        .split([',', ';'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if lower.contains("first") && (lower.contains("then") || lower.contains("next")) {
        if delimited_steps.len() >= 2 {
            return vec![CandidateProcedure {
                domain: infer_domain_from_text(chunk),
                name: delimited_steps[0].clone(),
                steps: delimited_steps,
                confidence: 0.57,
            }];
        }
    }
    let numbered_steps: Vec<String> = chunk
        .split(['\n', ';'])
        .map(str::trim)
        .filter(|s| {
            let trimmed = s.trim();
            !trimmed.is_empty()
                && (trimmed.starts_with("1.")
                    || trimmed.starts_with("2.")
                    || trimmed.starts_with("3.")
                    || trimmed.starts_with("step "))
        })
        .map(|s| {
            s.trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c == ' ')
                .trim_start_matches("step ")
                .trim()
                .to_string()
        })
        .filter(|s| !s.is_empty())
        .collect();
    if numbered_steps.len() >= 2 {
        return vec![CandidateProcedure {
            domain: infer_domain_from_text(chunk),
            name: numbered_steps[0].clone(),
            steps: numbered_steps,
            confidence: 0.59,
        }];
    }
    Vec::new()
}

fn is_noisy_candidate_text(text: &str) -> bool {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let lower = normalized.to_ascii_lowercase();
    if normalized.is_empty() || normalized.len() > 480 {
        return true;
    }
    if lower.starts_with("solution means ") || lower.starts_with("problem means ") {
        return true;
    }
    [
        "problem statement",
        "solution strategy",
        "step-by-step solution",
        "step by step solution",
        "final answer",
        "key variables and constraints",
        "rewrite the problem in clear terms",
        "show each mathematical step",
        "include intermediate calculations",
        "we will solve for",
        "to verify the answer",
    ]
    .iter()
    .any(|needle| lower.contains(needle))
}

fn extract_analogy_candidates(chunk: &str) -> Vec<CandidateAnalogy> {
    let patterns = [(" is like ", "is_like"), (" similar to ", "similar_to")];
    for (needle, mapping) in patterns {
        if let Some((lhs, _rhs)) = chunk.to_ascii_lowercase().split_once(needle) {
            let source = chunk[..lhs.len()].trim();
            let target = chunk[(lhs.len() + needle.len())..].trim();
            if source.len() >= 2 && target.len() >= 2 {
                return vec![CandidateAnalogy {
                    domain: infer_domain_from_text(chunk),
                    source: source.to_string(),
                    target: target.to_string(),
                    mapping: mapping.to_string(),
                    confidence: 0.53,
                }];
            }
        }
    }
    Vec::new()
}

fn extract_inconsistency_candidates(chunk: &str) -> Vec<CandidateInconsistency> {
    let lower = chunk.to_ascii_lowercase();
    let mut out = Vec::new();
    if let Some((lhs, _rhs)) = lower.split_once(" but not ") {
        let left = chunk[..lhs.len()].trim();
        let right = chunk[(lhs.len() + " but not ".len())..].trim();
        if left.len() >= 2 && right.len() >= 2 {
            out.push(CandidateInconsistency {
                domain: infer_domain_from_text(chunk),
                left: left.to_string(),
                right: right.to_string(),
                reason: "explicit_conflict".into(),
                confidence: 0.56,
            });
        }
    }
    for needle in [" however ", " but ", " although "] {
        if let Some((lhs, _rhs)) = lower.split_once(needle) {
            let left = chunk[..lhs.len()].trim();
            let right = chunk[(lhs.len() + needle.len())..].trim();
            if left.len() >= 2 && right.len() >= 2 {
                out.push(CandidateInconsistency {
                    domain: infer_domain_from_text(chunk),
                    left: left.to_string(),
                    right: right.to_string(),
                    reason: "contrast_conflict".into(),
                    confidence: 0.52,
                });
            }
        }
    }
    out
}

fn extract_concept_candidates(chunk: &str) -> Vec<CandidateConcept> {
    let lower = chunk.to_ascii_lowercase();
    if let Some((lhs, _rhs)) = lower.split_once(" is a ") {
        let label = chunk[..lhs.len()].trim();
        let evidence = chunk[(lhs.len() + " is a ".len())..].trim();
        if label.len() >= 2 && evidence.len() >= 2 {
            return vec![CandidateConcept {
                domain: infer_domain_from_text(chunk),
                label: label.to_string(),
                evidence: evidence.to_string(),
                confidence: 0.54,
            }];
        }
    }
    Vec::new()
}

fn parse_math_candidate(text: &str) -> Option<CandidateTask> {
    let cleaned = text.replace("=", " = ");
    let parts: Vec<&str> = cleaned.split('=').map(str::trim).collect();
    let expression = parts.first()?.trim();
    if !looks_like_math_expression(expression) {
        return None;
    }
    Some(CandidateTask {
        domain: "mathematics".into(),
        expression: expression.to_string(),
        origin: text.to_string(),
        expected: parts
            .get(1)
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty()),
    })
}

fn parse_logic_candidate(text: &str) -> Option<CandidateTask> {
    if !looks_like_logic_expression(text) {
        return None;
    }
    Some(CandidateTask {
        domain: "logic".into(),
        expression: text.to_string(),
        origin: text.to_string(),
        expected: None,
    })
}

fn infer_source_kind(path: &Path) -> String {
    path.extension()
        .and_then(|ext| ext.to_str())
        .map(|ext| match ext.to_ascii_lowercase().as_str() {
            "md" | "txt" => "text".to_string(),
            "json" | "jsonl" | "csv" | "tsv" => "dataset".to_string(),
            "py" | "rs" | "js" | "ts" => "code".to_string(),
            _ => "knowledge".to_string(),
        })
        .unwrap_or_else(|| "knowledge".into())
}

fn infer_domain_from_text(text: &str) -> String {
    let lower = text.to_ascii_lowercase();
    if looks_like_math_expression(text) {
        "mathematics".into()
    } else if looks_like_logic_expression(text) {
        "logic".into()
    } else if text.contains("fn ")
        || text.contains("def ")
        || text.contains("function ")
        || contains_any(
            &lower,
            &[
                "python",
                "javascript",
                "typescript",
                "compiler",
                "cache",
                "api",
                "database",
                "ownership",
                "borrow",
                "thread",
            ],
        )
        || contains_token(&lower, "rust")
    {
        "technology".into()
    } else if contains_any(
        &lower,
        &[
            "molecule",
            "atom",
            "chemical",
            "reaction",
            "photosynthesis",
            "acid",
            "base",
            "solution",
            "entropy",
            "enthalpy",
            "equilibrium",
        ],
    ) {
        "chemistry".into()
    } else if contains_any(
        &lower,
        &[
            "cell",
            "gene",
            "protein",
            "organism",
            "species",
            "ecosystem",
            "enzyme",
            "dna",
            "rna",
            "evolution",
            "biology",
        ],
    ) {
        "biology".into()
    } else if contains_any(
        &lower,
        &[
            "force",
            "mass",
            "velocity",
            "acceleration",
            "energy",
            "gravity",
            "momentum",
            "light",
            "motion",
            "pressure",
            "temperature",
        ],
    ) {
        "physics".into()
    } else if contains_any(
        &lower,
        &[
            "km", "hours", "hour", "minutes", "train", "bought", "cost", "distance", "speed",
            "apples", "dollars", "rupees",
        ],
    ) {
        "word_problems".into()
    } else if contains_any(
        &lower,
        &[
            "market",
            "price",
            "demand",
            "supply",
            "trade",
            "inflation",
            "economy",
            "budget",
            "income",
            "profit",
        ],
    ) {
        "economics".into()
    } else if contains_any(
        &lower,
        &[
            "friend",
            "family",
            "society",
            "community",
            "culture",
            "team",
            "trust",
            "cooperate",
            "social",
            "relationship",
        ],
    ) {
        "social".into()
    } else if contains_any(
        &lower,
        &[
            "history",
            "country",
            "capital",
            "planet",
            "animal",
            "language",
            "scientist",
            "encyclopedia",
        ],
    ) {
        "encyclopedia".into()
    } else if contains_any(
        &lower,
        &[
            "city",
            "river",
            "mountain",
            "ocean",
            "continent",
            "region",
            "map",
            "border",
            "climate",
            "geography",
        ],
    ) {
        "geography".into()
    } else if contains_any(
        &lower,
        &[
            "first",
            "then",
            "next",
            "step",
            "procedure",
            "process",
            "workflow",
            "recipe",
            "install",
            "configure",
        ],
    ) {
        "procedural".into()
    } else {
        "knowledge".into()
    }
}

fn contains_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

fn contains_token(text: &str, needle: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == needle)
}

fn looks_like_math_expression(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.len() < 3 || trimmed.len() > 80 {
        return false;
    }
    if !trimmed
        .chars()
        .all(|ch| ch.is_ascii_alphanumeric() || "+-*/^(). _".contains(ch))
    {
        return false;
    }
    trimmed.chars().any(|ch| "+-*/^".contains(ch))
}

fn looks_like_logic_expression(text: &str) -> bool {
    text.contains("AND")
        || text.contains("OR")
        || text.contains("NOT")
        || text.contains("TRUE")
        || text.contains("FALSE")
        || text.contains("&&")
        || text.contains("||")
        || text.contains("!")
}

pub fn graph_payload(graph: &CandidateGraph) -> Value {
    serde_json::to_value(graph).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn builds_richer_graph_from_mixed_chunks() {
        let graph = CandidateGraph::from_chunks(
            &PathBuf::from("sample.md"),
            &[
                "gravity causes acceleration".into(),
                "earth is like atom".into(),
                "velocity means speed with direction".into(),
                "rust ownership works because values have a single owner".into(),
                "first parse input, then normalize output".into(),
                "2 + 2 = 4".into(),
            ],
        );
        assert!(!graph.causal_claims.is_empty());
        assert!(!graph.analogies.is_empty());
        assert!(!graph.semantic_equivalences.is_empty());
        assert!(!graph.explanations.is_empty());
        assert!(!graph.procedures.is_empty());
        assert!(!graph.tasks.is_empty());
    }

    #[test]
    fn infer_domain_prefers_grounded_non_symbolic_domains() {
        assert_eq!(
            infer_domain_from_text("force causes acceleration in a moving body"),
            "physics"
        );
        assert_eq!(
            infer_domain_from_text("photosynthesis uses light energy to build sugars"),
            "chemistry"
        );
        assert_eq!(
            infer_domain_from_text("a train goes 60 km in 1 hour"),
            "word_problems"
        );
        assert_eq!(
            infer_domain_from_text("rust ownership prevents multiple mutable borrows"),
            "technology"
        );
        assert_eq!(
            infer_domain_from_text("cells use enzymes to process proteins"),
            "biology"
        );
        assert_eq!(
            infer_domain_from_text("market demand changes price over time"),
            "economics"
        );
        assert_eq!(
            infer_domain_from_text("friends cooperate when trust is high"),
            "social"
        );
        assert_eq!(
            infer_domain_from_text("the river crosses the mountain region"),
            "geography"
        );
        assert_eq!(
            infer_domain_from_text("first install the package, then configure the service"),
            "procedural"
        );
    }

    #[test]
    fn graph_skips_worked_solution_scaffold_chunks() {
        let graph = CandidateGraph::from_chunks(
            &PathBuf::from("sample.json"),
            &[String::from(
                "### 1. Problem Statement Solve x. Solution Strategy: We will solve for y and then convert back to x. Final Answer: 4",
            )],
        );
        assert!(graph.explanations.is_empty());
        assert!(graph.causal_claims.is_empty());
        assert!(graph.facts.is_empty());
    }
}
