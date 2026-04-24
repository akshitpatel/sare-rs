use anyhow::Result;
use sare_memory::{Db, Fact, WorldModelRepo};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::hash_map::DefaultHasher;
use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::OnceLock;

use crate::generalization::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, ProposedAbstraction,
};

fn transitive_predicates() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| {
        let mut s = HashSet::new();
        s.insert("is_a");
        s.insert("isa");
        s.insert("type_of");
        s.insert("part_of");
        s.insert("subset_of");
        s
    })
}

#[derive(Debug, Clone)]
pub struct CompositeRule {
    pub premises: Vec<(&'static str, &'static str)>,
    pub conclusion_predicate: &'static str,
    pub conclusion_value: &'static str,
    pub base_confidence: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferenceTrace {
    pub rule: String,
    pub premises: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct InferredFact {
    pub subject: String,
    pub predicate: String,
    pub value: String,
    pub confidence: f64,
    pub trace: InferenceTrace,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct InferredGroundingContext {
    pub facts: Vec<InferredFact>,
}

pub struct FactInference;

impl FactInference {
    pub fn rules() -> Vec<CompositeRule> {
        vec![
            CompositeRule {
                premises: vec![("breathes", ""), ("has_fur", "")],
                conclusion_predicate: "is_mammal",
                conclusion_value: "yes",
                base_confidence: 0.85,
            },
            CompositeRule {
                premises: vec![("breathes", ""), ("has_feathers", "")],
                conclusion_predicate: "is_bird",
                conclusion_value: "yes",
                base_confidence: 0.85,
            },
        ]
    }

    pub fn infer_from_domain(
        db: &mut Db,
        domain: &str,
        max_new: usize,
    ) -> Result<Vec<(String, String, String)>> {
        let mut derived = Vec::new();
        let facts = WorldModelRepo::new(db).facts_by_domain(domain)?;
        let mut inferred = Self::infer_from_facts(&facts, domain, "", max_new);
        derived.extend(
            inferred
                .facts
                .drain(..)
                .map(|fact| (fact.subject, fact.predicate, fact.value)),
        );

        for (subj, pred, val) in derived.iter().take(max_new) {
            Self::store(db, domain, subj, pred, val, 0.7)?;
        }

        Ok(derived.into_iter().take(max_new).collect())
    }

    pub fn infer_for_grounding(
        db: &Db,
        domain: &str,
        query: &str,
        limit: usize,
    ) -> Result<InferredGroundingContext> {
        let facts = WorldModelRepo::new(db).facts_by_domain(domain)?;
        Ok(Self::infer_from_facts(&facts, domain, query, limit))
    }

    pub fn stable_trace_id(trace: &InferenceTrace) -> String {
        let mut hasher = DefaultHasher::new();
        trace.rule.hash(&mut hasher);
        for premise in &trace.premises {
            premise.hash(&mut hasher);
        }
        format!("inference::{:016x}", hasher.finish())
    }

    pub fn abstraction_candidates(
        domain: &str,
        inferred_facts: &[InferredFact],
    ) -> Vec<ProposedAbstraction> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for fact in inferred_facts {
            let canonical = format!("{} {} {}", fact.subject, fact.predicate, fact.value);
            if !seen.insert(canonical.clone()) {
                continue;
            }
            out.push(ProposedAbstraction {
                kind: AbstractionKind::RelationFrame,
                origin: AbstractionOrigin::FactInference,
                canonical_form: canonical.clone(),
                description: format!("inference schema: {canonical}"),
                domain: domain.to_string(),
                representation_family: "grounded".into(),
                structural_role: Some(fact.predicate.clone()),
                prerequisites: vec![fact.predicate.clone()],
                invariants: vec![fact.trace.rule.clone()],
                evidence: vec![AbstractionEvidence {
                    abstraction_id: String::new(),
                    evidence_kind: "inferred_fact".into(),
                    domain: domain.to_string(),
                    episode_uuid: None,
                    task_key: Some(canonical.clone()),
                    artifact_key: None,
                    support_weight: fact.confidence,
                    metadata: json!({
                        "trace_id": Self::stable_trace_id(&fact.trace),
                        "trace": &fact.trace,
                    }),
                }],
                payload: json!({
                    "subject": &fact.subject,
                    "predicate": &fact.predicate,
                    "value": &fact.value,
                    "confidence": fact.confidence,
                    "trace_id": Self::stable_trace_id(&fact.trace),
                    "trace": &fact.trace,
                }),
            });
        }
        out
    }

    fn infer_from_facts(
        facts: &[Fact],
        domain: &str,
        query: &str,
        limit: usize,
    ) -> InferredGroundingContext {
        let mut out = InferredGroundingContext::default();
        if limit == 0 || facts.is_empty() {
            return out;
        }
        let mut seen = HashSet::<(String, String, String)>::new();
        let query_terms = grounding_query_terms(query);

        for inferred in Self::transitivity_chain(facts) {
            if out.facts.len() >= limit {
                break;
            }
            if !query_terms.is_empty() && !inferred_matches_query(&inferred, &query_terms) {
                continue;
            }
            if seen.insert((
                inferred.subject.clone(),
                inferred.predicate.clone(),
                inferred.value.clone(),
            )) {
                out.facts.push(inferred);
            }
        }

        if out.facts.len() < limit {
            for inferred in Self::apply_composite_rules(facts, domain) {
                if out.facts.len() >= limit {
                    break;
                }
                if !query_terms.is_empty() && !inferred_matches_query(&inferred, &query_terms) {
                    continue;
                }
                if seen.insert((
                    inferred.subject.clone(),
                    inferred.predicate.clone(),
                    inferred.value.clone(),
                )) {
                    out.facts.push(inferred);
                }
            }
        }

        out
    }

    fn transitivity_chain(facts: &[Fact]) -> Vec<InferredFact> {
        let mut results = Vec::new();
        let mut index: HashMap<String, HashMap<String, Vec<(String, f64)>>> = HashMap::new();

        for fact in facts {
            let subj = fact.subject.clone();
            let pred = fact.predicate.clone();
            let val = fact.value.clone();
            index
                .entry(subj)
                .or_default()
                .entry(pred)
                .or_default()
                .push((val, fact.confidence));
        }

        // A is_a B, B property V -> A property V
        for (subj_a, preds_a) in &index {
            for (pred_a, vals_a) in preds_a {
                if !transitive_predicates().contains(pred_a.to_lowercase().as_str()) {
                    continue;
                }
                for (val_a, conf_a) in vals_a {
                    let subj_b = val_a.to_lowercase();
                    if let Some(preds_b) = index.get(&subj_b) {
                        for (pred_b, vals_b) in preds_b {
                            if transitive_predicates().contains(pred_b.to_lowercase().as_str()) {
                                continue;
                            }
                            for (val_b, conf_b) in vals_b {
                                results.push(InferredFact {
                                    subject: subj_a.clone(),
                                    predicate: pred_b.clone(),
                                    value: val_b.clone(),
                                    confidence: ((*conf_a + *conf_b) / 2.0 * 0.92).clamp(0.0, 1.0),
                                    trace: InferenceTrace {
                                        rule: "transitivity_chain".into(),
                                        premises: vec![
                                            format!("{subj_a} {pred_a} {val_a}"),
                                            format!("{subj_b} {pred_b} {val_b}"),
                                        ],
                                    },
                                });
                            }
                        }
                    }
                }
            }
        }

        results
    }

    fn apply_composite_rules(facts: &[Fact], domain: &str) -> Vec<InferredFact> {
        let mut results = Vec::new();
        let mut subject_facts: HashMap<String, HashMap<String, (String, f64)>> = HashMap::new();

        for fact in facts {
            subject_facts
                .entry(fact.subject.clone())
                .or_default()
                .insert(
                    fact.predicate.clone(),
                    (fact.value.clone(), fact.confidence),
                );
        }

        let rules = Self::rules();

        for rule in rules {
            for (subject, facts) in &subject_facts {
                let mut all_match = true;
                let mut premises = Vec::new();
                let mut min_conf = rule.base_confidence;
                for (req_pred, req_val) in &rule.premises {
                    if let Some((actual_val, _)) = facts.get(*req_pred) {
                        if !req_val.is_empty() && actual_val != *req_val {
                            all_match = false;
                            break;
                        }
                        let (_, conf) = facts.get(*req_pred).cloned().unwrap_or_default();
                        min_conf = min_conf.min(conf);
                        premises.push(format!("{subject} {req_pred} {actual_val}"));
                    } else {
                        all_match = false;
                        break;
                    }
                }

                if all_match {
                    results.push(InferredFact {
                        subject: subject.clone(),
                        predicate: rule.conclusion_predicate.to_string(),
                        value: rule.conclusion_value.to_string(),
                        confidence: (min_conf * 0.9).clamp(0.0, 1.0),
                        trace: InferenceTrace {
                            rule: format!("composite::{domain}::{}", rule.conclusion_predicate),
                            premises,
                        },
                    });
                }
            }
        }

        results
    }

    fn store(
        db: &mut Db,
        domain: &str,
        subject: &str,
        predicate: &str,
        value: &str,
        base_confidence: f64,
    ) -> Result<()> {
        let confidence = format!("{:.3}", base_confidence * 0.9)
            .parse::<f64>()
            .unwrap_or(0.0);
        let mut fact = Fact::simple(domain, subject, predicate);
        fact.value = value.to_string();
        fact.confidence = confidence;
        fact.source = "inferred".to_string();

        WorldModelRepo::upsert_facts(db, &[fact])?;
        Ok(())
    }
}

fn grounding_query_terms(query: &str) -> HashSet<String> {
    query
        .to_ascii_lowercase()
        .split(|c: char| !c.is_ascii_alphanumeric())
        .filter(|token| token.len() >= 4)
        .map(|token| token.to_string())
        .collect()
}

fn inferred_matches_query(fact: &InferredFact, query_terms: &HashSet<String>) -> bool {
    let haystack =
        format!("{} {} {}", fact.subject, fact.predicate, fact.value).to_ascii_lowercase();
    query_terms.iter().any(|term| haystack.contains(term))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn infer_for_grounding_derives_transitive_fact_without_mutating_world_model() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);

        let mut a = Fact::simple("biology", "whale", "is_a");
        a.value = "mammal".into();
        let mut b = Fact::simple("biology", "mammal", "breathes");
        b.value = "air".into();
        repo.upsert_fact(&a).unwrap();
        repo.upsert_fact(&b).unwrap();

        let inferred =
            FactInference::infer_for_grounding(&db, "biology", "whale breathes air", 8).unwrap();
        assert!(inferred.facts.iter().any(|fact| fact.subject == "whale"
            && fact.predicate == "breathes"
            && fact.value == "air"));
        assert_eq!(
            repo.facts_by_domain("biology")
                .unwrap()
                .iter()
                .filter(|fact| fact.subject == "whale" && fact.predicate == "breathes")
                .count(),
            0,
            "solve-time inference must not persist derived facts",
        );
    }

    #[test]
    fn infer_for_grounding_filters_results_to_query_focus() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);

        let mut a = Fact::simple("biology", "whale", "is_a");
        a.value = "mammal".into();
        let mut b = Fact::simple("biology", "mammal", "breathes");
        b.value = "air".into();
        let mut c = Fact::simple("biology", "sparrow", "is_a");
        c.value = "bird".into();
        let mut d = Fact::simple("biology", "bird", "has_feathers");
        d.value = "yes".into();
        for fact in [&a, &b, &c, &d] {
            repo.upsert_fact(fact).unwrap();
        }

        let inferred =
            FactInference::infer_for_grounding(&db, "biology", "whale breathes air", 8).unwrap();
        assert!(inferred
            .facts
            .iter()
            .all(|fact| fact.subject == "whale" || fact.value == "air"));
    }
}
