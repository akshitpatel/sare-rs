use anyhow::Result;
use sare_ingest::WorldModelDelta;
use sare_memory::{Db, LearningRepo, WorldModelRepo};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum HypothesisProbeKind {
    ContradictionResolution,
    BeliefStressTest,
    CausalMechanismTest,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct HypothesisProbe {
    pub domain: String,
    pub kind: HypothesisProbeKind,
    pub focus_key: String,
    pub counterpart: Option<String>,
    pub rationale: String,
    pub priority: f64,
}

#[derive(Debug, Clone, Default)]
pub struct HypothesisEngine;

impl HypothesisEngine {
    pub fn propose(
        &self,
        db: &Db,
        domains: &[String],
        wm_delta: &WorldModelDelta,
        limit: usize,
    ) -> Result<Vec<HypothesisProbe>> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let repo = WorldModelRepo::new(db);
        let learning_repo = LearningRepo::new(db);
        let mut probes = Vec::new();
        let candidate_verification = learning_repo.latest_snapshot("candidate_verification")?;

        for domain in domains {
            let gap_report = repo.causal_gap_report(domain)?;
            let bootstrap_mechanism_pressure = gap_report.gap_score >= 0.5
                || gap_report.mirrored_belief_ratio >= 0.45
                || gap_report.unsupported_facts >= 2
                || gap_report.weak_causal_links >= 2;

            for (left, right) in wm_delta.contradictions_found.iter().take(limit) {
                if probes.len() >= limit {
                    return Ok(probes);
                }
                probes.push(HypothesisProbe {
                    domain: domain.clone(),
                    kind: HypothesisProbeKind::ContradictionResolution,
                    focus_key: left.clone(),
                    counterpart: Some(right.clone()),
                    rationale: format!("resolve contradiction between '{left}' and '{right}'"),
                    priority: 2.6,
                });
            }

            for edge in repo.belief_graph_by_domain(domain)?.into_iter() {
                if probes.len() >= limit {
                    return Ok(probes);
                }
                match edge.relation.as_str() {
                    "split_tension" if edge.weight >= 1.0 => probes.push(HypothesisProbe {
                        domain: domain.clone(),
                        kind: HypothesisProbeKind::ContradictionResolution,
                        focus_key: edge.source_key.clone(),
                        counterpart: Some(edge.target_key.clone()),
                        rationale: format!(
                            "resolve graph tension between '{}' and '{}'",
                            edge.source_key, edge.target_key
                        ),
                        priority: 2.2 + edge.weight.min(2.0) * 0.1,
                    }),
                    "merge_candidate" => probes.push(HypothesisProbe {
                        domain: domain.clone(),
                        kind: HypothesisProbeKind::BeliefStressTest,
                        focus_key: edge.source_key.clone(),
                        counterpart: Some(edge.target_key.clone()),
                        rationale: format!(
                            "confirm merge compatibility between '{}' and '{}'",
                            edge.source_key, edge.target_key
                        ),
                        priority: 1.8 + edge.weight.min(1.0) * 0.2,
                    }),
                    _ => {}
                }
            }

            for belief in repo.low_confidence_beliefs(domain, 0.55)?.into_iter() {
                if probes.len() >= limit {
                    return Ok(probes);
                }
                let seeded_or_thin = belief.strength.starts_with("seeded_from_")
                    || (belief.evidence_for <= 2 && belief.evidence_against == 0);
                if belief.evidence_against == 0 && !seeded_or_thin {
                    continue;
                }
                probes.push(HypothesisProbe {
                    domain: domain.clone(),
                    kind: HypothesisProbeKind::BeliefStressTest,
                    focus_key: belief.key.clone(),
                    counterpart: None,
                    rationale: format!(
                        "stress-test weak belief '{}' (for={}, against={}, conf={:.2}, strength={})",
                        belief.key,
                        belief.evidence_for,
                        belief.evidence_against,
                        belief.confidence,
                        belief.strength
                    ),
                    priority: 2.0
                        + (0.6 - belief.confidence).max(0.0)
                        + if seeded_or_thin { 0.15 } else { 0.0 }
                        + gap_report.gap_score * 0.15,
                });
            }

            if bootstrap_mechanism_pressure {
                for belief in repo.beliefs_by_domain(domain)?.into_iter() {
                    if probes.len() >= limit {
                        return Ok(probes);
                    }
                    let mirrored_bootstrap =
                        belief.strength.starts_with("bootstrap_hypothesis_from_")
                            || belief.strength.starts_with("seeded_from_");
                    if !mirrored_bootstrap {
                        continue;
                    }
                    probes.push(HypothesisProbe {
                        domain: domain.clone(),
                        kind: HypothesisProbeKind::CausalMechanismTest,
                        focus_key: belief.key.clone(),
                        counterpart: None,
                        rationale: format!(
                            "test whether mirrored belief '{}' has an earned mechanism \
                             (gap={:.2}, mirror={:.2}, unsupported_facts={}, weak_links={})",
                            belief.key,
                            gap_report.gap_score,
                            gap_report.mirrored_belief_ratio,
                            gap_report.unsupported_facts,
                            gap_report.weak_causal_links
                        ),
                        priority: 2.1
                            + gap_report.gap_score * 0.45
                            + gap_report.mirrored_belief_ratio * 0.35,
                    });
                }
            }

            for link in repo.causal_links_for_domain(domain)?.into_iter() {
                if probes.len() >= limit {
                    return Ok(probes);
                }
                if link.confidence >= 0.8 && link.evidence_count >= 3 {
                    continue;
                }
                probes.push(HypothesisProbe {
                    domain: domain.clone(),
                    kind: HypothesisProbeKind::CausalMechanismTest,
                    focus_key: link.cause.clone(),
                    counterpart: Some(link.effect.clone()),
                    rationale: format!(
                        "test weak causal mechanism '{} -> {}' (conf={:.2}, evidence={})",
                        link.cause, link.effect, link.confidence, link.evidence_count
                    ),
                    priority: 1.9 + (0.8 - link.confidence).max(0.0) + gap_report.gap_score * 0.25,
                });
            }

            if let Some(snapshot) = &candidate_verification {
                for explanation in snapshot
                    .payload
                    .get("details")
                    .and_then(|v| v.get("blocked_explanations"))
                    .and_then(serde_json::Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    if probes.len() >= limit {
                        return Ok(probes);
                    }
                    let explanation_domain = explanation
                        .get("domain")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("knowledge");
                    if explanation_domain != domain {
                        continue;
                    }
                    let subject = explanation
                        .get("subject")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("subject");
                    let reason = explanation
                        .get("explanation")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("explanation");
                    probes.push(HypothesisProbe {
                        domain: domain.clone(),
                        kind: HypothesisProbeKind::CausalMechanismTest,
                        focus_key: subject.to_string(),
                        counterpart: Some(reason.to_string()),
                        rationale: format!(
                            "retest blocked explanation '{} because {}'",
                            subject, reason
                        ),
                        priority: 2.25,
                    });
                }
            }
        }

        probes.sort_by(|a, b| {
            b.priority
                .partial_cmp(&a.priority)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        probes.dedup_by(|a, b| {
            a.domain == b.domain
                && a.kind == b.kind
                && a.focus_key == b.focus_key
                && a.counterpart == b.counterpart
        });
        probes.truncate(limit);
        Ok(probes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use sare_memory::{Belief, CausalLink, WorldModelRepo};

    #[test]
    fn propose_returns_belief_and_causal_hypotheses() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&Belief {
            domain: "physics".into(),
            subject: "force".into(),
            predicate: "predicts".into(),
            value: "motion".into(),
            key: "force_predicts_motion".into(),
            confidence: 0.32,
            evidence_for: 1,
            evidence_against: 2,
            strength: "weak".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_causal(&CausalLink {
            domain: "physics".into(),
            cause: "impulse".into(),
            effect: "velocity_change".into(),
            mechanism: "mechanics".into(),
            confidence: 0.45,
            evidence_count: 1,
            last_observed: Some(Utc::now()),
        })
        .unwrap();

        let engine = HypothesisEngine;
        let probes = engine
            .propose(&db, &["physics".into()], &WorldModelDelta::default(), 8)
            .unwrap();

        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::BeliefStressTest
                && probe.focus_key == "force_predicts_motion"
        }));
        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::CausalMechanismTest && probe.focus_key == "impulse"
        }));
    }

    #[test]
    fn propose_returns_contradiction_resolution_probes() {
        let db = Db::open_in_memory().unwrap();
        let engine = HypothesisEngine;
        let probes = engine
            .propose(
                &db,
                &["knowledge".into()],
                &WorldModelDelta {
                    contradictions_found: vec![("a".into(), "not_a".into())],
                    ..Default::default()
                },
                4,
            )
            .unwrap();

        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::ContradictionResolution
                && probe.focus_key == "a"
                && probe.counterpart.as_deref() == Some("not_a")
        }));
    }

    #[test]
    fn propose_uses_belief_graph_tensions() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_belief(&Belief {
            domain: "knowledge".into(),
            subject: "water".into(),
            predicate: "state".into(),
            value: "liquid".into(),
            key: "water_liquid".into(),
            confidence: 0.7,
            evidence_for: 2,
            evidence_against: 1,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();
        repo.upsert_belief(&Belief {
            domain: "knowledge".into(),
            subject: "water".into(),
            predicate: "state".into(),
            value: "solid".into(),
            key: "water_solid".into(),
            confidence: 0.6,
            evidence_for: 1,
            evidence_against: 2,
            strength: "observed".into(),
            valid_until: None,
            last_updated: Some(Utc::now()),
        })
        .unwrap();

        let probes = HypothesisEngine
            .propose(&db, &["knowledge".into()], &WorldModelDelta::default(), 8)
            .unwrap();
        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::ContradictionResolution
                && probe.focus_key == "water_liquid"
                && probe.counterpart.as_deref() == Some("water_solid")
        }));
    }

    #[test]
    fn propose_uses_blocked_explanations_for_causal_probes() {
        let db = Db::open_in_memory().unwrap();
        LearningRepo::new(&db)
            .save_snapshot(
                "candidate_verification",
                &serde_json::json!({
                    "details": {
                        "blocked_explanations": [
                            {
                                "domain": "technology",
                                "subject": "ownership",
                                "explanation": "values can be copied freely"
                            }
                        ]
                    }
                }),
            )
            .unwrap();

        let probes = HypothesisEngine
            .propose(&db, &["technology".into()], &WorldModelDelta::default(), 8)
            .unwrap();

        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::CausalMechanismTest
                && probe.focus_key == "ownership"
                && probe.counterpart.as_deref() == Some("values can be copied freely")
        }));
    }

    #[test]
    fn propose_uses_gap_pressure_for_bootstrap_mechanism_probes() {
        let db = Db::open_in_memory().unwrap();
        let repo = WorldModelRepo::new(&db);
        repo.upsert_fact(&sare_memory::Fact {
            domain: "chemistry".into(),
            subject: "water".into(),
            predicate: "is".into(),
            value: "polar".into(),
            key: "water_is_polar".into(),
            confidence: 0.97,
            trust: 0.9,
            evidence_for: 9,
            evidence_against: 0,
            strength: "verified".into(),
            valid_until: None,
            source: "test".into(),
        })
        .unwrap();
        assert_eq!(repo.seed_beliefs_from_facts("chemistry", 2).unwrap(), 1);

        let probes = HypothesisEngine
            .propose(&db, &["chemistry".into()], &WorldModelDelta::default(), 8)
            .unwrap();

        assert!(probes.iter().any(|probe| {
            probe.kind == HypothesisProbeKind::CausalMechanismTest
                && probe.focus_key == "water_is_polar"
                && probe
                    .rationale
                    .contains("mirrored belief 'water_is_polar' has an earned mechanism")
        }));
    }
}
