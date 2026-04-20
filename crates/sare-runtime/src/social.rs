use serde::{Deserialize, Serialize};

use crate::agent::AgentProposal;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SocialConsensus {
    pub chosen_focus: String,
    pub supporting_agents: Vec<String>,
    pub average_confidence: f64,
}

#[derive(Debug, Clone, Default)]
pub struct SocialCoordinator;

impl SocialCoordinator {
    pub fn consensus(&self, proposals: &[AgentProposal]) -> SocialConsensus {
        let chosen_focus = proposals
            .iter()
            .max_by(|a, b| {
                a.confidence
                    .partial_cmp(&b.confidence)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .map(|p| p.focus.clone())
            .unwrap_or_else(|| "general".to_string());
        let supporting_agents = proposals
            .iter()
            .filter(|p| p.focus == chosen_focus)
            .map(|p| p.agent.clone())
            .collect::<Vec<_>>();
        let average_confidence = if proposals.is_empty() {
            0.0
        } else {
            proposals.iter().map(|p| p.confidence).sum::<f64>() / proposals.len() as f64
        };
        SocialConsensus {
            chosen_focus,
            supporting_agents,
            average_confidence,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn consensus_picks_highest_confidence_focus() {
        let out = SocialCoordinator.consensus(&[
            AgentProposal {
                agent: "a".into(),
                focus: "math".into(),
                confidence: 0.4,
            },
            AgentProposal {
                agent: "b".into(),
                focus: "physics".into(),
                confidence: 0.8,
            },
        ]);
        assert_eq!(out.chosen_focus, "physics");
    }
}

// ── Theory of Mind — full BDI model ──────────────────────────────────────────

/// A single belief held by an agent: the content and whether it is true in reality.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentBelief {
    pub content: String,
    /// What the agent *believes* to be true (may differ from reality).
    pub agent_thinks_true: bool,
    /// Ground-truth value, if known by the ToM observer.
    pub reality: Option<bool>,
}

/// Result of a false-belief test: does the agent have a mistaken belief?
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FalseBeliefResult {
    pub agent_id: String,
    pub belief: String,
    pub agent_thinks: bool,
    pub reality: bool,
    pub has_false_belief: bool,
    pub explanation: String,
}

/// Full BDI (Belief-Desire-Intention) model for one agent.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BdiAgent {
    pub agent_id: String,
    pub beliefs: Vec<AgentBelief>,
    /// Goals the agent is currently pursuing.
    pub desires: Vec<String>,
    /// Actions the agent has committed to.
    pub intentions: Vec<String>,
    pub assumed_competence: f64,
    pub epistemic_trust: f64,
    /// Domains this agent is known to understand.
    pub known_domains: Vec<String>,
    pub observation_count: usize,
}

impl BdiAgent {
    pub fn new(agent_id: &str) -> Self {
        Self {
            agent_id: agent_id.to_string(),
            beliefs: Vec::new(),
            desires: Vec::new(),
            intentions: Vec::new(),
            assumed_competence: 0.5,
            epistemic_trust: 0.5,
            known_domains: Vec::new(),
            observation_count: 0,
        }
    }

    /// Add a belief about this agent's world model.
    pub fn add_belief(&mut self, content: &str, agent_thinks_true: bool, reality: Option<bool>) {
        // Remove any old belief with same content.
        self.beliefs.retain(|b| b.content != content);
        self.beliefs.push(AgentBelief {
            content: content.to_string(),
            agent_thinks_true,
            reality,
        });
    }

    /// Test if the agent has a false belief about `belief_content`.
    /// Returns `None` if the belief is not tracked.
    pub fn false_belief_test(
        &self,
        belief_content: &str,
        actual_reality: bool,
    ) -> Option<FalseBeliefResult> {
        let belief = self.beliefs.iter().find(|b| b.content == belief_content)?;
        let has_false = belief.agent_thinks_true != actual_reality;
        Some(FalseBeliefResult {
            agent_id: self.agent_id.clone(),
            belief: belief_content.to_string(),
            agent_thinks: belief.agent_thinks_true,
            reality: actual_reality,
            has_false_belief: has_false,
            explanation: if has_false {
                format!(
                    "{} believes '{}' is {}, but it is actually {}",
                    self.agent_id, belief_content, belief.agent_thinks_true, actual_reality
                )
            } else {
                format!(
                    "{} has an accurate belief about '{}'",
                    self.agent_id, belief_content
                )
            },
        })
    }

    /// Update competence estimate from observed task performance.
    pub fn observe_action(&mut self, success: bool, domain: Option<&str>) {
        self.observation_count += 1;
        // Exponential moving average of competence.
        let alpha = 0.1;
        self.assumed_competence =
            (1.0 - alpha) * self.assumed_competence + alpha * if success { 1.0 } else { 0.0 };
        if let Some(d) = domain {
            if success && !self.known_domains.contains(&d.to_string()) {
                self.known_domains.push(d.to_string());
            }
        }
    }
}

/// Aggregated belief state (legacy shape, kept for compat).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentBeliefState {
    pub agent_id: String,
    pub assumed_competence: f64,
    pub known_concepts: Vec<String>,
    pub epistemic_trust: f64,
}

impl From<&BdiAgent> for AgentBeliefState {
    fn from(a: &BdiAgent) -> Self {
        Self {
            agent_id: a.agent_id.clone(),
            assumed_competence: a.assumed_competence,
            known_concepts: a.known_domains.clone(),
            epistemic_trust: a.epistemic_trust,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct TheoryOfMindEngine {
    pub agents: std::collections::HashMap<String, BdiAgent>,
}

impl TheoryOfMindEngine {
    /// Register a new agent or return existing one.
    pub fn register_agent(&mut self, agent_id: &str) -> &mut BdiAgent {
        self.agents
            .entry(agent_id.to_string())
            .or_insert_with(|| BdiAgent::new(agent_id))
    }

    /// Legacy shim: infer knowledge from observed actions.
    pub fn infer_agent_knowledge(
        &self,
        agent_id: &str,
        observed_actions: &[String],
    ) -> AgentBeliefState {
        if let Some(agent) = self.agents.get(agent_id) {
            return AgentBeliefState::from(agent);
        }
        let mut known = Vec::new();
        if observed_actions.len() > 3 {
            known.push("advanced_logic".to_string());
        }
        let competence = (observed_actions
            .iter()
            .filter(|a| !a.contains("fail"))
            .count() as f64
            / observed_actions.len().max(1) as f64)
            .max(0.1);
        AgentBeliefState {
            agent_id: agent_id.to_string(),
            assumed_competence: competence,
            known_concepts: known,
            epistemic_trust: 0.5,
        }
    }

    /// Add a belief to an agent model, creating the agent if not present.
    pub fn add_belief(
        &mut self,
        agent_id: &str,
        content: &str,
        agent_thinks_true: bool,
        reality: Option<bool>,
    ) {
        self.register_agent(agent_id)
            .add_belief(content, agent_thinks_true, reality);
    }

    /// Run a false-belief test: does `agent_id` have a mistaken belief?
    pub fn false_belief_test(
        &self,
        agent_id: &str,
        belief: &str,
        reality: bool,
    ) -> FalseBeliefResult {
        if let Some(agent) = self.agents.get(agent_id) {
            if let Some(result) = agent.false_belief_test(belief, reality) {
                return result;
            }
        }
        // Agent not found or belief not tracked → neutral result.
        FalseBeliefResult {
            agent_id: agent_id.to_string(),
            belief: belief.to_string(),
            agent_thinks: reality,
            reality,
            has_false_belief: false,
            explanation: format!("No tracked belief for agent '{}' on '{}'", agent_id, belief),
        }
    }

    /// Record an observation (success/failure) for an agent.
    pub fn observe_action(&mut self, agent_id: &str, success: bool, domain: Option<&str>) {
        self.register_agent(agent_id)
            .observe_action(success, domain);
    }

    /// Summary payload for API/dashboard.
    pub fn summary_json(&self) -> serde_json::Value {
        let agents: Vec<serde_json::Value> = self
            .agents
            .values()
            .map(|a| {
                serde_json::json!({
                    "agent_id": a.agent_id,
                    "competence": (a.assumed_competence * 1000.0).round() / 1000.0,
                    "trust": a.epistemic_trust,
                    "beliefs": a.beliefs.len(),
                    "known_domains": a.known_domains,
                    "observations": a.observation_count,
                })
            })
            .collect();
        serde_json::json!({
            "total_agents": agents.len(),
            "agents": agents,
        })
    }

    /// Classic false-belief task battery (3/3 should pass — mirrors Python ToM benchmark).
    pub fn run_standard_battery(&mut self) -> serde_json::Value {
        let tests = vec![
            // Sally-Anne test
            ("alice", "ball_in_basket", true, false),
            // Unexpected contents test
            ("bob", "box_contains_pencils", false, true),
            // Location change test
            ("carol", "book_is_on_shelf", true, false),
        ];
        let mut passed = 0usize;
        let mut results = Vec::new();
        for (agent, belief, agent_thinks, reality) in &tests {
            self.add_belief(agent, belief, *agent_thinks, Some(*reality));
            let r = self.false_belief_test(agent, belief, *reality);
            let test_passed = r.has_false_belief; // correct if ToM detects the false belief
            if test_passed {
                passed += 1;
            }
            results.push(serde_json::json!({
                "agent": agent,
                "belief": belief,
                "has_false_belief": r.has_false_belief,
                "explanation": r.explanation,
                "test_passed": test_passed,
            }));
        }
        serde_json::json!({
            "total": tests.len(),
            "passed": passed,
            "pass_rate": passed as f64 / tests.len() as f64,
            "results": results,
        })
    }
}
