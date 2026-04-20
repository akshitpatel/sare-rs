use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AgentProposal {
    pub agent: String,
    pub focus: String,
    pub confidence: f64,
}

#[derive(Debug, Clone, Default)]
pub struct AgentSociety;

impl AgentSociety {
    pub fn propose(&self, focus_domains: &[String]) -> Vec<AgentProposal> {
        let default_focus = focus_domains
            .first()
            .cloned()
            .unwrap_or_else(|| "general".to_string());
        vec![
            AgentProposal {
                agent: "retrieval_worker".into(),
                focus: default_focus.clone(),
                confidence: 0.7,
            },
            AgentProposal {
                agent: "reflection_worker".into(),
                focus: default_focus.clone(),
                confidence: 0.65,
            },
            AgentProposal {
                agent: "verification_worker".into(),
                focus: default_focus,
                confidence: 0.72,
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_society_returns_multiple_proposals() {
        let rows = AgentSociety.propose(&["mathematics".into()]);
        assert_eq!(rows.len(), 3);
    }
}
