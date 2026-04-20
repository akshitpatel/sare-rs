use crate::graph::{Graph, NodeId};
use std::collections::HashSet;

#[derive(Debug, Clone, Default)]
pub struct ReflectionDiff {
    pub added_nodes: HashSet<NodeId>,
    pub removed_nodes: HashSet<NodeId>,
    pub modified_nodes: HashSet<NodeId>,
    pub context_nodes: HashSet<NodeId>,
}

impl ReflectionDiff {
    pub fn is_empty(&self) -> bool {
        self.added_nodes.is_empty()
            && self.removed_nodes.is_empty()
            && self.modified_nodes.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeConstraint {
    pub node_id: NodeId,
    pub required_type: String,
    pub required_label: String,
}

#[derive(Debug, Clone)]
pub struct AbstractRule {
    pub name: String,
    pub domain: String,
    pub pattern: Graph,
    pub replacement: Graph,
    pub type_constraints: Vec<TypeConstraint>,
    pub confidence: f64,
    pub observations: usize,
}

impl AbstractRule {
    pub fn valid(&self) -> bool {
        !self.name.is_empty() && self.pattern.node_count() > 0
    }
}

#[derive(Default)]
pub struct ReflectionEngine;

impl ReflectionEngine {
    pub fn new() -> Self {
        Self
    }

    pub fn compute_diff(&self, initial: &Graph, final_g: &Graph) -> ReflectionDiff {
        let mut diff = ReflectionDiff::default();

        let initial_ids: HashSet<NodeId> = initial.node_ids().collect();
        let final_ids: HashSet<NodeId> = final_g.node_ids().collect();

        // 1. Added and Removed
        for &id in &final_ids {
            if !initial_ids.contains(&id) {
                diff.added_nodes.insert(id);
            }
        }

        for &id in &initial_ids {
            if !final_ids.contains(&id) {
                diff.removed_nodes.insert(id);
            } else {
                // Node exists in both, check for modification
                let n_init = initial.get_node(id).unwrap();
                let n_final = final_g.get_node(id).unwrap();

                // Compare logic (exclude uncertainty matching strict equality usually)
                if n_init.kind != n_final.kind
                    || n_init.label != n_final.label
                    || n_init.attributes != n_final.attributes
                {
                    diff.modified_nodes.insert(id);
                }
                // Check edge changes for this node
                let edges_init: HashSet<_> = initial
                    .outgoing(id)
                    .into_iter()
                    .map(|e| (e.target, e.relationship.clone()))
                    .collect();
                let edges_final: HashSet<_> = final_g
                    .outgoing(id)
                    .into_iter()
                    .map(|e| (e.target, e.relationship.clone()))
                    .collect();
                if edges_init != edges_final {
                    diff.modified_nodes.insert(id);
                }
            }
        }

        // 2. Context Nodes (neighbors of changed nodes in either graph)
        let core_changes: HashSet<NodeId> = diff
            .added_nodes
            .iter()
            .chain(diff.removed_nodes.iter())
            .chain(diff.modified_nodes.iter())
            .copied()
            .collect();

        for &id in &core_changes {
            if initial.get_node(id).is_some() {
                for edge in initial.outgoing(id) {
                    diff.context_nodes.insert(edge.target);
                }
                for edge in initial.incoming(id) {
                    diff.context_nodes.insert(edge.source);
                }
            }
            if final_g.get_node(id).is_some() {
                for edge in final_g.outgoing(id) {
                    diff.context_nodes.insert(edge.target);
                }
                for edge in final_g.incoming(id) {
                    diff.context_nodes.insert(edge.source);
                }
            }
        }

        // Context nodes cannot be core changed nodes
        diff.context_nodes.retain(|id| !core_changes.contains(id));

        diff
    }

    pub fn extract_type_constraints(
        &self,
        initial: &Graph,
        pattern_ids: &HashSet<NodeId>,
    ) -> Vec<TypeConstraint> {
        let mut constraints = Vec::new();
        for &id in pattern_ids {
            if let Some(node) = initial.get_node(id) {
                constraints.push(TypeConstraint {
                    node_id: id,
                    required_type: node.kind.clone(),
                    required_label: node.label.clone(),
                });
            }
        }
        constraints
    }

    pub fn infer_domain(&self, _pattern: &Graph) -> String {
        // Dummy inference. In a full system, this would evaluate node kinds
        // to return "arithmetic", "logic", etc.
        "inferred_domain".into()
    }

    pub fn infer_rule_name(&self, _initial: &Graph, diff: &ReflectionDiff) -> String {
        format!(
            "rule_rm{}_add{}",
            diff.removed_nodes.len(),
            diff.added_nodes.len()
        )
    }

    pub fn generalize(
        &self,
        initial: &Graph,
        _final_g: &Graph,
        diff: &ReflectionDiff,
    ) -> Option<AbstractRule> {
        if diff.is_empty() {
            return None;
        }

        let mut pattern = Graph::new();
        let replacement = Graph::new();

        // Very simplified: pattern = removed + modified + context
        // replacement = added + modified + context
        // Real implementation copies the subgraphs correctly
        let pattern_ids: HashSet<_> = diff
            .removed_nodes
            .iter()
            .chain(diff.modified_nodes.iter())
            .chain(diff.context_nodes.iter())
            .copied()
            .collect();

        // Copy nodes to pattern
        for &id in &pattern_ids {
            if let Some(node) = initial.get_node(id) {
                let _ = pattern.insert_node(node.clone());
            }
        }

        let name = self.infer_rule_name(initial, diff);
        let domain = self.infer_domain(&pattern);
        let type_constraints = self.extract_type_constraints(initial, &pattern_ids);

        Some(AbstractRule {
            name,
            domain,
            pattern,
            replacement, // simplified logic omits copying replacements edges locally
            type_constraints,
            confidence: 0.5,
            observations: 1,
        })
    }

    pub fn reflect(&self, initial: &Graph, final_g: &Graph) -> Option<AbstractRule> {
        let diff = self.compute_diff(initial, final_g);
        self.generalize(initial, final_g, &diff)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Attributes;

    #[test]
    fn test_reflection_diff() {
        let mut g1 = Graph::new();
        let n1 = g1.add_node("operator", "+", Attributes::new());
        let n2 = g1.add_node("constant", "0", Attributes::new());
        g1.add_edge(n1, n2, "rhs").unwrap();

        let mut g2 = g1.clone();
        g2.remove_node(n2);

        // Mutate label for n1
        g2.get_node_mut(n1).unwrap().label = "*".into();

        let engine = ReflectionEngine::new();
        let diff = engine.compute_diff(&g1, &g2);

        assert!(diff.removed_nodes.contains(&n2));
        assert!(diff.modified_nodes.contains(&n1));
        assert!(diff.added_nodes.is_empty());
    }

    #[test]
    fn test_reflection_engine_generates_rule() {
        let mut g1 = Graph::new();
        let n1 = g1.add_node("operator", "+", Attributes::new());
        let mut g2 = g1.clone();
        g2.remove_node(n1);

        let engine = ReflectionEngine::new();
        let rule = engine.reflect(&g1, &g2).unwrap();

        assert_eq!(rule.name, "rule_rm1_add0");
        assert_eq!(rule.domain, "inferred_domain");
        assert_eq!(rule.type_constraints[0].required_type, "operator");
        assert_eq!(rule.type_constraints[0].required_label, "+");
    }
}
