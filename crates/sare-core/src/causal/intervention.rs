use crate::graph::{Graph, NodeId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Intervention {
    pub node_id: NodeId,
    pub attribute: String,
    pub value: String,
}

#[derive(Default)]
pub struct InterventionEngine;

impl InterventionEngine {
    pub fn new() -> Self {
        Self
    }

    /// Apply do(X = value) to a graph.
    /// Returns a new graph with the intervention applied. The original is untouched.
    pub fn do_intervention(&self, graph: &Graph, intervention: &Intervention) -> Graph {
        let mut new_graph = graph.clone();

        if let Some(node) = new_graph.get_node_mut(intervention.node_id) {
            match intervention.attribute.as_str() {
                "kind" => {
                    node.kind = intervention.value.clone();
                }
                "label" => {
                    node.label = intervention.value.clone();
                }
                "uncertainty" => {
                    if let Ok(val) = intervention.value.parse::<f64>() {
                        node.uncertainty = val;
                    }
                }
                _ => {
                    node.attributes
                        .insert(intervention.attribute.clone(), intervention.value.clone());
                }
            }
        }

        new_graph
    }

    /// Apply multiple interventions sequentially.
    pub fn do_interventions(&self, graph: &Graph, interventions: &[Intervention]) -> Graph {
        let mut new_graph = graph.clone();
        for intervention in interventions {
            new_graph = self.do_intervention(&new_graph, intervention);
        }
        new_graph
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Attributes;

    #[test]
    fn test_intervention_modifies_graph() {
        let mut graph = Graph::new();
        let node_id = graph.add_node("operator", "+", Attributes::new());

        let engine = InterventionEngine::new();
        let intervention = Intervention {
            node_id,
            attribute: "label".into(),
            value: "*".into(),
        };

        let new_graph = engine.do_intervention(&graph, &intervention);

        // Original untouched
        assert_eq!(graph.get_node(node_id).unwrap().label, "+");
        // New mutated
        assert_eq!(new_graph.get_node(node_id).unwrap().label, "*");
    }
}
