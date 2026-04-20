use crate::graph::Graph;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EnergyScore {
    pub components: BTreeMap<String, f64>,
}

impl EnergyScore {
    pub fn total(&self) -> f64 {
        self.components.values().sum()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EnergyWeights {
    pub syntax: f64,
    pub complexity: f64,
    pub redundancy: f64,
    pub uncertainty: f64,
}

impl Default for EnergyWeights {
    fn default() -> Self {
        Self {
            syntax: 1.0,
            complexity: 0.5,
            redundancy: 0.8,
            uncertainty: 0.2,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum EnergyDomain {
    #[default]
    General,
    Calculus,
    Distribution,
    Factoring,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct EnergyEvaluator {
    pub weights: EnergyWeights,
    pub domain: EnergyDomain,
}

impl EnergyEvaluator {
    pub fn new(weights: EnergyWeights, domain: EnergyDomain) -> Self {
        Self { weights, domain }
    }

    pub fn compute(&self, graph: &Graph) -> EnergyScore {
        let mut score = EnergyScore::default();

        let syntax = graph
            .nodes()
            .map(|node| {
                if node.kind == "error" || node.kind.is_empty() {
                    5.0
                } else if node.kind == "unknown" || node.label == "?" {
                    8.0
                } else {
                    0.0
                }
            })
            .sum::<f64>();
        score
            .components
            .insert("syntax".into(), self.weights.syntax * syntax);

        let complexity = graph.node_count() as f64 + graph.edge_count() as f64 * 0.5;
        score
            .components
            .insert("complexity".into(), self.weights.complexity * complexity);

        let mut redundancy = 0.0;
        let mut seen_labels = BTreeMap::<String, usize>::new();
        for node in graph.nodes() {
            if !node.label.is_empty() {
                let entry = seen_labels.entry(node.label.clone()).or_default();
                if *entry > 0 {
                    redundancy += 2.0;
                }
                *entry += 1;
            }

            if node.kind == "operator" && matches!(node.label.as_str(), "+" | "add") {
                for edge in graph.outgoing(node.id) {
                    if let Some(child) = graph.get_node(edge.target) {
                        if child.kind == "constant" && child.label == "0" {
                            redundancy += 3.0;
                        }
                    }
                }
            }

            if node.kind == "operator" && matches!(node.label.as_str(), "*" | "mul") {
                for edge in graph.outgoing(node.id) {
                    if let Some(child) = graph.get_node(edge.target) {
                        if child.kind == "constant" && child.label == "1" {
                            redundancy += 3.0;
                        }
                    }
                }
            }
        }

        let uncertainty = graph.nodes().map(|node| node.uncertainty).sum::<f64>();

        score
            .components
            .insert("redundancy".into(), self.weights.redundancy * redundancy);
        score
            .components
            .insert("uncertainty".into(), self.weights.uncertainty * uncertainty);

        match self.domain {
            EnergyDomain::Calculus => {
                let calc_penalty = self.calculus_penalty(graph);
                *score.components.entry("redundancy".into()).or_insert(0.0) += calc_penalty;
            }
            EnergyDomain::Distribution => {
                let penalty = self.distribution_penalty(graph);
                *score.components.entry("complexity".into()).or_insert(0.0) += penalty;
            }
            EnergyDomain::Factoring => {
                let penalty = self.factoring_penalty(graph);
                *score.components.entry("complexity".into()).or_insert(0.0) += penalty;
            }
            EnergyDomain::General => {}
        }

        score
    }

    fn calculus_penalty(&self, graph: &Graph) -> f64 {
        let mut penalty = 0.0;

        for node in graph.nodes() {
            if node.kind != "operator" {
                continue;
            }

            let is_derivative = matches!(node.label.as_str(), "d/dx" | "derivative" | "diff");
            let is_integral = node.label == "integral";

            if !(is_derivative || is_integral) {
                continue;
            }

            let children = graph.outgoing(node.id);
            if children.is_empty() {
                penalty += 5.0;
                continue;
            }

            let inner = graph.get_node(children[0].target);
            let Some(inner) = inner else {
                penalty += 5.0;
                continue;
            };

            if inner.kind == "variable" {
                penalty += if is_integral { 8.0 } else { 1.5 };
            } else if inner.kind == "constant" {
                penalty += if is_integral { 5.0 } else { 1.5 };
            } else if inner.kind == "operator" && matches!(inner.label.as_str(), "^" | "**") {
                penalty += if is_integral { 10.0 } else { 5.0 };
            } else if inner.kind == "operator" && matches!(inner.label.as_str(), "+" | "add") {
                penalty += if is_integral { 14.0 } else { 8.0 };
            } else if inner.kind == "operator" && matches!(inner.label.as_str(), "*" | "mul") {
                penalty += if is_integral { 12.0 } else { 8.0 };
            } else if inner.kind == "operator" && matches!(inner.label.as_str(), "sin" | "cos") {
                let nested = graph.outgoing(inner.id);
                if let Some(first) = nested.first() {
                    if let Some(sine_inner) = graph.get_node(first.target) {
                        if sine_inner.kind == "variable" {
                            penalty += 3.0;
                        } else {
                            penalty += 15.0;
                        }
                    } else {
                        penalty += 5.0;
                    }
                } else {
                    penalty += 5.0;
                }
            } else {
                penalty += if is_integral { 10.0 } else { 8.0 };
            }
        }

        penalty
    }

    fn distribution_penalty(&self, graph: &Graph) -> f64 {
        let mut penalty = 0.0;
        for node in graph.nodes() {
            if node.kind == "operator" && matches!(node.label.as_str(), "*" | "mul") {
                for edge in graph.outgoing(node.id) {
                    if let Some(child) = graph.get_node(edge.target) {
                        if child.kind == "operator" && matches!(child.label.as_str(), "+" | "add") {
                            penalty += 5.0;
                            break;
                        }
                    }
                }
            }
        }
        penalty
    }

    fn factoring_penalty(&self, graph: &Graph) -> f64 {
        let mut penalty = 0.0;
        for node in graph.nodes() {
            if !(node.kind == "operator" && matches!(node.label.as_str(), "+" | "add")) {
                continue;
            }

            let children = graph.outgoing(node.id);
            if children.len() != 2 {
                continue;
            }

            let left = children[0].target;
            let right = children[1].target;
            let Some(left_node) = graph.get_node(left) else {
                continue;
            };
            let Some(right_node) = graph.get_node(right) else {
                continue;
            };

            if !(left_node.kind == "operator" && matches!(left_node.label.as_str(), "*" | "mul")) {
                continue;
            }
            if !(right_node.kind == "operator" && matches!(right_node.label.as_str(), "*" | "mul"))
            {
                continue;
            }

            let left_children = graph.outgoing(left_node.id);
            let right_children = graph.outgoing(right_node.id);
            if left_children.len() != 2 || right_children.len() != 2 {
                continue;
            }

            let left_labels: Vec<String> = left_children
                .iter()
                .filter_map(|edge| graph.get_node(edge.target))
                .map(|node| node.label.clone())
                .collect();
            let right_labels: Vec<String> = right_children
                .iter()
                .filter_map(|edge| graph.get_node(edge.target))
                .map(|node| node.label.clone())
                .collect();

            if left_labels.iter().any(|label| right_labels.contains(label)) {
                penalty += 5.0;
            }
        }
        penalty
    }
}

#[cfg(test)]
mod tests {
    use super::{EnergyDomain, EnergyEvaluator, EnergyWeights};
    use crate::graph::{Attributes, Graph};

    #[test]
    fn syntax_penalizes_unknown_and_error_nodes() {
        let mut graph = Graph::new();
        graph.add_node("unknown", "?", Attributes::new());
        graph.add_node("error", "broken", Attributes::new());

        let score = EnergyEvaluator::default().compute(&graph);
        assert!(score.components["syntax"] >= 13.0);
    }

    #[test]
    fn redundancy_penalizes_duplicate_labels_and_identity_patterns() {
        let mut graph = Graph::new();
        let plus = graph.add_node("operator", "+", Attributes::new());
        let x1 = graph.add_node("variable", "x", Attributes::new());
        let zero = graph.add_node("constant", "0", Attributes::new());
        let _x2 = graph.add_node("variable", "x", Attributes::new());
        graph.add_edge(plus, x1, "lhs").unwrap();
        graph.add_edge(plus, zero, "rhs").unwrap();

        let score = EnergyEvaluator::default().compute(&graph);
        assert!(score.components["redundancy"] > 0.0);
    }

    #[test]
    fn uncertainty_is_weighted_from_node_values() {
        let mut graph = Graph::new();
        let node_id = graph.add_node("variable", "x", Attributes::new());
        graph.get_node_mut(node_id).unwrap().uncertainty = 2.5;

        let score = EnergyEvaluator::default().compute(&graph);
        assert_eq!(score.components["uncertainty"], 0.5);
    }

    #[test]
    fn distribution_domain_penalizes_factored_multiplication_over_addition() {
        let mut graph = Graph::new();
        let mul = graph.add_node("operator", "*", Attributes::new());
        let a = graph.add_node("variable", "a", Attributes::new());
        let add = graph.add_node("operator", "+", Attributes::new());
        let b = graph.add_node("variable", "b", Attributes::new());
        let c = graph.add_node("variable", "c", Attributes::new());
        graph.add_edge(mul, a, "lhs").unwrap();
        graph.add_edge(mul, add, "rhs").unwrap();
        graph.add_edge(add, b, "lhs").unwrap();
        graph.add_edge(add, c, "rhs").unwrap();

        let evaluator = EnergyEvaluator::new(EnergyWeights::default(), EnergyDomain::Distribution);
        let score = evaluator.compute(&graph);
        assert!(score.components["complexity"] >= 5.0);
    }

    #[test]
    fn factoring_domain_penalizes_distributed_common_factor_shape() {
        let mut graph = Graph::new();
        let add = graph.add_node("operator", "+", Attributes::new());
        let left_mul = graph.add_node("operator", "*", Attributes::new());
        let right_mul = graph.add_node("operator", "*", Attributes::new());
        let a1 = graph.add_node("variable", "a", Attributes::new());
        let b = graph.add_node("variable", "b", Attributes::new());
        let a2 = graph.add_node("variable", "a", Attributes::new());
        let c = graph.add_node("variable", "c", Attributes::new());
        graph.add_edge(add, left_mul, "lhs").unwrap();
        graph.add_edge(add, right_mul, "rhs").unwrap();
        graph.add_edge(left_mul, a1, "lhs").unwrap();
        graph.add_edge(left_mul, b, "rhs").unwrap();
        graph.add_edge(right_mul, a2, "lhs").unwrap();
        graph.add_edge(right_mul, c, "rhs").unwrap();

        let evaluator = EnergyEvaluator::new(EnergyWeights::default(), EnergyDomain::Factoring);
        let score = evaluator.compute(&graph);
        assert!(score.components["complexity"] >= 5.0);
    }
}
