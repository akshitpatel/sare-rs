use super::trace_miner::TransformPattern;
use crate::graph::{Graph, GraphError};
use crate::transforms::{MatchContext, Transform, TransformApplication, TransformRegistry};
use std::sync::Arc;

pub struct MacroTransform {
    name: String,
    step_ids: Vec<String>,
    steps: Vec<Arc<dyn Transform + Send + Sync>>,
}

impl MacroTransform {
    pub fn new(
        name: String,
        step_ids: Vec<String>,
        steps: Vec<Arc<dyn Transform + Send + Sync>>,
    ) -> Self {
        Self {
            name,
            step_ids,
            steps,
        }
    }

    pub fn step_count(&self) -> usize {
        self.step_ids.len()
    }

    pub fn step_names(&self) -> &[String] {
        &self.step_ids
    }
}

impl Transform for MacroTransform {
    fn id(&self) -> &str {
        &self.name
    }

    fn family(&self) -> &str {
        "macro"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        if let Some(first_step) = self.steps.first() {
            first_step.match_graph(graph)
        } else {
            Vec::new()
        }
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        if self.steps.is_empty() {
            return Ok(TransformApplication {
                graph: graph.clone(),
                estimated_delta: 0.0,
            });
        }

        let mut current_graph = graph.clone();
        let mut total_delta = 0.0;

        // Apply the first step with the directly provided context
        let first_application = self.steps[0].apply(&current_graph, context)?;
        current_graph = first_application.graph;
        total_delta += first_application.estimated_delta;

        // Apply remaining steps greedily (first match found is taken)
        // If a step fails to find any match, the macro atomically fails.
        for step in self.steps.iter().skip(1) {
            let possible_matches = step.match_graph(&current_graph);
            if let Some(next_context) = possible_matches.into_iter().next() {
                let next_app = step.apply(&current_graph, &next_context)?;
                current_graph = next_app.graph;
                total_delta += next_app.estimated_delta;
            } else {
                return Err(GraphError::InvalidOperation(
                    "Macro step failed to match intermediate graph".into(),
                ));
            }
        }

        Ok(TransformApplication {
            graph: current_graph,
            estimated_delta: total_delta,
        })
    }
}

pub struct MacroBuilder;

impl MacroBuilder {
    pub fn generate_name(pattern: &TransformPattern) -> String {
        format!("macro_{}", pattern.sequence.join("_"))
    }

    pub fn build(
        pattern: &TransformPattern,
        registry: &TransformRegistry,
    ) -> Option<MacroTransform> {
        let mut steps = Vec::new();

        for step_id in &pattern.sequence {
            let step = registry.all().iter().find(|t| t.id() == step_id)?;
            steps.push(Arc::clone(step));
        }

        let name = Self::generate_name(pattern);
        Some(MacroTransform::new(name, pattern.sequence.clone(), steps))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Attributes, Graph};
    use crate::transforms::{default_registry, Transform};

    #[test]
    fn test_macro_builder_builds_and_applies() {
        let registry = default_registry();
        let pattern = TransformPattern {
            sequence: vec!["add_zero_elim".into(), "mul_one_elim".into()],
            frequency: 10,
            avg_compression_ratio: 2.0,
            avg_energy_reduction: -5.0,
        };

        let macro_transform = MacroBuilder::build(&pattern, &registry).unwrap();
        assert_eq!(macro_transform.id(), "macro_add_zero_elim_mul_one_elim");
        assert_eq!(macro_transform.step_count(), 2);

        // Build: x * 1 + 0
        // Outer is +, inner lhs is *, inner rhs is 0
        // Inner lhs is x * 1
        let mut graph = Graph::new();
        let add = graph.add_node("operator", "+", Attributes::new());
        let mul = graph.add_node("operator", "*", Attributes::new());
        let x = graph.add_node("variable", "x", Attributes::new());
        let one = graph.add_node("constant", "1", Attributes::new());
        let zero = graph.add_node("constant", "0", Attributes::new());

        graph.add_edge(add, mul, "lhs").unwrap();
        graph.add_edge(add, zero, "rhs").unwrap();
        graph.add_edge(mul, x, "lhs").unwrap();
        graph.add_edge(mul, one, "rhs").unwrap();

        // 1. match
        let matches = macro_transform.match_graph(&graph);
        assert!(!matches.is_empty(), "macro failed to find initial context");

        // 2. apply
        let result = macro_transform.apply(&graph, &matches[0]);
        assert!(result.is_ok(), "macro application failed");

        let next_graph = result.unwrap().graph;
        // x * 1 + 0 -> x * 1 -> x. So 'add', 'zero', 'mul', 'one' should be gone or disconnected.
        assert_eq!(next_graph.incoming(x).len(), 0);
        assert!(!next_graph.contains_node(add));
        assert!(!next_graph.contains_node(zero));
    }
}
