use super::intervention::{Intervention, InterventionEngine};
use crate::graph::Graph;

#[derive(Debug, Clone)]
pub struct CounterfactualResult {
    pub intervention: Intervention,
    pub energy_original: f64,
    pub energy_counterfactual: f64,
    pub delta: f64,
}

#[derive(Default)]
pub struct CounterfactualSimulator {
    engine: InterventionEngine,
}

impl CounterfactualSimulator {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn simulate<F>(
        &self,
        graph: &Graph,
        intervention: &Intervention,
        score_fn: F,
    ) -> CounterfactualResult
    where
        F: Fn(&Graph) -> f64,
    {
        let energy_original = score_fn(graph);
        let cf_graph = self.engine.do_intervention(graph, intervention);
        let energy_counterfactual = score_fn(&cf_graph);

        CounterfactualResult {
            intervention: intervention.clone(),
            energy_original,
            energy_counterfactual,
            delta: energy_counterfactual - energy_original,
        }
    }

    pub fn compare_interventions<F>(
        &self,
        graph: &Graph,
        interventions: &[Intervention],
        score_fn: F,
    ) -> Vec<CounterfactualResult>
    where
        F: Fn(&Graph) -> f64,
    {
        let energy_original = score_fn(graph);
        let mut results = Vec::with_capacity(interventions.len());

        for intervention in interventions {
            let cf_graph = self.engine.do_intervention(graph, intervention);
            let energy_counterfactual = score_fn(&cf_graph);

            results.push(CounterfactualResult {
                intervention: intervention.clone(),
                energy_original,
                energy_counterfactual,
                delta: energy_counterfactual - energy_original,
            });
        }

        // Sort by most impactful (largest energy reduction, meaning most negative delta)
        results.sort_by(|a, b| {
            a.delta
                .partial_cmp(&b.delta)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    }

    pub fn find_most_impactful<F>(
        &self,
        graph: &Graph,
        interventions: &[Intervention],
        score_fn: F,
    ) -> Option<CounterfactualResult>
    where
        F: Fn(&Graph) -> f64,
    {
        let sorted_results = self.compare_interventions(graph, interventions, score_fn);
        sorted_results.into_iter().next()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Attributes;

    #[test]
    fn test_counterfactual_finds_most_impactful() {
        let mut graph = Graph::new();
        let n1 = graph.add_node("variable", "X", Attributes::new());
        // Simple scoring: if label is "Y", energy is 10.0, if "Z", energy is 5.0, else 100.0
        let score_fn = |g: &Graph| -> f64 {
            let label = &g.get_node(n1).unwrap().label;
            match label.as_str() {
                "Y" => 10.0,
                "Z" => 5.0,
                _ => 100.0,
            }
        };

        let sim = CounterfactualSimulator::new();
        let i1 = Intervention {
            node_id: n1,
            attribute: "label".into(),
            value: "Y".into(),
        };
        let i2 = Intervention {
            node_id: n1,
            attribute: "label".into(),
            value: "Z".into(),
        };

        let result = sim
            .find_most_impactful(&graph, &[i1, i2], score_fn)
            .unwrap();

        // i2 drops energy to 5.0, which is delta -95.0.
        assert_eq!(result.intervention.value, "Z");
        assert_eq!(result.delta, -95.0);
    }
}
