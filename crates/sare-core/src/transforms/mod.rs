use crate::graph::{Attributes, Graph, GraphError, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

pub type TransformId = String;
pub type MatchContext = BTreeMap<String, NodeId>;

#[derive(Debug, Clone, PartialEq)]
pub struct TransformApplication {
    pub graph: Graph,
    pub estimated_delta: f64,
}

pub trait Transform {
    fn id(&self) -> &str;
    fn family(&self) -> &str;
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext>;
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError>;
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TransformDescriptor {
    pub id: TransformId,
    pub family: String,
}

#[derive(Default)]
pub struct TransformRegistry {
    transforms: Vec<std::sync::Arc<dyn Transform + Send + Sync>>,
}

impl TransformRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register<T>(&mut self, transform: T)
    where
        T: Transform + Send + Sync + 'static,
    {
        self.transforms.push(std::sync::Arc::new(transform));
    }

    pub fn len(&self) -> usize {
        self.transforms.len()
    }

    pub fn is_empty(&self) -> bool {
        self.transforms.is_empty()
    }

    pub fn descriptors(&self) -> Vec<TransformDescriptor> {
        self.transforms
            .iter()
            .map(|transform| TransformDescriptor {
                id: transform.id().to_string(),
                family: transform.family().to_string(),
            })
            .collect()
    }

    pub fn all(&self) -> &[std::sync::Arc<dyn Transform + Send + Sync>] {
        &self.transforms
    }

    /// Reorder the registry so that transforms whose IDs appear in `ids` come
    /// first (in the order given), followed by any remaining transforms in
    /// their original relative order.  This is how live promotion affects
    /// search: high-support transforms get tried first by BeamSearch.
    pub fn reorder_by_ids(&mut self, ids: &[String]) {
        if ids.is_empty() {
            return;
        }
        let mut front: Vec<std::sync::Arc<dyn Transform + Send + Sync>> =
            Vec::with_capacity(ids.len());
        let mut rest: Vec<std::sync::Arc<dyn Transform + Send + Sync>> =
            Vec::with_capacity(self.transforms.len());

        for id in ids {
            if let Some(pos) = self.transforms.iter().position(|t| t.id() == id) {
                front.push(self.transforms[pos].clone());
            }
        }
        for t in &self.transforms {
            if !ids.iter().any(|id| id == t.id()) {
                rest.push(t.clone());
            }
        }
        front.extend(rest);
        self.transforms = front;
    }
}

pub mod algebra;
pub mod chemistry;
pub mod code;
pub mod fraction;
pub mod logic;
pub mod physics;

/// Registry preloaded with every built-in transform across families.
/// Callers who want a narrower set can start from `TransformRegistry::new()`.
pub fn default_registry() -> TransformRegistry {
    let mut registry = TransformRegistry::new();
    // Algebra / arithmetic identities
    registry.register(AddZeroElimination);
    registry.register(MulOneElimination);
    registry.register(MulZeroElimination);
    registry.register(algebra::SubSelf);
    registry.register(algebra::DivSelf);
    // Arithmetic constant folding
    registry.register(algebra::AddConstants);
    registry.register(algebra::SubConstants);
    registry.register(algebra::MulConstants);
    // Logic identities
    registry.register(logic::DoubleNegation);
    registry.register(logic::AndSelf);
    registry.register(logic::OrSelf);
    registry.register(logic::AndTrue);
    registry.register(logic::OrFalse);
    registry.register(logic::AndFalse);
    registry.register(logic::OrTrue);
    // De Morgan (both directions — inverse enables contradiction chains
    // like `(A∧B) ∧ (¬A ∨ ¬B) → false`).
    registry.register(logic::DeMorganAnd);
    registry.register(logic::DeMorganOr);
    registry.register(logic::DeMorganAndInverse);
    registry.register(logic::DeMorganOrInverse);
    // Complement / tautology / contradiction
    registry.register(logic::OrComplement);
    registry.register(logic::AndComplement);
    registry.register(logic::NotTrue);
    registry.register(logic::NotFalse);
    // Chemistry domain (9 transforms)
    registry.register(chemistry::IdealGasLaw);
    registry.register(chemistry::ChemicalReactionStoichiometry);
    registry.register(chemistry::MassBalance);
    registry.register(chemistry::StoichiometryCoefficients);
    registry.register(chemistry::AvogadroConversion);
    registry.register(chemistry::ConservationOfMass);
    registry.register(chemistry::MolarMassEquation);
    registry.register(chemistry::PHDefinition);
    registry.register(chemistry::GibbsFreeEnergy);
    // Physics domain (14 transforms)
    registry.register(physics::NewtonSecondLaw);
    registry.register(physics::KinematicPosition);
    registry.register(physics::KinematicVelocity);
    registry.register(physics::KinematicVelocitySquared);
    registry.register(physics::ConservationOfEnergy);
    registry.register(physics::WorkEnergyTheorem);
    registry.register(physics::GravitationalPotential);
    registry.register(physics::KineticEnergy);
    registry.register(physics::GravitationalForce);
    registry.register(physics::CircularMotion);
    registry.register(physics::MomentumConservation);
    registry.register(physics::HookesLaw);
    registry.register(physics::IdealGasThermo);
    registry.register(physics::OhmsLaw);
    // Fraction domain (6 transforms)
    registry.register(fraction::FractionSimplify);
    registry.register(fraction::FractionAdd);
    registry.register(fraction::FractionMul);
    registry.register(fraction::FractionDiv);
    registry.register(fraction::MixedToImproper);
    registry.register(fraction::FractionElim);
    // Code / AST domain (8 transforms)
    registry.register(code::ConstantFolding);
    registry.register(code::DeadCodeElim);
    registry.register(code::AlgebraicSimplify);
    registry.register(code::LoopUnroll);
    registry.register(code::InlineTrivial);
    registry.register(code::ReturnSimplify);
    registry.register(code::NullCoalesce);
    registry.register(code::BoolSimplify);
    registry
}

#[derive(Debug, Clone, Copy, Default)]
pub struct AddZeroElimination;

impl Transform for AddZeroElimination {
    fn id(&self) -> &str {
        "add_zero_elim"
    }

    fn family(&self) -> &str {
        "algebra"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_identity_matches(graph, &["+", "add"], "0", "zero")
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        simplify_binary_operator(graph, context, -3.0)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MulOneElimination;

impl Transform for MulOneElimination {
    fn id(&self) -> &str {
        "mul_one_elim"
    }

    fn family(&self) -> &str {
        "algebra"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_identity_matches(graph, &["*", "mul"], "1", "one")
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        simplify_binary_operator(graph, context, -3.0)
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct MulZeroElimination;

impl Transform for MulZeroElimination {
    fn id(&self) -> &str {
        "mul_zero_elim"
    }

    fn family(&self) -> &str {
        "algebra"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut matches = Vec::new();

        for node in graph.nodes() {
            if !(node.kind == "operator" && matches!(node.label.as_str(), "*" | "mul")) {
                continue;
            }

            for edge in graph.outgoing(node.id) {
                if let Some(child) = graph.get_node(edge.target) {
                    if child.kind == "constant" && child.label == "0" {
                        let mut ctx = MatchContext::new();
                        ctx.insert("op".into(), node.id);
                        ctx.insert("zero".into(), child.id);
                        matches.push(ctx);
                        break;
                    }
                }
            }
        }

        matches
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
        let mut next = graph.clone();

        let outgoing_targets: Vec<NodeId> = next
            .outgoing(op_id)
            .iter()
            .map(|edge| edge.target)
            .collect();
        let outgoing_edge_ids: Vec<_> = next.outgoing(op_id).iter().map(|edge| edge.id).collect();
        for edge_id in outgoing_edge_ids {
            next.remove_edge(edge_id);
        }

        for target in outgoing_targets {
            if target != op_id && next.incoming(target).is_empty() {
                next.remove_node(target);
            }
        }

        let op_node = next
            .get_node_mut(op_id)
            .ok_or(GraphError::MissingNode(op_id))?;
        op_node.kind = "constant".into();
        op_node.label = "0".into();
        op_node.attributes = Attributes::new();
        op_node.uncertainty = 0.0;

        Ok(TransformApplication {
            graph: next,
            estimated_delta: -3.0,
        })
    }
}

fn binary_identity_matches(
    graph: &Graph,
    operator_labels: &[&str],
    constant_value: &str,
    constant_key: &str,
) -> Vec<MatchContext> {
    let mut matches = Vec::new();

    for node in graph.nodes() {
        if !(node.kind == "operator" && operator_labels.iter().any(|label| *label == node.label)) {
            continue;
        }

        let children = graph.outgoing(node.id);
        for edge in &children {
            let Some(child) = graph.get_node(edge.target) else {
                continue;
            };

            if !(child.kind == "constant" && child.label == constant_value) {
                continue;
            }

            let other = children.iter().find(|candidate| candidate.id != edge.id);
            let Some(other) = other else {
                continue;
            };

            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), node.id);
            ctx.insert(constant_key.into(), child.id);
            ctx.insert("other".into(), other.target);
            matches.push(ctx);
        }
    }

    matches
}

fn simplify_binary_operator(
    graph: &Graph,
    context: &MatchContext,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let other_id = *context.get("other").ok_or(GraphError::MissingNode(0))?;

    let mut next = graph.clone();

    let incoming_edges: Vec<_> = next
        .incoming(op_id)
        .iter()
        .map(|edge| (edge.id, edge.source, edge.relationship.clone()))
        .collect();

    for (edge_id, source, relationship) in incoming_edges {
        next.remove_edge(edge_id);
        next.add_edge(source, other_id, relationship)?;
    }

    next.remove_node(op_id);

    if let Some(redundant_id) = context
        .get("zero")
        .copied()
        .or_else(|| context.get("one").copied())
    {
        if next.contains_node(redundant_id) {
            next.remove_node(redundant_id);
        }
    }

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        default_registry, AddZeroElimination, MulOneElimination, MulZeroElimination, Transform,
    };
    use crate::graph::{Attributes, Graph};

    #[test]
    fn default_registry_contains_initial_transforms() {
        let registry = default_registry();
        let ids: Vec<String> = registry
            .descriptors()
            .into_iter()
            .map(|item| item.id)
            .collect();
        // algebra(8) + logic(13) + chemistry(9) + physics(14) + fraction(6) + code(8) = 58
        assert!(registry.len() >= 49);
        for expected in [
            "add_zero_elim",
            "mul_one_elim",
            "mul_zero_elim",
            "sub_self_zero",
            "div_self_one",
            "add_constants_fold",
            "sub_constants_fold",
            "mul_constants_fold",
            "double_negation",
            "and_self_idempotent",
            "or_self_idempotent",
            "and_true_identity",
            "or_false_identity",
            "and_false_annihilation",
            "or_true_annihilation",
            "de_morgan_and",
            "de_morgan_or",
            "or_complement",
            "and_complement",
            "not_true",
            "not_false",
        ] {
            assert!(
                ids.iter().any(|s| s == expected),
                "missing {expected} from default registry"
            );
        }
    }

    #[test]
    fn add_zero_matches_and_rewrites_to_other_operand() {
        let mut graph = Graph::new();
        let parent = graph.add_node("operator", "=", Attributes::new());
        let add = graph.add_node("operator", "+", Attributes::new());
        let x = graph.add_node("variable", "x", Attributes::new());
        let zero = graph.add_node("constant", "0", Attributes::new());
        graph.add_edge(parent, add, "rhs").unwrap();
        graph.add_edge(add, x, "lhs").unwrap();
        graph.add_edge(add, zero, "rhs").unwrap();

        let transform = AddZeroElimination;
        let matches = transform.match_graph(&graph);
        assert_eq!(matches.len(), 1);

        let applied = transform.apply(&graph, &matches[0]).unwrap();
        let rewritten = applied.graph;
        assert!(!rewritten.contains_node(add));
        assert!(!rewritten.contains_node(zero));
        assert_eq!(rewritten.incoming(x).len(), 1);
        assert_eq!(rewritten.incoming(x)[0].source, parent);
    }

    #[test]
    fn mul_one_matches_and_rewrites_to_other_operand() {
        let mut graph = Graph::new();
        let parent = graph.add_node("operator", "=", Attributes::new());
        let mul = graph.add_node("operator", "*", Attributes::new());
        let x = graph.add_node("variable", "x", Attributes::new());
        let one = graph.add_node("constant", "1", Attributes::new());
        graph.add_edge(parent, mul, "rhs").unwrap();
        graph.add_edge(mul, x, "lhs").unwrap();
        graph.add_edge(mul, one, "rhs").unwrap();

        let transform = MulOneElimination;
        let matches = transform.match_graph(&graph);
        assert_eq!(matches.len(), 1);

        let applied = transform.apply(&graph, &matches[0]).unwrap();
        let rewritten = applied.graph;
        assert!(!rewritten.contains_node(mul));
        assert!(!rewritten.contains_node(one));
        assert_eq!(rewritten.incoming(x).len(), 1);
    }

    #[test]
    fn mul_zero_turns_operator_into_constant_zero() {
        let mut graph = Graph::new();
        let mul = graph.add_node("operator", "*", Attributes::new());
        let x = graph.add_node("variable", "x", Attributes::new());
        let zero = graph.add_node("constant", "0", Attributes::new());
        graph.add_edge(mul, x, "lhs").unwrap();
        graph.add_edge(mul, zero, "rhs").unwrap();

        let transform = MulZeroElimination;
        let matches = transform.match_graph(&graph);
        assert_eq!(matches.len(), 1);

        let applied = transform.apply(&graph, &matches[0]).unwrap();
        let rewritten = applied.graph;
        let mul_node = rewritten.get_node(mul).unwrap();
        assert_eq!(mul_node.kind, "constant");
        assert_eq!(mul_node.label, "0");
        assert_eq!(rewritten.outgoing(mul).len(), 0);
    }
}
