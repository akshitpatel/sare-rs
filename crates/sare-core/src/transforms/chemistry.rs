//! Chemistry domain transforms — 9 classes ported from
//! `python/sare/transforms/chemistry_transforms.py`.
//!
//! These transforms recognise chemical equation patterns and simplify them.
//! All energy deltas are negative (reductions), matching the Python originals.

use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError, NodeId};

// ── helpers ──────────────────────────────────────────────────────────────────

/// Return the left_operand and right_operand child NodeIds for an "=" node.
fn eq_operands(graph: &Graph, eq_id: NodeId) -> (Option<NodeId>, Option<NodeId>) {
    let mut lhs = None;
    let mut rhs = None;
    for edge in graph.outgoing(eq_id) {
        match edge.relationship.as_str() {
            "left_operand" | "lhs" => lhs = Some(edge.target),
            "right_operand" | "rhs" => rhs = Some(edge.target),
            _ => {}
        }
    }
    (lhs, rhs)
}

/// Redirect every incoming edge of `old_id` to point at `new_id` instead.
fn redirect_parents(graph: &mut Graph, old_id: NodeId, new_id: NodeId) {
    let incoming: Vec<_> = graph
        .incoming(old_id)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, src, rel) in incoming {
        graph.remove_edge(eid);
        let _ = graph.add_edge(src, new_id, rel);
    }
}

// ── transform structs ─────────────────────────────────────────────────────────

/// `PV = nRT` — recognise ideal gas expressions: `=` with two operator children.
#[derive(Debug, Clone, Copy, Default)]
pub struct IdealGasLaw;

impl Transform for IdealGasLaw {
    fn id(&self) -> &str {
        "chemistry_ideal_gas_pv_nrt"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    let lhs = graph.get_node(l);
                    let rhs = graph.get_node(r);
                    if lhs.is_some_and(|n| n.kind == "operator")
                        && rhs.is_some_and(|n| n.kind == "operator")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let eq_id = *context.get("eq_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        if let Some(node) = g.get_node_mut(eq_id) {
            node.attributes
                .insert("recognized".into(), "ideal_gas".into());
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -1.5,
        })
    }
}

/// `coeff * formula + formula` — stoichiometric reaction pattern.
#[derive(Debug, Clone, Copy, Default)]
pub struct ChemicalReactionStoichiometry;

impl Transform for ChemicalReactionStoichiometry {
    fn id(&self) -> &str {
        "chemistry_stoich_reaction"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut results = Vec::new();
        for node in graph.nodes() {
            if node.kind != "operator" || node.label != "+" {
                continue;
            }
            let children: Vec<NodeId> = graph.outgoing(node.id).iter().map(|e| e.target).collect();
            let has_coeff = children.iter().any(|&id| {
                graph
                    .get_node(id)
                    .is_some_and(|n| n.kind == "operator" && n.label == "*")
            });
            let has_vars = children.iter().any(|&id| {
                graph
                    .get_node(id)
                    .is_some_and(|n| matches!(n.kind.as_str(), "variable" | "constant"))
            });
            if has_coeff && has_vars {
                let mut ctx = MatchContext::new();
                ctx.insert("plus_id".into(), node.id);
                results.push(ctx);
            }
        }
        results
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let plus_id = *context.get("plus_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        // Remove direct children (reactant subtrees), replace + with "reaction" constant.
        let child_ids: Vec<NodeId> = g.outgoing(plus_id).iter().map(|e| e.target).collect();
        let edge_ids: Vec<_> = g.outgoing(plus_id).iter().map(|e| e.id).collect();
        for eid in edge_ids {
            g.remove_edge(eid);
        }
        for cid in child_ids {
            if g.incoming(cid).is_empty() {
                g.remove_node(cid);
            }
        }
        if let Some(node) = g.get_node_mut(plus_id) {
            node.kind = "constant".into();
            node.label = "reaction".into();
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -3.0,
        })
    }
}

/// `variable = variable` — mass conservation / balance equation.
#[derive(Debug, Clone, Copy, Default)]
pub struct MassBalance;

impl Transform for MassBalance {
    fn id(&self) -> &str {
        "chemistry_mass_balance"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    if graph.get_node(l).is_some_and(|n| n.kind == "variable")
                        && graph.get_node(r).is_some_and(|n| n.kind == "variable")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        ctx.insert("lhs_id".into(), l);
                        ctx.insert("rhs_id".into(), r);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let eq_id = *context.get("eq_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        for key in ["lhs_id", "rhs_id"] {
            if let Some(&nid) = context.get(key) {
                if g.incoming(nid).len() <= 1 {
                    g.remove_node(nid);
                }
            }
        }
        if let Some(node) = g.get_node_mut(eq_id) {
            node.kind = "constant".into();
            node.label = "True".into();
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -2.0,
        })
    }
}

/// `1 * formula → formula` — remove unit stoichiometric coefficients.
#[derive(Debug, Clone, Copy, Default)]
pub struct StoichiometryCoefficients;

impl Transform for StoichiometryCoefficients {
    fn id(&self) -> &str {
        "chemistry_stoich_coeff_one"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut results = Vec::new();
        for node in graph.nodes() {
            if node.kind != "operator" || node.label != "*" {
                continue;
            }
            let (lhs_id, rhs_id) = eq_operands(graph, node.id);
            // Also try lhs/rhs edge names used by algebra transforms
            let left_id = lhs_id.or_else(|| {
                graph
                    .outgoing(node.id)
                    .iter()
                    .find(|e| matches!(e.relationship.as_str(), "lhs" | "left_operand" | "left"))
                    .map(|e| e.target)
            });
            let right_id = rhs_id.or_else(|| {
                graph
                    .outgoing(node.id)
                    .iter()
                    .find(|e| matches!(e.relationship.as_str(), "rhs" | "right_operand" | "right"))
                    .map(|e| e.target)
            });
            if let Some(l) = left_id {
                if graph
                    .get_node(l)
                    .is_some_and(|n| n.kind == "constant" && n.label == "1")
                {
                    if let Some(r) = right_id {
                        let mut ctx = MatchContext::new();
                        ctx.insert("mul_id".into(), node.id);
                        ctx.insert("coeff_id".into(), l);
                        ctx.insert("formula_id".into(), r);
                        results.push(ctx);
                    }
                }
            }
        }
        results
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let mul_id = *context.get("mul_id").ok_or(GraphError::MissingNode(0))?;
        let formula_id = *context
            .get("formula_id")
            .ok_or(GraphError::MissingNode(0))?;
        let coeff_id = *context.get("coeff_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        redirect_parents(&mut g, mul_id, formula_id);
        g.remove_node(coeff_id);
        g.remove_node(mul_id);
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -2.0,
        })
    }
}

/// `n * N_A` — recognise Avogadro number usage, replace with `molecule_count`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AvogadroConversion;

const AVOGADRO_LABELS: &[&str] = &["N_A", "6.022e23", "6.02e23", "avogadro"];

impl Transform for AvogadroConversion {
    fn id(&self) -> &str {
        "chemistry_avogadro"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if (node.kind == "variable" || node.kind == "constant")
                && AVOGADRO_LABELS.contains(&node.label.as_str())
            {
                for edge in graph.incoming(node.id) {
                    if graph
                        .get_node(edge.source)
                        .is_some_and(|p| p.kind == "operator" && p.label == "*")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("na_id".into(), node.id);
                        ctx.insert("mul_id".into(), edge.source);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let mul_id = *context.get("mul_id").ok_or(GraphError::MissingNode(0))?;
        let na_id = *context.get("na_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        let new_id = g.add_node("variable", "molecule_count", Attributes::new());
        // Redirect parents of mul to new node before removing mul.
        redirect_parents(&mut g, mul_id, new_id);
        // Remove all outgoing edges from mul (to na and other children).
        let out_edges: Vec<_> = g.outgoing(mul_id).iter().map(|e| e.id).collect();
        for eid in out_edges {
            g.remove_edge(eid);
        }
        // Now na and mul should be disconnected.
        g.remove_node(na_id);
        g.remove_node(mul_id);
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -3.0,
        })
    }
}

/// `A + B = C + D` — conservation of mass balanced equation pattern.
#[derive(Debug, Clone, Copy, Default)]
pub struct ConservationOfMass;

impl Transform for ConservationOfMass {
    fn id(&self) -> &str {
        "chemistry_conservation_mass"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    if graph
                        .get_node(l)
                        .is_some_and(|n| n.kind == "operator" && n.label == "+")
                        && graph
                            .get_node(r)
                            .is_some_and(|n| n.kind == "operator" && n.label == "+")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let eq_id = *context.get("eq_id").ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        if let Some(node) = g.get_node_mut(eq_id) {
            node.attributes
                .insert("recognized".into(), "conservation_mass".into());
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -1.5,
        })
    }
}

/// `n = m / M` — moles = mass / molar_mass recognition.
#[derive(Debug, Clone, Copy, Default)]
pub struct MolarMassEquation;

impl Transform for MolarMassEquation {
    fn id(&self) -> &str {
        "chemistry_molar_mass"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    if graph
                        .get_node(l)
                        .is_some_and(|n| n.kind == "variable" && n.label == "n")
                        && graph
                            .get_node(r)
                            .is_some_and(|n| n.kind == "operator" && n.label == "/")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        ctx.insert("lhs_id".into(), l);
                        ctx.insert("rhs_id".into(), r);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let node_id = context
            .get("lhs_id")
            .or_else(|| context.get("eq_id"))
            .copied()
            .ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        if let Some(node) = g.get_node_mut(node_id) {
            node.attributes
                .insert("recognized".into(), "molar_mass".into());
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -2.0,
        })
    }
}

/// `pH = -log[H+]` — pH definition recognition.
#[derive(Debug, Clone, Copy, Default)]
pub struct PHDefinition;

impl Transform for PHDefinition {
    fn id(&self) -> &str {
        "chemistry_ph_definition"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    let lhs_is_ph = graph
                        .get_node(l)
                        .is_some_and(|n| n.kind == "variable" && n.label == "pH");
                    if !lhs_is_ph {
                        continue;
                    }
                    let rhs_ok = graph.get_node(r).is_some_and(|n| {
                        (n.kind == "operator"
                            && matches!(n.label.as_str(), "neg" | "-" | "log" | "negate"))
                            || (n.kind == "variable" && n.label.to_lowercase().contains("log"))
                    });
                    if rhs_ok {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        ctx.insert("lhs_id".into(), l);
                        ctx.insert("rhs_id".into(), r);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let node_id = context
            .get("lhs_id")
            .or_else(|| context.get("eq_id"))
            .copied()
            .ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        if let Some(node) = g.get_node_mut(node_id) {
            node.attributes
                .insert("recognized".into(), "ph_definition".into());
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -2.0,
        })
    }
}

/// `ΔG = ΔH - T·ΔS` — Gibbs free energy recognition.
#[derive(Debug, Clone, Copy, Default)]
pub struct GibbsFreeEnergy;

const GIBBS_LHS_LABELS: &[&str] = &["delta_G", "G", "dG"];

impl Transform for GibbsFreeEnergy {
    fn id(&self) -> &str {
        "chemistry_gibbs"
    }
    fn family(&self) -> &str {
        "chemistry"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        for node in graph.nodes() {
            if node.kind == "operator" && node.label == "=" {
                let (lhs_id, rhs_id) = eq_operands(graph, node.id);
                if let (Some(l), Some(r)) = (lhs_id, rhs_id) {
                    if graph.get_node(l).is_some_and(|n| {
                        n.kind == "variable" && GIBBS_LHS_LABELS.contains(&n.label.as_str())
                    }) && graph
                        .get_node(r)
                        .is_some_and(|n| n.kind == "operator" && n.label == "-")
                    {
                        let mut ctx = MatchContext::new();
                        ctx.insert("eq_id".into(), node.id);
                        ctx.insert("lhs_id".into(), l);
                        ctx.insert("rhs_id".into(), r);
                        return vec![ctx];
                    }
                }
            }
        }
        vec![]
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let node_id = context
            .get("lhs_id")
            .or_else(|| context.get("eq_id"))
            .copied()
            .ok_or(GraphError::MissingNode(0))?;
        let mut g = graph.clone();
        if let Some(node) = g.get_node_mut(node_id) {
            node.attributes.insert("recognized".into(), "gibbs".into());
        }
        Ok(TransformApplication {
            graph: g,
            estimated_delta: -2.0,
        })
    }
}

// ── tests ─────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::Attributes;

    fn make_eq_graph(
        lhs_kind: &str,
        lhs_label: &str,
        rhs_kind: &str,
        rhs_label: &str,
    ) -> (Graph, NodeId, NodeId, NodeId) {
        let mut g = Graph::new();
        let eq = g.add_node("operator", "=", Attributes::new());
        let lhs = g.add_node(lhs_kind, lhs_label, Attributes::new());
        let rhs = g.add_node(rhs_kind, rhs_label, Attributes::new());
        g.add_edge(eq, lhs, "left_operand").unwrap();
        g.add_edge(eq, rhs, "right_operand").unwrap();
        (g, eq, lhs, rhs)
    }

    #[test]
    fn ideal_gas_matches_operator_eq_operator() {
        let (mut g, eq, lhs, rhs) = make_eq_graph("operator", "*", "operator", "*");
        // add children to lhs and rhs to make them real operators
        let _ = lhs;
        let _ = rhs;
        let _ = eq;
        // Just check match on the graph as-is (both children are operators)
        let matches = IdealGasLaw.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = IdealGasLaw.apply(&g, &matches[0]).unwrap();
        assert!(app.estimated_delta < 0.0);
        // Remove last two unused nodes warning suppression
        let _ = &mut g;
    }

    #[test]
    fn mass_balance_matches_var_eq_var() {
        let (g, _eq, _lhs, _rhs) = make_eq_graph("variable", "m1", "variable", "m2");
        let matches = MassBalance.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = MassBalance.apply(&g, &matches[0]).unwrap();
        // eq node becomes "True" constant
        let eq_id = matches[0]["eq_id"];
        assert_eq!(app.graph.get_node(eq_id).unwrap().label, "True");
    }

    #[test]
    fn stoich_coeff_one_removes_unit_coefficient() {
        let mut g = Graph::new();
        let mul = g.add_node("operator", "*", Attributes::new());
        let one = g.add_node("constant", "1", Attributes::new());
        let formula = g.add_node("variable", "H2O", Attributes::new());
        g.add_edge(mul, one, "left_operand").unwrap();
        g.add_edge(mul, formula, "right_operand").unwrap();
        let matches = StoichiometryCoefficients.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = StoichiometryCoefficients.apply(&g, &matches[0]).unwrap();
        assert!(!app.graph.contains_node(mul));
        assert!(!app.graph.contains_node(one));
        assert!(app.graph.contains_node(formula));
    }

    #[test]
    fn avogadro_matches_na_label() {
        let mut g = Graph::new();
        let mul = g.add_node("operator", "*", Attributes::new());
        let n = g.add_node("variable", "n", Attributes::new());
        let na = g.add_node("constant", "N_A", Attributes::new());
        g.add_edge(mul, n, "lhs").unwrap();
        g.add_edge(mul, na, "rhs").unwrap();
        let matches = AvogadroConversion.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = AvogadroConversion.apply(&g, &matches[0]).unwrap();
        // N_A node removed, molecule_count added
        assert!(!app.graph.contains_node(na));
        let labels: Vec<_> = app.graph.nodes().map(|n| n.label.as_str()).collect();
        assert!(labels.contains(&"molecule_count"));
    }

    #[test]
    fn gibbs_matches_delta_g_eq_minus() {
        let (g, _eq, _lhs, _rhs) = make_eq_graph("variable", "delta_G", "operator", "-");
        let matches = GibbsFreeEnergy.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = GibbsFreeEnergy.apply(&g, &matches[0]).unwrap();
        assert!(app.estimated_delta < 0.0);
    }

    #[test]
    fn molar_mass_matches_n_eq_div() {
        let (g, _eq, _lhs, _rhs) = make_eq_graph("variable", "n", "operator", "/");
        let matches = MolarMassEquation.match_graph(&g);
        assert_eq!(matches.len(), 1);
    }

    #[test]
    fn conservation_matches_plus_eq_plus() {
        let (g, _eq, _lhs, _rhs) = make_eq_graph("operator", "+", "operator", "+");
        let matches = ConservationOfMass.match_graph(&g);
        assert_eq!(matches.len(), 1);
    }

    #[test]
    fn ph_definition_matches_ph_eq_neg() {
        let (g, _eq, _lhs, _rhs) = make_eq_graph("variable", "pH", "operator", "neg");
        let matches = PHDefinition.match_graph(&g);
        assert_eq!(matches.len(), 1);
    }

    #[test]
    fn all_nine_have_correct_family() {
        let transforms: Vec<&dyn Transform> = vec![
            &IdealGasLaw,
            &ChemicalReactionStoichiometry,
            &MassBalance,
            &StoichiometryCoefficients,
            &AvogadroConversion,
            &ConservationOfMass,
            &MolarMassEquation,
            &PHDefinition,
            &GibbsFreeEnergy,
        ];
        for t in transforms {
            assert_eq!(t.family(), "chemistry", "{} has wrong family", t.id());
        }
    }
}
