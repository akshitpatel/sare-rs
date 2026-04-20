//! Extra algebra/arithmetic transforms beyond the three `X_Elimination` rules
//! in the parent module. Patterns ported from
//! `python/sare/transforms/__init__.py` and `transforms/transform_families.py`.

use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError, NodeId};

// ── Arithmetic constant folding ─────────────────────────────────────────────

/// `c1 + c2 → c3` — fold two numeric-constant operands into one.
#[derive(Debug, Clone, Copy, Default)]
pub struct AddConstants;

impl Transform for AddConstants {
    fn id(&self) -> &str {
        "add_constants_fold"
    }
    fn family(&self) -> &str {
        "arithmetic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_constant_folding_matches(graph, &["+", "add"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        fold_constants(graph, context, |a, b| a + b, -5.0)
    }
}

/// `c1 - c2 → c3`.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubConstants;

impl Transform for SubConstants {
    fn id(&self) -> &str {
        "sub_constants_fold"
    }
    fn family(&self) -> &str {
        "arithmetic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_constant_folding_matches(graph, &["-", "sub"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        fold_constants(graph, context, |a, b| a - b, -5.0)
    }
}

/// `c1 * c2 → c3`.
#[derive(Debug, Clone, Copy, Default)]
pub struct MulConstants;

impl Transform for MulConstants {
    fn id(&self) -> &str {
        "mul_constants_fold"
    }
    fn family(&self) -> &str {
        "arithmetic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_constant_folding_matches(graph, &["*", "mul"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        fold_constants(graph, context, |a, b| a * b, -5.0)
    }
}

/// `x - x → 0`. Both operands identical → operator collapses to constant 0.
#[derive(Debug, Clone, Copy, Default)]
pub struct SubSelf;

impl Transform for SubSelf {
    fn id(&self) -> &str {
        "sub_self_zero"
    }

    fn family(&self) -> &str {
        "algebra"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        identity_op_same_operands(graph, &["-", "sub", "subtract"])
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_operator_to_constant(graph, context, "0", -4.0)
    }
}

/// `x / x → 1` (skips x = 0, but we can't tell at the graph level — caller
/// enforces preconditions). Same shape as SubSelf but collapses to `1`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DivSelf;

impl Transform for DivSelf {
    fn id(&self) -> &str {
        "div_self_one"
    }

    fn family(&self) -> &str {
        "algebra"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        identity_op_same_operands(graph, &["/", "div", "divide"])
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_operator_to_constant(graph, context, "1", -4.0)
    }
}

// ── Constant folding helpers ────────────────────────────────────────────────

fn parse_const(label: &str) -> Option<f64> {
    label.parse::<f64>().ok()
}

/// Format a folded value back into a canonical label: strip trailing `.0`
/// so `2 + 3` folds to `5`, not `5.0`.
fn format_const(v: f64) -> String {
    if v.fract() == 0.0 && v.is_finite() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        format!("{v}")
    }
}

fn binary_constant_folding_matches(graph: &Graph, op_labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if node.kind != "operator" {
            continue;
        }
        if !op_labels.iter().any(|l| *l == node.label) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let (la, lb) = (children[0].target, children[1].target);
        let (Some(na), Some(nb)) = (graph.get_node(la), graph.get_node(lb)) else {
            continue;
        };
        if na.kind != "constant" || nb.kind != "constant" {
            continue;
        }
        if parse_const(&na.label).is_none() || parse_const(&nb.label).is_none() {
            continue;
        }
        // Preserve lhs/rhs so subtraction / division keep their ordering.
        let (lhs_id, rhs_id) = match (
            children[0].relationship.as_str(),
            children[1].relationship.as_str(),
        ) {
            ("lhs", _) => (la, lb),
            (_, "lhs") => (lb, la),
            _ => (la, lb),
        };
        let mut ctx = MatchContext::new();
        ctx.insert("op".into(), node.id);
        ctx.insert("lhs".into(), lhs_id);
        ctx.insert("rhs".into(), rhs_id);
        out.push(ctx);
    }
    out
}

fn fold_constants<F: Fn(f64, f64) -> f64>(
    graph: &Graph,
    context: &MatchContext,
    op: F,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let lhs_id = *context.get("lhs").ok_or(GraphError::MissingNode(0))?;
    let rhs_id = *context.get("rhs").ok_or(GraphError::MissingNode(0))?;

    let lhs = graph
        .get_node(lhs_id)
        .ok_or(GraphError::MissingNode(lhs_id))?
        .label
        .clone();
    let rhs = graph
        .get_node(rhs_id)
        .ok_or(GraphError::MissingNode(rhs_id))?
        .label
        .clone();
    let (Some(a), Some(b)) = (parse_const(&lhs), parse_const(&rhs)) else {
        return Err(GraphError::MissingNode(op_id));
    };
    let folded = op(a, b);
    if !folded.is_finite() {
        return Err(GraphError::MissingNode(op_id));
    }

    let mut next = graph.clone();

    // Drop the two operand edges and their now-orphan children.
    let out_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in out_ids {
        next.remove_edge(eid);
    }
    for child in [lhs_id, rhs_id] {
        if next.contains_node(child) && next.incoming(child).is_empty() {
            next.remove_node(child);
        }
    }

    // Repurpose the operator node as the folded constant.
    let op_node = next
        .get_node_mut(op_id)
        .ok_or(GraphError::MissingNode(op_id))?;
    op_node.kind = "constant".into();
    op_node.label = format_const(folded);
    op_node.attributes = Attributes::new();
    op_node.uncertainty = 0.0;

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

// ── Shared helpers ───────────────────────────────────────────────────────────

/// Match a binary operator whose two operand children are structurally
/// identical. "Structurally identical" means same node shape AND same
/// subtree under each — a shallow `(kind, label)` comparison incorrectly
/// matches e.g. `~A or ~B` as idempotent because both children have
/// `kind="operator", label="not"` at the top.
pub(super) fn identity_op_same_operands(graph: &Graph, op_labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if node.kind != "operator" {
            continue;
        }
        if !op_labels.iter().any(|l| *l == node.label) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let (a, b) = (children[0].target, children[1].target);
        if a == b {
            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), node.id);
            out.push(ctx);
            continue;
        }
        if subtrees_structurally_equal(graph, a, b) {
            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), node.id);
            out.push(ctx);
        }
    }
    out
}

/// Recursive structural equality: same `(kind, label)` **and** same set of
/// `(relationship, child-subtree)` pairs.
///
/// For **commutative binary operators** (`+`, `*`, `and`, `or` and their
/// Unicode aliases) the children are compared as an unordered pair, so
/// `x + y` and `y + x` match. For every other operator (including the
/// non-commutative `-` and `/`) the comparison stays order-sensitive
/// on edge relationships. Recursion descends with the same rule, so
/// `(x+y) - (y+x)` has `a == b` under commutativity and `SubSelf` fires.
pub(super) fn subtrees_structurally_equal(graph: &Graph, a: NodeId, b: NodeId) -> bool {
    if a == b {
        return true;
    }
    let (Some(na), Some(nb)) = (graph.get_node(a), graph.get_node(b)) else {
        return false;
    };
    if na.kind != nb.kind || na.label != nb.label {
        return false;
    }
    let ca = graph.outgoing(a);
    let cb = graph.outgoing(b);
    if ca.len() != cb.len() {
        return false;
    }

    // If this node is a commutative binary operator, accept a matching
    // across the two children in either order.
    if is_commutative_binary(na.kind.as_str(), na.label.as_str()) && ca.len() == 2 {
        let (a0, a1) = (ca[0].target, ca[1].target);
        let (b0, b1) = (cb[0].target, cb[1].target);
        let direct = subtrees_structurally_equal(graph, a0, b0)
            && subtrees_structurally_equal(graph, a1, b1);
        let swapped = subtrees_structurally_equal(graph, a0, b1)
            && subtrees_structurally_equal(graph, a1, b0);
        return direct || swapped;
    }

    let mut ka: Vec<(String, NodeId)> = ca
        .iter()
        .map(|e| (e.relationship.clone(), e.target))
        .collect();
    let mut kb: Vec<(String, NodeId)> = cb
        .iter()
        .map(|e| (e.relationship.clone(), e.target))
        .collect();
    ka.sort_by(|x, y| x.0.cmp(&y.0));
    kb.sort_by(|x, y| x.0.cmp(&y.0));
    for ((ra, ta), (rb, tb)) in ka.iter().zip(kb.iter()) {
        if ra != rb {
            return false;
        }
        if !subtrees_structurally_equal(graph, *ta, *tb) {
            return false;
        }
    }
    true
}

/// Commutativity table for binary operators. Kept narrow on purpose:
/// only ops whose mathematical semantics are symmetric. `-` and `/`
/// MUST NOT be listed here — `x - y` vs `y - x` are different values.
fn is_commutative_binary(kind: &str, label: &str) -> bool {
    if kind != "operator" {
        return false;
    }
    matches!(
        label,
        "+" | "add" | "*" | "mul" | "and" | "&" | "∧" | "&&" | "or" | "|" | "∨" | "||"
    )
}

/// Replace the operator node + its two children with a single constant node
/// (same id as the operator) holding `constant_label`.
pub(super) fn collapse_operator_to_constant(
    graph: &Graph,
    context: &MatchContext,
    constant_label: &str,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();

    let child_targets: Vec<NodeId> = next.outgoing(op_id).iter().map(|e| e.target).collect();
    let outgoing_edge_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in outgoing_edge_ids {
        next.remove_edge(eid);
    }
    for child in child_targets {
        if child != op_id && next.incoming(child).is_empty() {
            next.remove_node(child);
        }
    }

    let op_node = next
        .get_node_mut(op_id)
        .ok_or(GraphError::MissingNode(op_id))?;
    op_node.kind = "constant".into();
    op_node.label = constant_label.into();
    op_node.attributes = Attributes::new();
    op_node.uncertainty = 0.0;

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transforms::default_registry;

    fn binary_op(label: &str, left: (&str, &str), right: (&str, &str)) -> Graph {
        let mut g = Graph::new();
        let op = g.add_node("operator", label, Attributes::new());
        let l = g.add_node(left.0, left.1, Attributes::new());
        let r = g.add_node(right.0, right.1, Attributes::new());
        g.add_edge(op, l, "lhs").unwrap();
        g.add_edge(op, r, "rhs").unwrap();
        g
    }

    #[test]
    fn sub_self_collapses_to_zero() {
        let g = binary_op("-", ("variable", "x"), ("variable", "x"));
        let ctxs = SubSelf.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = SubSelf.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.kind, "constant");
        assert_eq!(only.label, "0");
    }

    #[test]
    fn div_self_collapses_to_one() {
        let g = binary_op("/", ("variable", "y"), ("variable", "y"));
        let ctxs = DivSelf.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DivSelf.apply(&g, &ctxs[0]).unwrap();
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.kind, "constant");
        assert_eq!(only.label, "1");
    }

    #[test]
    fn sub_self_does_not_match_different_operands() {
        let g = binary_op("-", ("variable", "x"), ("variable", "y"));
        assert!(SubSelf.match_graph(&g).is_empty());
    }

    #[test]
    fn default_registry_now_includes_new_algebra_transforms() {
        let reg = default_registry();
        let ids: Vec<String> = reg.descriptors().into_iter().map(|d| d.id).collect();
        assert!(ids.iter().any(|s| s == "sub_self_zero"));
        assert!(ids.iter().any(|s| s == "div_self_one"));
    }

    #[test]
    fn add_constants_folds_to_integer_label() {
        let g = binary_op("+", ("constant", "2"), ("constant", "3"));
        let ctxs = AddConstants.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = AddConstants.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        assert_eq!(app.graph.nodes().next().unwrap().label, "5");
    }

    #[test]
    fn sub_constants_respects_operand_order() {
        let g = binary_op("-", ("constant", "10"), ("constant", "4"));
        let app = SubConstants
            .apply(&g, &SubConstants.match_graph(&g)[0])
            .unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "6");
    }

    #[test]
    fn mul_constants_folds_cleanly() {
        let g = binary_op("*", ("constant", "3"), ("constant", "4"));
        let app = MulConstants
            .apply(&g, &MulConstants.match_graph(&g)[0])
            .unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "12");
    }

    #[test]
    fn constant_folding_ignores_non_numeric() {
        let g = binary_op("+", ("constant", "true"), ("constant", "false"));
        assert!(AddConstants.match_graph(&g).is_empty());
    }

    #[test]
    fn constant_folding_ignores_variables() {
        let g = binary_op("+", ("variable", "x"), ("constant", "1"));
        assert!(AddConstants.match_graph(&g).is_empty());
    }

    #[test]
    fn subtrees_structurally_equal_catches_different_children() {
        // Build `~A` and `~B` — both `not` on a variable, but different labels.
        let mut g = Graph::new();
        let not_a = g.add_node("operator", "not", Attributes::new());
        let a = g.add_node("variable", "A", Attributes::new());
        g.add_edge(not_a, a, "operand").unwrap();
        let not_b = g.add_node("operator", "not", Attributes::new());
        let b = g.add_node("variable", "B", Attributes::new());
        g.add_edge(not_b, b, "operand").unwrap();
        // Different subtrees.
        assert!(!subtrees_structurally_equal(&g, not_a, not_b));
    }

    #[test]
    fn sub_self_fires_across_commutative_subtraction() {
        // (x + y) - (y + x)  — operands differ in order but `+` is
        // commutative, so SubSelf must match and collapse to 0.
        let mut g = Graph::new();
        let sub = g.add_node("operator", "-", Attributes::new());
        let add_l = g.add_node("operator", "+", Attributes::new());
        let x1 = g.add_node("variable", "x", Attributes::new());
        let y1 = g.add_node("variable", "y", Attributes::new());
        g.add_edge(add_l, x1, "lhs").unwrap();
        g.add_edge(add_l, y1, "rhs").unwrap();
        let add_r = g.add_node("operator", "+", Attributes::new());
        let y2 = g.add_node("variable", "y", Attributes::new());
        let x2 = g.add_node("variable", "x", Attributes::new());
        g.add_edge(add_r, y2, "lhs").unwrap();
        g.add_edge(add_r, x2, "rhs").unwrap();
        g.add_edge(sub, add_l, "lhs").unwrap();
        g.add_edge(sub, add_r, "rhs").unwrap();

        let ctxs = SubSelf.match_graph(&g);
        assert_eq!(ctxs.len(), 1, "SubSelf must match (x+y)-(y+x)");
        let app = SubSelf.apply(&g, &ctxs[0]).unwrap();
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.kind, "constant");
        assert_eq!(only.label, "0");
    }

    #[test]
    fn sub_self_still_rejects_truly_different_operands() {
        // (x + y) - (x + z) must NOT collapse — different variables.
        let mut g = Graph::new();
        let sub = g.add_node("operator", "-", Attributes::new());
        let add_l = g.add_node("operator", "+", Attributes::new());
        let x1 = g.add_node("variable", "x", Attributes::new());
        let y = g.add_node("variable", "y", Attributes::new());
        g.add_edge(add_l, x1, "lhs").unwrap();
        g.add_edge(add_l, y, "rhs").unwrap();
        let add_r = g.add_node("operator", "+", Attributes::new());
        let x2 = g.add_node("variable", "x", Attributes::new());
        let z = g.add_node("variable", "z", Attributes::new());
        g.add_edge(add_r, x2, "lhs").unwrap();
        g.add_edge(add_r, z, "rhs").unwrap();
        g.add_edge(sub, add_l, "lhs").unwrap();
        g.add_edge(sub, add_r, "rhs").unwrap();
        assert!(SubSelf.match_graph(&g).is_empty());
    }

    #[test]
    fn subtraction_itself_is_not_treated_commutatively() {
        // `x - y` and `y - x` must still be different — otherwise
        // SubSelf would wrongly fire on e.g. `(x-y) - (y-x)`.
        let mut g = Graph::new();
        let sub_l = g.add_node("operator", "-", Attributes::new());
        let x1 = g.add_node("variable", "x", Attributes::new());
        let y1 = g.add_node("variable", "y", Attributes::new());
        g.add_edge(sub_l, x1, "lhs").unwrap();
        g.add_edge(sub_l, y1, "rhs").unwrap();
        let sub_r = g.add_node("operator", "-", Attributes::new());
        let y2 = g.add_node("variable", "y", Attributes::new());
        let x2 = g.add_node("variable", "x", Attributes::new());
        g.add_edge(sub_r, y2, "lhs").unwrap();
        g.add_edge(sub_r, x2, "rhs").unwrap();
        assert!(!subtrees_structurally_equal(&g, sub_l, sub_r));
    }

    #[test]
    fn subtrees_structurally_equal_matches_same_shape() {
        let mut g = Graph::new();
        let not_a1 = g.add_node("operator", "not", Attributes::new());
        let a1 = g.add_node("variable", "A", Attributes::new());
        g.add_edge(not_a1, a1, "operand").unwrap();
        let not_a2 = g.add_node("operator", "not", Attributes::new());
        let a2 = g.add_node("variable", "A", Attributes::new());
        g.add_edge(not_a2, a2, "operand").unwrap();
        assert!(subtrees_structurally_equal(&g, not_a1, not_a2));
    }
}
