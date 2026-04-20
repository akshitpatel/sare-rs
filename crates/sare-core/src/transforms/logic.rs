//! Propositional-logic transforms. Ported from
//! `python/sare/transforms/logic_transforms.py`.
//!
//! Graph encoding conventions:
//! - `not` is an `operator` node with label `"not"` / `"~"` / `"¬"` and a
//!   single outgoing edge to its operand.
//! - `and` / `or` are operators with two operands.
//! - boolean constants are `constant` nodes with labels `"true"` / `"false"`.

use super::algebra::{collapse_operator_to_constant, identity_op_same_operands};
use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError, NodeId};

const NOT_LABELS: &[&str] = &["not", "~", "¬"];
const AND_LABELS: &[&str] = &["and", "&", "∧", "&&"];
const OR_LABELS: &[&str] = &["or", "|", "∨", "||"];

fn is_op(graph: &Graph, id: NodeId, labels: &[&str]) -> bool {
    graph
        .get_node(id)
        .map(|n| n.kind == "operator" && labels.iter().any(|l| *l == n.label))
        .unwrap_or(false)
}

fn is_constant(graph: &Graph, id: NodeId, label: &str) -> bool {
    graph
        .get_node(id)
        .map(|n| n.kind == "constant" && n.label == label)
        .unwrap_or(false)
}

/// `not not x → x` — remove two nested `not` operators.
#[derive(Debug, Clone, Copy, Default)]
pub struct DoubleNegation;

impl Transform for DoubleNegation {
    fn id(&self) -> &str {
        "double_negation"
    }

    fn family(&self) -> &str {
        "logic"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut out = Vec::new();
        for node in graph.nodes() {
            if !(node.kind == "operator" && NOT_LABELS.iter().any(|l| *l == node.label)) {
                continue;
            }
            // outer `not` must have exactly one child that is also `not`
            let children = graph.outgoing(node.id);
            if children.len() != 1 {
                continue;
            }
            let inner_id = children[0].target;
            if !is_op(graph, inner_id, NOT_LABELS) {
                continue;
            }
            let inner_children = graph.outgoing(inner_id);
            if inner_children.len() != 1 {
                continue;
            }
            let mut ctx = MatchContext::new();
            ctx.insert("outer".into(), node.id);
            ctx.insert("inner".into(), inner_id);
            ctx.insert("target".into(), inner_children[0].target);
            out.push(ctx);
        }
        out
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let outer = *context.get("outer").ok_or(GraphError::MissingNode(0))?;
        let inner = *context.get("inner").ok_or(GraphError::MissingNode(0))?;
        let target = *context.get("target").ok_or(GraphError::MissingNode(0))?;

        let mut next = graph.clone();

        // Redirect outer's incoming edges to the target, then delete outer & inner.
        let incoming: Vec<_> = next
            .incoming(outer)
            .iter()
            .map(|e| (e.id, e.source, e.relationship.clone()))
            .collect();
        for (eid, src, rel) in incoming {
            next.remove_edge(eid);
            next.add_edge(src, target, rel)?;
        }

        // Drop outer's outgoing (to inner) and inner's outgoing (to target).
        let outer_out: Vec<_> = next.outgoing(outer).iter().map(|e| e.id).collect();
        for eid in outer_out {
            next.remove_edge(eid);
        }
        let inner_out: Vec<_> = next.outgoing(inner).iter().map(|e| e.id).collect();
        for eid in inner_out {
            next.remove_edge(eid);
        }

        next.remove_node(outer);
        next.remove_node(inner);

        Ok(TransformApplication {
            graph: next,
            estimated_delta: -5.0,
        })
    }
}

/// `x ∧ x → x` — idempotent AND.
#[derive(Debug, Clone, Copy, Default)]
pub struct AndSelf;

impl Transform for AndSelf {
    fn id(&self) -> &str {
        "and_self_idempotent"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        identity_op_same_operands(graph, AND_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_binary_to_child(graph, context, -3.0)
    }
}

/// `x ∨ x → x` — idempotent OR.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrSelf;

impl Transform for OrSelf {
    fn id(&self) -> &str {
        "or_self_idempotent"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        identity_op_same_operands(graph, OR_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_binary_to_child(graph, context, -3.0)
    }
}

/// `x ∧ true → x`.
#[derive(Debug, Clone, Copy, Default)]
pub struct AndTrue;

impl Transform for AndTrue {
    fn id(&self) -> &str {
        "and_true_identity"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_with_constant(graph, AND_LABELS, "true")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_binary_to_other(graph, context, -3.0)
    }
}

/// `x ∨ false → x`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrFalse;

impl Transform for OrFalse {
    fn id(&self) -> &str {
        "or_false_identity"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_with_constant(graph, OR_LABELS, "false")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_binary_to_other(graph, context, -3.0)
    }
}

/// `x ∧ false → false` — annihilation.
#[derive(Debug, Clone, Copy, Default)]
pub struct AndFalse;

impl Transform for AndFalse {
    fn id(&self) -> &str {
        "and_false_annihilation"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_with_constant(graph, AND_LABELS, "false")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_operator_to_constant(graph, context, "false", -3.0)
    }
}

/// `~(A ∧ B) → ~A ∨ ~B` — De Morgan over AND.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeMorganAnd;

impl Transform for DeMorganAnd {
    fn id(&self) -> &str {
        "de_morgan_and"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        de_morgan_matches(graph, AND_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        apply_de_morgan(graph, context, "or", 2.0)
    }
}

/// `~(A ∨ B) → ~A ∧ ~B` — De Morgan over OR.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeMorganOr;

impl Transform for DeMorganOr {
    fn id(&self) -> &str {
        "de_morgan_or"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        de_morgan_matches(graph, OR_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        apply_de_morgan(graph, context, "and", 2.0)
    }
}

fn de_morgan_matches(graph: &Graph, inner_op_labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        // outer `not`
        if !(node.kind == "operator" && NOT_LABELS.iter().any(|l| *l == node.label)) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 1 {
            continue;
        }
        let inner_id = children[0].target;
        if !is_op(graph, inner_id, inner_op_labels) {
            continue;
        }
        let inner_children = graph.outgoing(inner_id);
        if inner_children.len() != 2 {
            continue;
        }
        let lhs_id = inner_children
            .iter()
            .find(|e| e.relationship == "lhs")
            .map(|e| e.target)
            .unwrap_or(inner_children[0].target);
        let rhs_id = inner_children
            .iter()
            .find(|e| e.relationship == "rhs")
            .map(|e| e.target)
            .unwrap_or(inner_children[1].target);
        let mut ctx = MatchContext::new();
        ctx.insert("outer_not".into(), node.id);
        ctx.insert("inner_op".into(), inner_id);
        ctx.insert("lhs".into(), lhs_id);
        ctx.insert("rhs".into(), rhs_id);
        out.push(ctx);
    }
    out
}

fn apply_de_morgan(
    graph: &Graph,
    context: &MatchContext,
    dual_op_label: &str,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let outer = *context.get("outer_not").ok_or(GraphError::MissingNode(0))?;
    let inner = *context.get("inner_op").ok_or(GraphError::MissingNode(0))?;
    let lhs = *context.get("lhs").ok_or(GraphError::MissingNode(0))?;
    let rhs = *context.get("rhs").ok_or(GraphError::MissingNode(0))?;

    let mut next = graph.clone();

    // Detach outer and inner from their existing neighbours.
    let outer_incoming: Vec<_> = next
        .incoming(outer)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, _, _) in &outer_incoming {
        next.remove_edge(*eid);
    }
    let outer_out: Vec<_> = next.outgoing(outer).iter().map(|e| e.id).collect();
    for eid in outer_out {
        next.remove_edge(eid);
    }
    let inner_out: Vec<_> = next.outgoing(inner).iter().map(|e| e.id).collect();
    for eid in inner_out {
        next.remove_edge(eid);
    }

    // Repurpose `outer` as the new dual operator (and↔or).
    {
        let n = next
            .get_node_mut(outer)
            .ok_or(GraphError::MissingNode(outer))?;
        n.kind = "operator".into();
        n.label = dual_op_label.into();
        n.attributes = Attributes::new();
    }
    // Repurpose `inner` as the left `not`.
    {
        let n = next
            .get_node_mut(inner)
            .ok_or(GraphError::MissingNode(inner))?;
        n.kind = "operator".into();
        n.label = "not".into();
        n.attributes = Attributes::new();
    }

    // Create a right `not` node.
    let right_not = next.add_node("operator", "not", Attributes::new());

    // Rebuild: outer_dual --lhs--> inner(not) --operand--> lhs
    //          outer_dual --rhs--> right_not --operand--> rhs
    next.add_edge(outer, inner, "lhs")?;
    next.add_edge(inner, lhs, "operand")?;
    next.add_edge(outer, right_not, "rhs")?;
    next.add_edge(right_not, rhs, "operand")?;

    // Re-attach outer's former parents.
    for (_, src, rel) in outer_incoming {
        if src != outer && next.contains_node(src) {
            next.add_edge(src, outer, rel)?;
        }
    }

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

/// `x ∨ true → true`.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrTrue;

impl Transform for OrTrue {
    fn id(&self) -> &str {
        "or_true_annihilation"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        binary_with_constant(graph, OR_LABELS, "true")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_operator_to_constant(graph, context, "true", -3.0)
    }
}

/// `x ∨ ¬x → true` — excluded middle.
#[derive(Debug, Clone, Copy, Default)]
pub struct OrComplement;

impl Transform for OrComplement {
    fn id(&self) -> &str {
        "or_complement"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        complement_matches(graph, OR_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_complement_to_constant(graph, context, "true", -6.0)
    }
}

/// `x ∧ ¬x → false` — contradiction.
#[derive(Debug, Clone, Copy, Default)]
pub struct AndComplement;

impl Transform for AndComplement {
    fn id(&self) -> &str {
        "and_complement"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        complement_matches(graph, AND_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_complement_to_constant(graph, context, "false", -6.0)
    }
}

/// `¬true → false`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NotTrue;

impl Transform for NotTrue {
    fn id(&self) -> &str {
        "not_true"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        not_constant_matches(graph, "true")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        replace_not_with_constant(graph, context, "false", -3.0)
    }
}

/// `¬false → true`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NotFalse;

impl Transform for NotFalse {
    fn id(&self) -> &str {
        "not_false"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        not_constant_matches(graph, "false")
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        replace_not_with_constant(graph, context, "true", -3.0)
    }
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Find binary operators whose two children are identical. Same shape as
/// the algebra helper — reused here.
fn binary_with_constant(
    graph: &Graph,
    op_labels: &[&str],
    constant_label: &str,
) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if !(node.kind == "operator" && op_labels.iter().any(|l| *l == node.label)) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let (a, b) = (children[0].target, children[1].target);
        let a_is_const = is_constant(graph, a, constant_label);
        let b_is_const = is_constant(graph, b, constant_label);
        if !(a_is_const || b_is_const) {
            continue;
        }
        let (const_id, other_id) = if a_is_const { (a, b) } else { (b, a) };
        let mut ctx = MatchContext::new();
        ctx.insert("op".into(), node.id);
        ctx.insert("constant".into(), const_id);
        ctx.insert("other".into(), other_id);
        out.push(ctx);
    }
    out
}

/// Collapse a binary operator down to one of its children (used by idempotent
/// rules where both children are equal — we pick the first).
fn collapse_binary_to_child(
    graph: &Graph,
    context: &MatchContext,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();
    let children: Vec<NodeId> = next.outgoing(op_id).iter().map(|e| e.target).collect();
    if children.is_empty() {
        return Err(GraphError::MissingNode(op_id));
    }
    let keep = children[0];

    // Redirect incoming to keep.
    let incoming: Vec<_> = next
        .incoming(op_id)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, src, rel) in incoming {
        next.remove_edge(eid);
        if src != op_id && next.contains_node(src) {
            next.add_edge(src, keep, rel)?;
        }
    }
    // Drop op's outgoing edges.
    let out_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in out_ids {
        next.remove_edge(eid);
    }
    // Drop any duplicate children besides `keep`.
    for c in children.iter().skip(1) {
        if *c != keep && next.contains_node(*c) && next.incoming(*c).is_empty() {
            next.remove_node(*c);
        }
    }
    next.remove_node(op_id);

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

/// Collapse to the `other` (non-constant) operand.
fn collapse_binary_to_other(
    graph: &Graph,
    context: &MatchContext,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let other_id = *context.get("other").ok_or(GraphError::MissingNode(0))?;
    let const_id = *context.get("constant").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();

    let incoming: Vec<_> = next
        .incoming(op_id)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, src, rel) in incoming {
        next.remove_edge(eid);
        if src != op_id && next.contains_node(src) {
            next.add_edge(src, other_id, rel)?;
        }
    }
    let out_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in out_ids {
        next.remove_edge(eid);
    }
    if next.contains_node(const_id) && next.incoming(const_id).is_empty() {
        next.remove_node(const_id);
    }
    next.remove_node(op_id);
    // Avoid orphan attributes.
    let _ = Attributes::new();

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

/// Match OR/AND node where one child is `not(x)` and the other is a variable with the same label.
/// Context keys: "op" (the binary node), "not_node" (the NOT operator), "plain" (the bare variable),
/// "inner" (the variable inside NOT — same label as plain, different node).
fn complement_matches(graph: &Graph, op_labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if !(node.kind == "operator" && op_labels.iter().any(|l| *l == node.label)) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let (a, b) = (children[0].target, children[1].target);
        for (plain, negated) in [(a, b), (b, a)] {
            if !is_op(graph, negated, NOT_LABELS) {
                continue;
            }
            let not_children = graph.outgoing(negated);
            if not_children.len() != 1 {
                continue;
            }
            let inner = not_children[0].target;
            let plain_label = graph
                .get_node(plain)
                .map(|n| n.label.clone())
                .unwrap_or_default();
            let inner_label = graph
                .get_node(inner)
                .map(|n| n.label.clone())
                .unwrap_or_default();
            if plain_label == inner_label && !plain_label.is_empty() {
                let mut ctx = MatchContext::new();
                ctx.insert("op".into(), node.id);
                ctx.insert("not_node".into(), negated);
                ctx.insert("plain".into(), plain);
                ctx.insert("inner".into(), inner);
                out.push(ctx);
                break;
            }
        }
    }
    out
}

/// Collapse `x OP not(x)` to a boolean constant, cleaning up all three sub-nodes.
fn collapse_complement_to_constant(
    graph: &Graph,
    context: &MatchContext,
    constant_label: &str,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let not_id = *context.get("not_node").ok_or(GraphError::MissingNode(0))?;
    let plain_id = *context.get("plain").ok_or(GraphError::MissingNode(0))?;
    let inner_id = *context.get("inner").ok_or(GraphError::MissingNode(0))?;

    let mut next = graph.clone();

    // Sever op's two outgoing edges (to not_node and plain).
    let op_out: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in op_out {
        next.remove_edge(eid);
    }
    // Sever not_node's outgoing edge (to inner).
    let not_out: Vec<_> = next.outgoing(not_id).iter().map(|e| e.id).collect();
    for eid in not_out {
        next.remove_edge(eid);
    }

    // Delete the three child nodes (they are now orphaned).
    for &nid in &[not_id, plain_id, inner_id] {
        if nid != op_id && next.contains_node(nid) && next.incoming(nid).is_empty() {
            next.remove_node(nid);
        }
    }

    // Repurpose op as the boolean constant.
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

/// Match `not(c)` where `c` is a boolean constant with the given label.
/// Context keys: "op" (the NOT node), "constant" (the constant child).
fn not_constant_matches(graph: &Graph, inner_label: &str) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if !(node.kind == "operator" && NOT_LABELS.iter().any(|l| *l == node.label)) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 1 {
            continue;
        }
        if is_constant(graph, children[0].target, inner_label) {
            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), node.id);
            ctx.insert("constant".into(), children[0].target);
            out.push(ctx);
        }
    }
    out
}

/// Replace `not(c)` with a new constant node (opposite of `c`).
fn replace_not_with_constant(
    graph: &Graph,
    context: &MatchContext,
    new_label: &str,
    estimated_delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let const_id = *context.get("constant").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();

    // Redirect incoming edges of the NOT node to a new constant node.
    let incoming: Vec<_> = next
        .incoming(op_id)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    let new_const = next.add_node("constant", new_label, Attributes::new());
    for (eid, src, rel) in incoming {
        next.remove_edge(eid);
        if src != op_id {
            next.add_edge(src, new_const, rel)?;
        }
    }
    // Remove NOT's outgoing edge to the constant child.
    let out_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    for eid in out_ids {
        next.remove_edge(eid);
    }
    if next.contains_node(const_id) && next.incoming(const_id).is_empty() {
        next.remove_node(const_id);
    }
    next.remove_node(op_id);

    Ok(TransformApplication {
        graph: next,
        estimated_delta,
    })
}

/// `(¬A) ∨ (¬B) → ¬(A ∧ B)` — inverse of De Morgan over AND. Length-
/// increasing by one edge, but the RESULT is shorter in `not` count
/// which lets `AndComplement` fire on e.g. `(A ∧ B) ∧ (¬A ∨ ¬B)`.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeMorganAndInverse;

impl Transform for DeMorganAndInverse {
    fn id(&self) -> &str {
        "de_morgan_and_inverse"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        inverse_de_morgan_matches(graph, OR_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        apply_inverse_de_morgan(graph, context, "and")
    }
}

/// `(¬A) ∧ (¬B) → ¬(A ∨ B)` — inverse of De Morgan over OR.
#[derive(Debug, Clone, Copy, Default)]
pub struct DeMorganOrInverse;

impl Transform for DeMorganOrInverse {
    fn id(&self) -> &str {
        "de_morgan_or_inverse"
    }
    fn family(&self) -> &str {
        "logic"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        inverse_de_morgan_matches(graph, AND_LABELS)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        apply_inverse_de_morgan(graph, context, "or")
    }
}

/// Match `(not X) OP (not Y)` where OP is the supplied outer label set.
/// Context keys: `outer_op`, `left_not`, `right_not`, `lhs` (= X), `rhs` (= Y).
fn inverse_de_morgan_matches(graph: &Graph, outer_op_labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if !(node.kind == "operator" && outer_op_labels.iter().any(|l| *l == node.label)) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let (a, b) = (children[0].target, children[1].target);
        if !is_op(graph, a, NOT_LABELS) || !is_op(graph, b, NOT_LABELS) {
            continue;
        }
        let a_inner = graph.outgoing(a);
        let b_inner = graph.outgoing(b);
        if a_inner.len() != 1 || b_inner.len() != 1 {
            continue;
        }
        // Preserve lhs/rhs semantics on the outer op.
        let (lhs_not, rhs_not) = match (
            children[0].relationship.as_str(),
            children[1].relationship.as_str(),
        ) {
            ("lhs", _) => (a, b),
            (_, "lhs") => (b, a),
            _ => (a, b),
        };
        let lhs_inner = graph.outgoing(lhs_not)[0].target;
        let rhs_inner = graph.outgoing(rhs_not)[0].target;
        let mut ctx = MatchContext::new();
        ctx.insert("outer_op".into(), node.id);
        ctx.insert("left_not".into(), lhs_not);
        ctx.insert("right_not".into(), rhs_not);
        ctx.insert("lhs".into(), lhs_inner);
        ctx.insert("rhs".into(), rhs_inner);
        out.push(ctx);
    }
    out
}

/// Rewire so the subtree becomes `not → inner_op(lhs, rhs)`.
/// We REUSE existing node ids where possible:
///   - the outer op becomes the new `not`;
///   - one of the inner `not`s becomes the new inner binary op;
///   - the other `not` is deleted;
///   - `lhs` and `rhs` are reattached to the new inner op.
fn apply_inverse_de_morgan(
    graph: &Graph,
    context: &MatchContext,
    inner_op_label: &str,
) -> Result<TransformApplication, GraphError> {
    let outer = *context.get("outer_op").ok_or(GraphError::MissingNode(0))?;
    let left_not = *context.get("left_not").ok_or(GraphError::MissingNode(0))?;
    let right_not = *context.get("right_not").ok_or(GraphError::MissingNode(0))?;
    let lhs = *context.get("lhs").ok_or(GraphError::MissingNode(0))?;
    let rhs = *context.get("rhs").ok_or(GraphError::MissingNode(0))?;

    let mut next = graph.clone();

    // Detach outer from its parents (we will reattach after rename).
    let outer_incoming: Vec<_> = next
        .incoming(outer)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, _, _) in &outer_incoming {
        next.remove_edge(*eid);
    }

    // Drop the outer op's two outgoing edges and the two `not`s' outgoing
    // edges. Do NOT delete lhs/rhs — they are reused.
    for eid in next
        .outgoing(outer)
        .iter()
        .map(|e| e.id)
        .collect::<Vec<_>>()
    {
        next.remove_edge(eid);
    }
    for eid in next
        .outgoing(left_not)
        .iter()
        .map(|e| e.id)
        .collect::<Vec<_>>()
    {
        next.remove_edge(eid);
    }
    for eid in next
        .outgoing(right_not)
        .iter()
        .map(|e| e.id)
        .collect::<Vec<_>>()
    {
        next.remove_edge(eid);
    }

    // Delete the right `not` — we'll reuse the left one as the new inner op.
    if next.contains_node(right_not) {
        next.remove_node(right_not);
    }

    // Repurpose outer → `not`, left_not → inner binary op.
    {
        let n = next
            .get_node_mut(outer)
            .ok_or(GraphError::MissingNode(outer))?;
        n.kind = "operator".into();
        n.label = "not".into();
        n.attributes = Attributes::new();
    }
    {
        let n = next
            .get_node_mut(left_not)
            .ok_or(GraphError::MissingNode(left_not))?;
        n.kind = "operator".into();
        n.label = inner_op_label.into();
        n.attributes = Attributes::new();
    }

    // Build the new structure: outer(not) → left_not(inner_op) → [lhs, rhs]
    next.add_edge(outer, left_not, "operand")?;
    next.add_edge(left_not, lhs, "lhs")?;
    next.add_edge(left_not, rhs, "rhs")?;

    // Reattach outer to its former parents.
    for (_, src, rel) in outer_incoming {
        if src != outer && next.contains_node(src) {
            next.add_edge(src, outer, rel)?;
        }
    }

    // Positive estimated_delta: adds a `not` plus an edge. Beam search
    // will only pick this when a *subsequent* collapse (AndComplement,
    // DoubleNegation, etc.) produces net energy reduction.
    Ok(TransformApplication {
        graph: next,
        estimated_delta: 1.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn not_of(inner_kind: &str, inner_label: &str) -> Graph {
        let mut g = Graph::new();
        let n = g.add_node("operator", "not", Attributes::new());
        let x = g.add_node(inner_kind, inner_label, Attributes::new());
        g.add_edge(n, x, "operand").unwrap();
        g
    }

    fn double_not(inner_kind: &str, inner_label: &str) -> Graph {
        let mut g = Graph::new();
        let outer = g.add_node("operator", "not", Attributes::new());
        let inner = g.add_node("operator", "not", Attributes::new());
        let x = g.add_node(inner_kind, inner_label, Attributes::new());
        g.add_edge(outer, inner, "operand").unwrap();
        g.add_edge(inner, x, "operand").unwrap();
        g
    }

    fn binary(op: &str, left: (&str, &str), right: (&str, &str)) -> Graph {
        let mut g = Graph::new();
        let n = g.add_node("operator", op, Attributes::new());
        let a = g.add_node(left.0, left.1, Attributes::new());
        let b = g.add_node(right.0, right.1, Attributes::new());
        g.add_edge(n, a, "lhs").unwrap();
        g.add_edge(n, b, "rhs").unwrap();
        g
    }

    #[test]
    fn double_negation_matches_and_strips_pair() {
        let g = double_not("variable", "A");
        let ctxs = DoubleNegation.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DoubleNegation.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.label, "A");
    }

    #[test]
    fn double_negation_does_not_match_single_not() {
        let g = not_of("variable", "A");
        assert!(DoubleNegation.match_graph(&g).is_empty());
    }

    #[test]
    fn and_self_collapses_duplicate_operands() {
        let g = binary("and", ("variable", "A"), ("variable", "A"));
        let ctxs = AndSelf.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = AndSelf.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
    }

    #[test]
    fn or_self_collapses_duplicate_operands() {
        let g = binary("or", ("variable", "B"), ("variable", "B"));
        assert_eq!(OrSelf.match_graph(&g).len(), 1);
    }

    #[test]
    fn and_true_collapses_to_other() {
        let g = binary("and", ("variable", "A"), ("constant", "true"));
        let ctxs = AndTrue.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = AndTrue.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.label, "A");
    }

    #[test]
    fn and_false_collapses_to_false() {
        let g = binary("and", ("variable", "A"), ("constant", "false"));
        let ctxs = AndFalse.match_graph(&g);
        let app = AndFalse.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.label, "false");
    }

    #[test]
    fn or_false_collapses_to_other() {
        let g = binary("or", ("variable", "x"), ("constant", "false"));
        let app = OrFalse.apply(&g, &OrFalse.match_graph(&g)[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        assert_eq!(app.graph.nodes().next().unwrap().label, "x");
    }

    #[test]
    fn or_true_collapses_to_true() {
        let g = binary("or", ("variable", "x"), ("constant", "true"));
        let app = OrTrue.apply(&g, &OrTrue.match_graph(&g)[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "true");
    }

    /// Build `~(A ∧ B)` rooted in an outer `not`.
    fn not_of_binary(op: &str, lhs_label: &str, rhs_label: &str) -> Graph {
        let mut g = Graph::new();
        let outer = g.add_node("operator", "not", Attributes::new());
        let inner = g.add_node("operator", op, Attributes::new());
        let l = g.add_node("variable", lhs_label, Attributes::new());
        let r = g.add_node("variable", rhs_label, Attributes::new());
        g.add_edge(outer, inner, "operand").unwrap();
        g.add_edge(inner, l, "lhs").unwrap();
        g.add_edge(inner, r, "rhs").unwrap();
        g
    }

    #[test]
    fn de_morgan_and_rewrites_not_and_to_or_of_nots() {
        let g = not_of_binary("and", "A", "B");
        let ctxs = DeMorganAnd.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DeMorganAnd.apply(&g, &ctxs[0]).unwrap();
        // outer becomes `or`, two `not` operators each over a variable
        assert_eq!(app.graph.node_count(), 5);
        let labels: Vec<_> = app.graph.nodes().map(|n| n.label.clone()).collect();
        assert!(labels.iter().filter(|l| *l == "or").count() == 1);
        assert!(labels.iter().filter(|l| *l == "not").count() == 2);
        assert!(labels.iter().filter(|l| *l == "A").count() == 1);
        assert!(labels.iter().filter(|l| *l == "B").count() == 1);
    }

    #[test]
    fn de_morgan_or_rewrites_not_or_to_and_of_nots() {
        let g = not_of_binary("or", "X", "Y");
        let ctxs = DeMorganOr.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DeMorganOr.apply(&g, &ctxs[0]).unwrap();
        let labels: Vec<_> = app.graph.nodes().map(|n| n.label.clone()).collect();
        assert!(labels.contains(&"and".to_string()));
        assert_eq!(labels.iter().filter(|l| *l == "not").count(), 2);
    }

    #[test]
    fn de_morgan_does_not_match_bare_not() {
        let g = not_of("variable", "A");
        assert!(DeMorganAnd.match_graph(&g).is_empty());
        assert!(DeMorganOr.match_graph(&g).is_empty());
    }

    /// Build `x OR not(x)` — excluded middle.
    fn or_complement_graph(var_label: &str) -> Graph {
        let mut g = Graph::new();
        let or = g.add_node("operator", "or", Attributes::new());
        let x = g.add_node("variable", var_label, Attributes::new());
        let not_node = g.add_node("operator", "not", Attributes::new());
        let x_inner = g.add_node("variable", var_label, Attributes::new());
        g.add_edge(or, x, "lhs").unwrap();
        g.add_edge(or, not_node, "rhs").unwrap();
        g.add_edge(not_node, x_inner, "operand").unwrap();
        g
    }

    #[test]
    fn or_complement_matches_and_collapses_to_true() {
        let g = or_complement_graph("a");
        let ctxs = OrComplement.match_graph(&g);
        assert_eq!(ctxs.len(), 1, "should match exactly once");
        let app = OrComplement.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1, "should reduce to single node");
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.kind, "constant");
        assert_eq!(only.label, "true");
        assert_eq!(app.estimated_delta, -6.0);
    }

    #[test]
    fn and_complement_matches_and_collapses_to_false() {
        let mut g = Graph::new();
        let and = g.add_node("operator", "and", Attributes::new());
        let x = g.add_node("variable", "p", Attributes::new());
        let not_node = g.add_node("operator", "not", Attributes::new());
        let x_inner = g.add_node("variable", "p", Attributes::new());
        g.add_edge(and, not_node, "lhs").unwrap();
        g.add_edge(and, x, "rhs").unwrap();
        g.add_edge(not_node, x_inner, "operand").unwrap();
        let ctxs = AndComplement.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = AndComplement.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        assert_eq!(app.graph.nodes().next().unwrap().label, "false");
    }

    #[test]
    fn or_complement_does_not_match_different_labels() {
        let mut g = Graph::new();
        let or = g.add_node("operator", "or", Attributes::new());
        let a = g.add_node("variable", "a", Attributes::new());
        let not_node = g.add_node("operator", "not", Attributes::new());
        let b = g.add_node("variable", "b", Attributes::new());
        g.add_edge(or, a, "lhs").unwrap();
        g.add_edge(or, not_node, "rhs").unwrap();
        g.add_edge(not_node, b, "operand").unwrap();
        assert!(
            OrComplement.match_graph(&g).is_empty(),
            "a or not(b) should not match"
        );
    }

    #[test]
    fn not_true_collapses_to_false() {
        let g = not_of("constant", "true");
        let ctxs = NotTrue.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = NotTrue.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        assert_eq!(app.graph.nodes().next().unwrap().label, "false");
    }

    /// Build `(not A) op (not B)` — the LHS of an inverse-De-Morgan rule.
    fn binary_of_nots(outer_op: &str, a_label: &str, b_label: &str) -> Graph {
        let mut g = Graph::new();
        let outer = g.add_node("operator", outer_op, Attributes::new());
        let not_a = g.add_node("operator", "not", Attributes::new());
        let a = g.add_node("variable", a_label, Attributes::new());
        let not_b = g.add_node("operator", "not", Attributes::new());
        let b = g.add_node("variable", b_label, Attributes::new());
        g.add_edge(outer, not_a, "lhs").unwrap();
        g.add_edge(outer, not_b, "rhs").unwrap();
        g.add_edge(not_a, a, "operand").unwrap();
        g.add_edge(not_b, b, "operand").unwrap();
        g
    }

    #[test]
    fn inverse_de_morgan_and_rewrites_or_of_nots_to_not_and() {
        let g = binary_of_nots("or", "A", "B");
        let ctxs = DeMorganAndInverse.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DeMorganAndInverse.apply(&g, &ctxs[0]).unwrap();
        // Expect: not → and → A, B  (4 nodes: not, and, A, B)
        assert_eq!(app.graph.node_count(), 4);
        let labels: Vec<_> = app.graph.nodes().map(|n| n.label.clone()).collect();
        assert_eq!(labels.iter().filter(|l| *l == "not").count(), 1);
        assert_eq!(labels.iter().filter(|l| *l == "and").count(), 1);
        assert!(labels.contains(&"A".to_string()));
        assert!(labels.contains(&"B".to_string()));
    }

    #[test]
    fn inverse_de_morgan_or_rewrites_and_of_nots_to_not_or() {
        let g = binary_of_nots("and", "P", "Q");
        let ctxs = DeMorganOrInverse.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DeMorganOrInverse.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 4);
        let labels: Vec<_> = app.graph.nodes().map(|n| n.label.clone()).collect();
        assert!(labels.contains(&"or".to_string()));
        assert_eq!(labels.iter().filter(|l| *l == "not").count(), 1);
    }

    #[test]
    fn inverse_de_morgan_does_not_match_when_only_one_child_is_not() {
        // `A or (not B)` — only rhs is a `not`, so no match.
        let mut g = Graph::new();
        let or = g.add_node("operator", "or", Attributes::new());
        let a = g.add_node("variable", "A", Attributes::new());
        let not_b = g.add_node("operator", "not", Attributes::new());
        let b = g.add_node("variable", "B", Attributes::new());
        g.add_edge(or, a, "lhs").unwrap();
        g.add_edge(or, not_b, "rhs").unwrap();
        g.add_edge(not_b, b, "operand").unwrap();
        assert!(DeMorganAndInverse.match_graph(&g).is_empty());
    }

    #[test]
    fn not_false_collapses_to_true() {
        let g = not_of("constant", "false");
        let ctxs = NotFalse.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = NotFalse.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.node_count(), 1);
        assert_eq!(app.graph.nodes().next().unwrap().label, "true");
    }
}
