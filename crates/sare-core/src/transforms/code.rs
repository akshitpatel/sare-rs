//! Code/AST transforms (8) — port of `python/sare/transforms/code_transforms.py`.
//!
//! Matches symbolic code-AST graph patterns (produced by the parser when the
//! domain is "code" or "programming") and applies simplifications.

use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError};

// ── Shared helper ─────────────────────────────────────────────────────────────

fn collapse_ast_node(
    graph: &Graph,
    context: &MatchContext,
    new_kind: &str,
    new_label: &str,
    delta: f64,
) -> Result<TransformApplication, GraphError> {
    let op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
    let mut next = graph.clone();
    let edge_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.id).collect();
    let child_ids: Vec<_> = next.outgoing(op_id).iter().map(|e| e.target).collect();
    for eid in edge_ids {
        next.remove_edge(eid);
    }
    for cid in child_ids {
        if cid != op_id && next.incoming(cid).is_empty() {
            next.remove_node(cid);
        }
    }
    let n = next
        .get_node_mut(op_id)
        .ok_or(GraphError::MissingNode(op_id))?;
    n.kind = new_kind.into();
    n.label = new_label.into();
    n.attributes = Attributes::new();
    n.uncertainty = 0.0;
    Ok(TransformApplication {
        graph: next,
        estimated_delta: delta,
    })
}

fn match_ast_op(graph: &Graph, labels: &[&str]) -> Vec<MatchContext> {
    graph
        .nodes()
        .filter(|n| {
            (n.kind == "operator" || n.kind == "ast_node") && labels.iter().any(|l| *l == n.label)
        })
        .map(|n| {
            let mut ctx = MatchContext::new();
            ctx.insert("op".into(), n.id);
            ctx
        })
        .collect()
}

// ── ConstantFolding ───────────────────────────────────────────────────────────

/// Evaluate constant sub-expressions at parse time.
/// Matches `const_fold` AST nodes (produced when both children are literals).
#[derive(Debug, Clone, Copy, Default)]
pub struct ConstantFolding;

impl Transform for ConstantFolding {
    fn id(&self) -> &str {
        "code_const_fold"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(graph, &["const_fold", "literal_binop", "eval_const"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "literal", "folded_const", -4.0)
    }
}

// ── DeadCodeElim ──────────────────────────────────────────────────────────────

/// Remove unreachable branches (e.g. `if False: ...`).
#[derive(Debug, Clone, Copy, Default)]
pub struct DeadCodeElim;

impl Transform for DeadCodeElim {
    fn id(&self) -> &str {
        "dead_code_elim"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(graph, &["dead_branch", "if_false", "unreachable"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "noop", "elim", -5.0)
    }
}

// ── AlgebraicSimplify ─────────────────────────────────────────────────────────

/// `x * 1 → x`, `x + 0 → x` in code AST nodes.
#[derive(Debug, Clone, Copy, Default)]
pub struct AlgebraicSimplify;

impl Transform for AlgebraicSimplify {
    fn id(&self) -> &str {
        "code_algebraic_simplify"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(
            graph,
            &["algebraic_id", "x_mul_1", "x_add_0", "identity_op"],
        )
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "var", "simplified", -3.0)
    }
}

// ── LoopUnroll ────────────────────────────────────────────────────────────────

/// Unroll a known-count loop (emitted when loop count is a compile-time constant).
#[derive(Debug, Clone, Copy, Default)]
pub struct LoopUnroll;

impl Transform for LoopUnroll {
    fn id(&self) -> &str {
        "loop_unroll"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(graph, &["loop_unroll", "for_const", "unroll_loop"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "block", "unrolled", -3.0)
    }
}

// ── InlineTrivial ─────────────────────────────────────────────────────────────

/// Inline single-use variables (`tmp = expr; use(tmp)` → `use(expr)`).
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineTrivial;

impl Transform for InlineTrivial {
    fn id(&self) -> &str {
        "inline_trivial"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(graph, &["single_use_var", "inline_var", "trivial_assign"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "expr", "inlined", -3.0)
    }
}

// ── ReturnSimplify ────────────────────────────────────────────────────────────

/// `if cond: return True; return False` → `return cond`
#[derive(Debug, Clone, Copy, Default)]
pub struct ReturnSimplify;

impl Transform for ReturnSimplify {
    fn id(&self) -> &str {
        "return_simplify"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(
            graph,
            &[
                "return_bool_simplify",
                "if_return_true_false",
                "bool_return",
            ],
        )
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "return", "return_cond", -4.0)
    }
}

// ── NullCoalesce ──────────────────────────────────────────────────────────────

/// `x if x is not None else y` → canonical `x ?? y` form.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullCoalesce;

impl Transform for NullCoalesce {
    fn id(&self) -> &str {
        "null_coalesce"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(
            graph,
            &["null_coalesce", "none_check_ternary", "coalesce_op"],
        )
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "coalesce", "x??y", -3.0)
    }
}

// ── BoolSimplify ──────────────────────────────────────────────────────────────

/// `not not x → x`, `x and True → x`, `x or False → x`
#[derive(Debug, Clone, Copy, Default)]
pub struct BoolSimplify;

impl Transform for BoolSimplify {
    fn id(&self) -> &str {
        "code_bool_simplify"
    }
    fn family(&self) -> &str {
        "code"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_ast_op(
            graph,
            &[
                "bool_simplify",
                "double_not_code",
                "and_true_code",
                "or_false_code",
            ],
        )
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_ast_node(graph, context, "bool_expr", "simplified", -3.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Attributes, Graph};

    fn ast_node(kind: &str, label: &str) -> Graph {
        let mut g = Graph::new();
        g.add_node(kind, label, Attributes::new());
        g
    }

    #[test]
    fn constant_folding_matches_and_rewrites() {
        let g = ast_node("operator", "const_fold");
        let ctxs = ConstantFolding.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = ConstantFolding.apply(&g, &ctxs[0]).unwrap();
        let n = app.graph.nodes().next().unwrap();
        assert_eq!(n.kind, "literal");
        assert_eq!(n.label, "folded_const");
    }

    #[test]
    fn dead_code_elim_removes_branch() {
        let g = ast_node("ast_node", "if_false");
        let ctxs = DeadCodeElim.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = DeadCodeElim.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().kind, "noop");
    }

    #[test]
    fn return_simplify_rewrites() {
        let g = ast_node("operator", "return_bool_simplify");
        let ctxs = ReturnSimplify.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = ReturnSimplify.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "return_cond");
    }

    #[test]
    fn bool_simplify_rewrites() {
        let g = ast_node("ast_node", "double_not_code");
        let ctxs = BoolSimplify.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = BoolSimplify.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "simplified");
    }

    #[test]
    fn unrelated_node_does_not_match() {
        let g = ast_node("operator", "add");
        assert!(ConstantFolding.match_graph(&g).is_empty());
        assert!(DeadCodeElim.match_graph(&g).is_empty());
        assert!(BoolSimplify.match_graph(&g).is_empty());
    }
}
