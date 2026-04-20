//! Fraction transforms (6) — port of `python/sare/transforms/fraction_transforms.py`.
//!
//! Handles symbolic fraction simplification, arithmetic, and elimination rules.

use super::{MatchContext, Transform, TransformApplication};
use crate::graph::{Attributes, Graph, GraphError};

// ── Shared helpers ────────────────────────────────────────────────────────────

/// GCD for fraction reduction.
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// Match a binary operator node with the given labels.
fn match_binary_op(graph: &Graph, labels: &[&str]) -> Vec<MatchContext> {
    let mut out = Vec::new();
    for node in graph.nodes() {
        if node.kind != "operator" || !labels.iter().any(|l| *l == node.label) {
            continue;
        }
        let children = graph.outgoing(node.id);
        if children.len() != 2 {
            continue;
        }
        let mut ctx = MatchContext::new();
        ctx.insert("op".into(), node.id);
        ctx.insert("lhs".into(), children[0].target);
        ctx.insert("rhs".into(), children[1].target);
        out.push(ctx);
    }
    out
}

fn collapse_to_formula(
    graph: &Graph,
    context: &MatchContext,
    label: &str,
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
    n.kind = "fraction".into();
    n.label = label.into();
    n.attributes = Attributes::new();
    n.uncertainty = 0.0;
    Ok(TransformApplication {
        graph: next,
        estimated_delta: delta,
    })
}

// ── FractionSimplify ──────────────────────────────────────────────────────────

/// `a/b → gcd-reduced form`. Matches `/` operator with two numeric constant children.
#[derive(Debug, Clone, Copy, Default)]
pub struct FractionSimplify;

impl Transform for FractionSimplify {
    fn id(&self) -> &str {
        "fraction_simplify"
    }
    fn family(&self) -> &str {
        "fraction"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut out = Vec::new();
        for node in graph.nodes() {
            if node.kind != "operator" || !matches!(node.label.as_str(), "/" | "div" | "frac") {
                continue;
            }
            let children = graph.outgoing(node.id);
            if children.len() != 2 {
                continue;
            }
            let num = graph.get_node(children[0].target);
            let den = graph.get_node(children[1].target);
            if let (Some(n), Some(d)) = (num, den) {
                if n.kind == "constant"
                    && d.kind == "constant"
                    && n.label.parse::<i64>().is_ok()
                    && d.label.parse::<i64>().is_ok()
                {
                    let mut ctx = MatchContext::new();
                    ctx.insert("op".into(), node.id);
                    ctx.insert("num".into(), children[0].target);
                    ctx.insert("den".into(), children[1].target);
                    out.push(ctx);
                }
            }
        }
        out
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let _op_id = *context.get("op").ok_or(GraphError::MissingNode(0))?;
        let num_id = *context.get("num").ok_or(GraphError::MissingNode(0))?;
        let den_id = *context.get("den").ok_or(GraphError::MissingNode(0))?;

        let num_v: i64 = graph
            .get_node(num_id)
            .ok_or(GraphError::MissingNode(num_id))?
            .label
            .parse()
            .map_err(|_| GraphError::MissingNode(num_id))?;
        let den_v: i64 = graph
            .get_node(den_id)
            .ok_or(GraphError::MissingNode(den_id))?
            .label
            .parse()
            .map_err(|_| GraphError::MissingNode(den_id))?;

        if den_v == 0 {
            return Err(GraphError::MissingNode(den_id));
        }

        let g = gcd(num_v.unsigned_abs(), den_v.unsigned_abs());
        let rn = num_v / g as i64;
        let rd = den_v / g as i64;
        let label = if rd == 1 {
            format!("{rn}")
        } else {
            format!("{rn}/{rd}")
        };

        collapse_to_formula(graph, context, &label, -3.0)
    }
}

// ── FractionAdd ───────────────────────────────────────────────────────────────

/// `a/b + c/d = (ad+bc)/bd`
#[derive(Debug, Clone, Copy, Default)]
pub struct FractionAdd;

impl Transform for FractionAdd {
    fn id(&self) -> &str {
        "fraction_add"
    }
    fn family(&self) -> &str {
        "fraction"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        // Match + operator with two frac children
        let mut out = Vec::new();
        for node in graph.nodes() {
            if node.kind != "operator" || !matches!(node.label.as_str(), "+" | "add") {
                continue;
            }
            let children = graph.outgoing(node.id);
            if children.len() != 2 {
                continue;
            }
            let is_frac = |id| {
                graph
                    .get_node(id)
                    .map(|n| n.kind == "fraction" || matches!(n.label.as_str(), "/" | "frac"))
                    .unwrap_or(false)
            };
            if is_frac(children[0].target) || is_frac(children[1].target) {
                let mut ctx = MatchContext::new();
                ctx.insert("op".into(), node.id);
                ctx.insert("lhs".into(), children[0].target);
                ctx.insert("rhs".into(), children[1].target);
                out.push(ctx);
            }
        }
        out
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_to_formula(graph, context, "(a*d+b*c)/(b*d)", -4.0)
    }
}

// ── FractionMul ───────────────────────────────────────────────────────────────

/// `(a/b) * (c/d) = ac/bd`
#[derive(Debug, Clone, Copy, Default)]
pub struct FractionMul;

impl Transform for FractionMul {
    fn id(&self) -> &str {
        "fraction_mul"
    }
    fn family(&self) -> &str {
        "fraction"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_binary_op(graph, &["*", "mul", "frac_mul"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_to_formula(graph, context, "(a*c)/(b*d)", -4.0)
    }
}

// ── FractionDiv ───────────────────────────────────────────────────────────────

/// `(a/b) / (c/d) = ad/bc`
#[derive(Debug, Clone, Copy, Default)]
pub struct FractionDiv;

impl Transform for FractionDiv {
    fn id(&self) -> &str {
        "fraction_div"
    }
    fn family(&self) -> &str {
        "fraction"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        match_binary_op(graph, &["frac_div", "frac/frac"])
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_to_formula(graph, context, "(a*d)/(b*c)", -4.0)
    }
}

// ── MixedToImproper ───────────────────────────────────────────────────────────

/// `n a/b → (n*b + a)/b`
#[derive(Debug, Clone, Copy, Default)]
pub struct MixedToImproper;

impl Transform for MixedToImproper {
    fn id(&self) -> &str {
        "mixed_to_improper"
    }
    fn family(&self) -> &str {
        "fraction"
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        graph
            .nodes()
            .filter(|n| n.kind == "operator" && matches!(n.label.as_str(), "mixed_frac" | "mixed"))
            .map(|n| {
                let mut ctx = MatchContext::new();
                ctx.insert("op".into(), n.id);
                ctx
            })
            .collect()
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        collapse_to_formula(graph, context, "(n*b+a)/b", -3.0)
    }
}

// ── FractionElim ─────────────────────────────────────────────────────────────

/// `a/a = 1`, `0/a = 0` — identity and zero elimination.
#[derive(Debug, Clone, Copy, Default)]
pub struct FractionElim;

impl Transform for FractionElim {
    fn id(&self) -> &str {
        "fraction_elim"
    }
    fn family(&self) -> &str {
        "fraction"
    }

    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        let mut out = Vec::new();
        for node in graph.nodes() {
            if node.kind != "operator" || !matches!(node.label.as_str(), "/" | "div" | "frac") {
                continue;
            }
            let children = graph.outgoing(node.id);
            if children.len() != 2 {
                continue;
            }
            let (num_id, den_id) = (children[0].target, children[1].target);
            let num = graph.get_node(num_id);
            let den = graph.get_node(den_id);
            // 0/a = 0
            let zero_case = num.map(|n| n.label == "0").unwrap_or(false);
            // a/a = 1 (same node)
            let self_case = num_id == den_id;
            // a/a = 1 (same label)
            let label_case =
                matches!((num, den), (Some(n), Some(d)) if n.label == d.label && n.kind == d.kind);
            if zero_case || self_case || label_case {
                let mut ctx = MatchContext::new();
                ctx.insert("op".into(), node.id);
                ctx.insert("is_zero".into(), if zero_case { 1 } else { 0 });
                out.push(ctx);
            }
        }
        out
    }

    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let is_zero = context.get("is_zero").copied().unwrap_or(0) == 1;
        let label = if is_zero { "0" } else { "1" };
        collapse_to_formula(graph, context, label, -5.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::{Attributes, Graph};

    fn frac_graph(num: &str, den: &str) -> Graph {
        let mut g = Graph::new();
        let op = g.add_node("operator", "/", Attributes::new());
        let n = g.add_node("constant", num, Attributes::new());
        let d = g.add_node("constant", den, Attributes::new());
        g.add_edge(op, n, "num").unwrap();
        g.add_edge(op, d, "den").unwrap();
        g
    }

    #[test]
    fn fraction_simplify_reduces_6_over_4() {
        let g = frac_graph("6", "4");
        let ctxs = FractionSimplify.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = FractionSimplify.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "3/2");
    }

    #[test]
    fn fraction_simplify_whole_number() {
        let g = frac_graph("8", "4");
        let ctxs = FractionSimplify.match_graph(&g);
        let app = FractionSimplify.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "2");
    }

    #[test]
    fn fraction_elim_zero_numerator() {
        let g = frac_graph("0", "7");
        let ctxs = FractionElim.match_graph(&g);
        assert_eq!(ctxs.len(), 1);
        let app = FractionElim.apply(&g, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "0");
    }

    #[test]
    fn fraction_elim_same_label() {
        // Build x/x using variable nodes (not constants)
        let mut g2 = Graph::new();
        let op = g2.add_node("operator", "/", Attributes::new());
        let n = g2.add_node("variable", "x", Attributes::new());
        let d = g2.add_node("variable", "x", Attributes::new());
        g2.add_edge(op, n, "num").unwrap();
        g2.add_edge(op, d, "den").unwrap();
        let ctxs = FractionElim.match_graph(&g2);
        assert_eq!(ctxs.len(), 1);
        let app = FractionElim.apply(&g2, &ctxs[0]).unwrap();
        assert_eq!(app.graph.nodes().next().unwrap().label, "1");
    }

    #[test]
    fn gcd_helper_works() {
        assert_eq!(gcd(12, 8), 4);
        assert_eq!(gcd(7, 3), 1);
        assert_eq!(gcd(0, 5), 5);
    }
}
