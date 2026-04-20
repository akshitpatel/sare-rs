//! Matching and instantiation for `Pattern`s — Phase 1b prep.
//!
//! Two operations:
//!
//! * [`find_matches`] — scan a `Graph` and return every (`root`, bindings)
//!   pair where a pattern's LHS matches.
//! * [`apply_pattern_rewrite`] — given a match site and an RHS pattern,
//!   produce the rewritten graph by splicing in the instantiated RHS and
//!   garbage-collecting the orphaned LHS subtree.
//!
//! Match contexts use the existing `MatchContext` (`BTreeMap<String, NodeId>`)
//! convention so an [`InducedTransform`] can plug into the existing
//! `Transform` trait without changing the search loop.
//!
//! Keys written into a returned context:
//!   * `__match_root` → the `NodeId` the LHS pattern is rooted at.
//!   * `$V0`, `$V1`, … → bindings for each pattern variable.

use crate::graph::{Attributes, Graph, GraphError, NodeId};
use crate::transforms::MatchContext;
use std::collections::{BTreeMap, HashSet, VecDeque};

use super::anti_unify::{canonical, ordered_children, Pattern};

pub const MATCH_ROOT_KEY: &str = "__match_root";

/// Scan `graph` and return every site at which `lhs` matches. Empty if
/// none. The order is by ascending root `NodeId` for determinism.
pub fn find_matches(graph: &Graph, lhs: &Pattern) -> Vec<MatchContext> {
    let mut out = Vec::new();
    let mut roots: Vec<NodeId> = graph.node_ids().collect();
    roots.sort_unstable();
    for nid in roots {
        let mut bindings: BTreeMap<u32, NodeId> = BTreeMap::new();
        if try_match(graph, nid, lhs, &mut bindings) {
            let mut ctx: MatchContext = BTreeMap::new();
            ctx.insert(MATCH_ROOT_KEY.to_string(), nid);
            for (k, n) in &bindings {
                ctx.insert(format!("$V{k}"), *n);
            }
            out.push(ctx);
        }
    }
    out
}

fn try_match(
    graph: &Graph,
    node: NodeId,
    pat: &Pattern,
    bindings: &mut BTreeMap<u32, NodeId>,
) -> bool {
    match pat {
        Pattern::Var(k) => {
            // Non-linearity check: the same `Var(k)` must always bind to
            // structurally identical subtrees. Without this, `(P and P)`
            // would falsely match `(P and Q)` and the inducer would
            // confuse "idempotence" with "any binary and".
            if let Some(prev) = bindings.get(k) {
                canonical(graph, *prev) == canonical(graph, node)
            } else {
                bindings.insert(*k, node);
                true
            }
        }
        Pattern::Leaf { kind, label } => match graph.get_node(node) {
            Some(n) => &n.kind == kind && &n.label == label,
            None => false,
        },
        Pattern::Op { label, children } => {
            let n = match graph.get_node(node) {
                Some(n) => n,
                None => return false,
            };
            if n.kind != "operator" || &n.label != label {
                return false;
            }
            let actual = ordered_children(graph, node);
            if actual.len() != children.len() {
                return false;
            }
            for ((rel_p, sub_p), (rel_a, n_a)) in children.iter().zip(actual.iter()) {
                if rel_p != rel_a {
                    return false;
                }
                if !try_match(graph, *n_a, sub_p, bindings) {
                    return false;
                }
            }
            true
        }
    }
}

/// Apply a `(lhs, rhs)` rewrite at the site described by `ctx`, producing
/// a new graph. The original `graph` is untouched.
pub fn apply_pattern_rewrite(
    graph: &Graph,
    rhs: &Pattern,
    ctx: &MatchContext,
) -> Result<Graph, GraphError> {
    let root = *ctx
        .get(MATCH_ROOT_KEY)
        .ok_or_else(|| GraphError::InvalidOperation("missing __match_root in ctx".into()))?;
    let bindings = decode_bindings(ctx);

    let mut next = graph.clone();
    let new_root = instantiate_into(&mut next, rhs, &bindings)?;

    // If the rewrite is the identity at this site (rhs is a single Var
    // bound to root itself), there is nothing to do.
    if new_root == root {
        return Ok(next);
    }

    // Rewire incoming edges of the old root to the new root. If there
    // are none (the matched site IS the graph's overall root), no rewire
    // is needed — `new_root` simply becomes the new graph root.
    let incoming: Vec<(u64, NodeId, String)> = next
        .incoming(root)
        .iter()
        .map(|e| (e.id, e.source, e.relationship.clone()))
        .collect();
    for (eid, source, rel) in incoming {
        next.remove_edge(eid);
        next.add_edge(source, new_root, &rel)?;
    }

    // Garbage-collect the old LHS subtree. Anything that was bound to a
    // pattern variable MUST be preserved (the RHS may also reference it),
    // and anything reachable from `new_root` MUST be preserved.
    let mut preserved: HashSet<NodeId> = bindings.values().copied().collect();
    collect_reachable(&next, new_root, &mut preserved);
    gc_orphans_from(&mut next, root, &preserved);

    Ok(next)
}

fn decode_bindings(ctx: &MatchContext) -> BTreeMap<u32, NodeId> {
    let mut out = BTreeMap::new();
    for (k, v) in ctx {
        if let Some(rest) = k.strip_prefix("$V") {
            if let Ok(n) = rest.parse::<u32>() {
                out.insert(n, *v);
            }
        }
    }
    out
}

/// Build the RHS subtree inside `graph` and return its new root.
fn instantiate_into(
    graph: &mut Graph,
    rhs: &Pattern,
    bindings: &BTreeMap<u32, NodeId>,
) -> Result<NodeId, GraphError> {
    match rhs {
        Pattern::Var(k) => bindings
            .get(k)
            .copied()
            .ok_or_else(|| GraphError::InvalidOperation(format!("unbound rhs var $V{k}"))),
        Pattern::Leaf { kind, label } => {
            Ok(graph.add_node(kind.clone(), label.clone(), Attributes::new()))
        }
        Pattern::Op { label, children } => {
            let op = graph.add_node("operator", label.clone(), Attributes::new());
            for (rel, child) in children {
                let child_id = instantiate_into(graph, child, bindings)?;
                graph.add_edge(op, child_id, rel.clone())?;
            }
            Ok(op)
        }
    }
}

fn collect_reachable(graph: &Graph, root: NodeId, out: &mut HashSet<NodeId>) {
    if !out.insert(root) {
        return;
    }
    for edge in graph.outgoing(root) {
        collect_reachable(graph, edge.target, out);
    }
}

/// BFS-remove `root` and its descendants, skipping anything in `preserve`
/// or anything that still has incoming edges from outside the discarded
/// subtree.
fn gc_orphans_from(graph: &mut Graph, root: NodeId, preserve: &HashSet<NodeId>) {
    let mut queue: VecDeque<NodeId> = VecDeque::new();
    queue.push_back(root);
    let mut visited: HashSet<NodeId> = HashSet::new();

    while let Some(node) = queue.pop_front() {
        if !visited.insert(node) {
            continue;
        }
        if preserve.contains(&node) {
            continue;
        }
        if !graph.contains_node(node) {
            continue;
        }
        // Only remove nodes with no remaining external referrers — by
        // the time we get here, the rewire above has detached `root`'s
        // own incoming edges, so the root node itself is always safe.
        let still_referenced = !graph.incoming(node).is_empty();
        if still_referenced {
            // Some other part of the graph still uses this node: leave
            // it (and stop descending — its descendants are still
            // reachable via the other parent).
            continue;
        }
        let children: Vec<NodeId> = graph.outgoing(node).iter().map(|e| e.target).collect();
        graph.remove_node(node);
        for c in children {
            queue.push_back(c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::induction::anti_unify::{anti_unify, AntiUnifier};
    use crate::parser::parse;

    fn parse_root(expr: &str) -> (Graph, NodeId) {
        let g = parse(expr).expect("parse");
        let root = g
            .node_ids()
            .find(|id| g.incoming(*id).is_empty())
            .expect("root");
        (g, root)
    }

    #[test]
    fn pattern_matches_what_it_was_induced_from() {
        // au(x + 0, y + 0) → (+ $V0 0).  This pattern MUST match both
        // input expressions back, with $V0 bound to x / y respectively.
        let (g1, r1) = parse_root("x + 0");
        let (g2, r2) = parse_root("y + 0");
        let lhs = anti_unify(&g1, r1, &g2, r2);

        let m1 = find_matches(&g1, &lhs);
        let m2 = find_matches(&g2, &lhs);
        assert_eq!(m1.len(), 1);
        assert_eq!(m2.len(), 1);
        assert_eq!(m1[0][MATCH_ROOT_KEY], r1);
        assert_eq!(m2[0][MATCH_ROOT_KEY], r2);
        // $V0 should bind to a `variable` node in each.
        let bind1 = m1[0]["$V0"];
        let bind2 = m2[0]["$V0"];
        assert_eq!(g1.get_node(bind1).unwrap().label, "x");
        assert_eq!(g2.get_node(bind2).unwrap().label, "y");
    }

    #[test]
    fn nonlinearity_rejects_mismatched_repeats() {
        // Pattern (and $V0 $V0) should match (P and P) but NOT (P and Q).
        let (g1, _) = parse_root("P and P");
        let (g2, _) = parse_root("P and Q");

        let pattern = Pattern::Op {
            label: "and".into(),
            children: vec![
                ("lhs".into(), Pattern::Var(0)),
                ("rhs".into(), Pattern::Var(0)),
            ],
        };
        assert!(
            !find_matches(&g1, &pattern).is_empty(),
            "should match P and P"
        );
        assert!(
            find_matches(&g2, &pattern).is_empty(),
            "must NOT match P and Q under non-linear pattern"
        );
    }

    #[test]
    fn induced_rewrite_reduces_x_plus_zero() {
        // Round-trip: induce (lhs, rhs) from two episodes of "var + 0 → var",
        // then verify applying it on a fresh "z + 0" produces "z".
        let (gi1, ri1) = parse_root("x + 0");
        let (gf1, rf1) = parse_root("x");
        let (gi2, ri2) = parse_root("y + 0");
        let (gf2, rf2) = parse_root("y");

        let mut au = AntiUnifier::new();
        let lhs = au.unify(&gi1, ri1, &gi2, ri2);
        let rhs = au.unify(&gf1, rf1, &gf2, rf2);

        // Apply on a brand-new expression.
        let (g3, _) = parse_root("z + 0");
        let matches = find_matches(&g3, &lhs);
        assert_eq!(matches.len(), 1, "must match");
        let rewritten = apply_pattern_rewrite(&g3, &rhs, &matches[0]).unwrap();

        // Result should be a single `variable` node labelled `z`.
        assert_eq!(rewritten.node_count(), 1, "{rewritten:?}");
        let only = rewritten.nodes().next().unwrap();
        assert_eq!(only.kind, "variable");
        assert_eq!(only.label, "z");
    }

    #[test]
    fn induced_rewrite_collapses_double_negation() {
        // au((not not P), (not not Q)) → (not (not $V0))
        // au(P, Q) → $V0  (same memo key as the leaves above)
        let (gi1, ri1) = parse_root("not not P");
        let (gf1, rf1) = parse_root("P");
        let (gi2, ri2) = parse_root("not not Q");
        let (gf2, rf2) = parse_root("Q");

        let mut au = AntiUnifier::new();
        let lhs = au.unify(&gi1, ri1, &gi2, ri2);
        let rhs = au.unify(&gf1, rf1, &gf2, rf2);

        let (g3, _) = parse_root("not not R");
        let m = find_matches(&g3, &lhs);
        assert_eq!(m.len(), 1, "lhs={lhs}");
        let rewritten = apply_pattern_rewrite(&g3, &rhs, &m[0]).unwrap();

        assert_eq!(rewritten.node_count(), 1);
        let only = rewritten.nodes().next().unwrap();
        assert_eq!(only.label, "R");
    }

    #[test]
    fn rewrite_inside_a_larger_expression_preserves_outer_context() {
        // Induce var+0 → var, apply inside `(z + 0) * w`. Result should
        // be `z * w`.
        let (gi1, ri1) = parse_root("x + 0");
        let (gf1, rf1) = parse_root("x");
        let (gi2, ri2) = parse_root("y + 0");
        let (gf2, rf2) = parse_root("y");

        let mut au = AntiUnifier::new();
        let lhs = au.unify(&gi1, ri1, &gi2, ri2);
        let rhs = au.unify(&gf1, rf1, &gf2, rf2);

        let (g3, _) = parse_root("(z + 0) * w");
        let m = find_matches(&g3, &lhs);
        assert_eq!(m.len(), 1);
        let rewritten = apply_pattern_rewrite(&g3, &rhs, &m[0]).unwrap();

        // Now the graph should be `z * w`: 3 nodes (z, *, w).
        assert_eq!(rewritten.node_count(), 3, "graph: {rewritten:#?}");
        let labels: Vec<&str> = rewritten.nodes().map(|n| n.label.as_str()).collect();
        assert!(labels.contains(&"*"));
        assert!(labels.contains(&"z"));
        assert!(labels.contains(&"w"));
        assert!(!labels.contains(&"+"));
        assert!(!labels.contains(&"0"));
    }
}
