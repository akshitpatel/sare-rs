//! Plotkin anti-unification over `Graph` trees.
//!
//! Algorithm (classical Plotkin / Reynolds 1970):
//!
//! ```text
//! au(t1, t2):
//!   if t1 ≡ t2 (structurally identical):                    return t1
//!   if t1 = f(a1..an), t2 = f(b1..bn) with same arity:      return f(au(ai, bi)…)
//!   else:                                                   return $X_{(t1,t2)}
//! ```
//!
//! The "$X_{(t1,t2)}" memo is the load-bearing detail: every distinct
//! `(t1, t2)` pair maps to a fresh pattern variable, but the **same**
//! pair always maps to the **same** variable. That's what makes the
//! result the *least* general generalisation rather than just *some*
//! generalisation. Concretely: `au(x+x, y+y)` yields `+($V0, $V0)`,
//! not `+($V0, $V1)`.
//!
//! Children are matched **positionally** by edge `relationship`
//! (`lhs` < `operand` < `rhs`, lex order), so commutativity is *not*
//! assumed. Discovering commutativity is exactly what the inducer should
//! do later, not something baked in here.

use crate::graph::{Graph, NodeId};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// One node in a generalised rewrite pattern.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Pattern {
    /// Pattern variable. Two `Var(k)` with the same `k` must bind to the
    /// same subtree at match time. Ids are dense and start at 0.
    Var(u32),
    /// A leaf both sides agreed on — `kind` is `"variable"` or
    /// `"constant"`, `label` is the literal.
    Leaf { kind: String, label: String },
    /// An operator with positionally-ordered children.
    Op {
        label: String,
        /// `(relationship, child)` — `relationship` is preserved so the
        /// pattern renders unambiguously and so a future matcher can
        /// reproduce the original edge structure.
        children: Vec<(String, Pattern)>,
    },
}

impl Pattern {
    /// Number of distinct pattern variables.
    pub fn arity(&self) -> usize {
        let mut max_seen: Option<u32> = None;
        self.walk_vars(&mut |k| {
            max_seen = Some(max_seen.map_or(k, |m| m.max(k)));
        });
        max_seen.map_or(0, |m| (m + 1) as usize)
    }

    /// Total node count, including pattern variables.
    pub fn size(&self) -> usize {
        match self {
            Pattern::Var(_) | Pattern::Leaf { .. } => 1,
            Pattern::Op { children, .. } => {
                1 + children.iter().map(|(_, c)| c.size()).sum::<usize>()
            }
        }
    }

    /// `true` if the pattern contains zero pattern variables — i.e.
    /// it's a fully-ground term, the trivial generalisation of two
    /// identical inputs. Such patterns are useless as rule LHSs and
    /// the inducer should reject them.
    pub fn is_ground(&self) -> bool {
        let mut has_var = false;
        self.walk_vars(&mut |_| has_var = true);
        !has_var
    }

    fn walk_vars(&self, sink: &mut dyn FnMut(u32)) {
        match self {
            Pattern::Var(k) => sink(*k),
            Pattern::Leaf { .. } => {}
            Pattern::Op { children, .. } => {
                for (_, c) in children {
                    c.walk_vars(sink);
                }
            }
        }
    }
}

/// Convenience trait — `pattern.render()` produces an S-expression
/// suitable for logs, eval audits, and learned-rule provenance rows.
pub trait PatternRender {
    fn render(&self) -> String;
}

impl PatternRender for Pattern {
    fn render(&self) -> String {
        format!("{self}")
    }
}

impl fmt::Display for Pattern {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Pattern::Var(k) => write!(f, "$V{k}"),
            Pattern::Leaf { kind, label } => {
                // Tag constants vs variables so a render is unambiguous —
                // `x` (variable) is *not* the same surface form as `0`
                // (constant) once we start matching against fresh graphs.
                match kind.as_str() {
                    "constant" => write!(f, "{label}"),
                    "variable" => write!(f, "?{label}"),
                    other => write!(f, "{other}:{label}"),
                }
            }
            Pattern::Op { label, children } => {
                write!(f, "({label}")?;
                for (rel, child) in children {
                    write!(f, " {rel}={child}")?;
                }
                write!(f, ")")
            }
        }
    }
}

/// Convenience: anti-unify two trees rooted at `root1` / `root2`.
pub fn anti_unify(g1: &Graph, root1: NodeId, g2: &Graph, root2: NodeId) -> Pattern {
    AntiUnifier::new().unify(g1, root1, g2, root2)
}

/// Stateful unifier — kept around when you want to anti-unify several
/// pairs sharing the same pattern variable namespace (rare, but useful
/// for clustering).
#[derive(Debug, Default)]
pub struct AntiUnifier {
    next_var: u32,
    /// Memo from a `(canonical_left, canonical_right)` pair to the
    /// pattern-variable id that represents that disagreement. This is
    /// the bit that makes the generalisation *least* rather than just
    /// *some*.
    memo: BTreeMap<(String, String), u32>,
}

impl AntiUnifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn unify(&mut self, g1: &Graph, n1: NodeId, g2: &Graph, n2: NodeId) -> Pattern {
        let k1 = canonical(g1, n1);
        let k2 = canonical(g2, n2);

        // Identical subtrees → ground generalisation, no fresh variable.
        if k1 == k2 {
            return materialise(g1, n1);
        }

        let node1 = g1.get_node(n1).expect("node1 present");
        let node2 = g2.get_node(n2).expect("node2 present");

        // Recurse only when both sides are operators with the SAME label
        // and the SAME arity. Anything else collapses to a fresh var —
        // we deliberately do not invent ad-hoc structural matches.
        if node1.kind == "operator" && node2.kind == "operator" && node1.label == node2.label {
            let c1 = ordered_children(g1, n1);
            let c2 = ordered_children(g2, n2);
            if c1.len() == c2.len() && c1.iter().zip(&c2).all(|((r1, _), (r2, _))| r1 == r2) {
                let children = c1
                    .into_iter()
                    .zip(c2)
                    .map(|((rel, ch1), (_, ch2))| (rel, self.unify(g1, ch1, g2, ch2)))
                    .collect();
                return Pattern::Op {
                    label: node1.label.clone(),
                    children,
                };
            }
        }

        // Disagreement → fresh (memoised) pattern variable.
        let key = (k1, k2);
        let var_id = *self.memo.entry(key).or_insert_with(|| {
            let id = self.next_var;
            self.next_var += 1;
            id
        });
        Pattern::Var(var_id)
    }

    /// How many distinct pattern variables this unifier has minted.
    pub fn var_count(&self) -> u32 {
        self.next_var
    }
}

/// Return the children of `node` ordered by `(relationship, child_id)`,
/// so positional anti-unification is deterministic regardless of the
/// internal edge id ordering.
pub(super) fn ordered_children(graph: &Graph, node: NodeId) -> Vec<(String, NodeId)> {
    let mut out: Vec<(String, NodeId)> = graph
        .outgoing(node)
        .into_iter()
        .map(|e| (e.relationship.clone(), e.target))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    out
}

/// Canonical S-expression of a subtree. Used purely as an equality /
/// memo key; never parsed back. Includes `kind` so a constant `0` and a
/// variable named `0` (impossible today, but the type system allows it)
/// would not collide.
pub(super) fn canonical(graph: &Graph, root: NodeId) -> String {
    let node = match graph.get_node(root) {
        Some(n) => n,
        None => return "<missing>".into(),
    };
    if node.kind == "operator" {
        let mut s = format!("({}|{}", node.kind, node.label);
        for (rel, child) in ordered_children(graph, root) {
            s.push(' ');
            s.push_str(&rel);
            s.push('=');
            s.push_str(&canonical(graph, child));
        }
        s.push(')');
        s
    } else {
        format!("{}|{}", node.kind, node.label)
    }
}

/// Convert a fully-ground subtree into a `Pattern` with no variables.
/// Used when `au(t, t) → t`.
fn materialise(graph: &Graph, root: NodeId) -> Pattern {
    let node = graph.get_node(root).expect("materialise: missing node");
    if node.kind == "operator" {
        let children = ordered_children(graph, root)
            .into_iter()
            .map(|(rel, child)| (rel, materialise(graph, child)))
            .collect();
        Pattern::Op {
            label: node.label.clone(),
            children,
        }
    } else {
        Pattern::Leaf {
            kind: node.kind.clone(),
            label: node.label.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    /// Helper: parse `expr` and return the root node id. The parser
    /// builds nodes in tree-creation order, so the LAST-added node with
    /// no incoming edges is the root.
    fn parse_root(expr: &str) -> (Graph, NodeId) {
        let g = parse(expr).expect("parse");
        let root = g
            .node_ids()
            .find(|id| g.incoming(*id).is_empty())
            .expect("root node");
        (g, root)
    }

    #[test]
    fn identical_trees_yield_ground_pattern() {
        let (g1, r1) = parse_root("x + 0");
        let (g2, r2) = parse_root("x + 0");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert!(p.is_ground(), "expected ground, got {p}");
        assert_eq!(p.arity(), 0);
    }

    #[test]
    fn different_left_operand_yields_one_var() {
        // au(x + 0, y + 0)  →  (+ lhs=$V0 rhs=0)
        let (g1, r1) = parse_root("x + 0");
        let (g2, r2) = parse_root("y + 0");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p.arity(), 1);
        match &p {
            Pattern::Op { label, children } => {
                assert_eq!(label, "+");
                assert_eq!(children.len(), 2);
                assert!(matches!(children[0].1, Pattern::Var(0)));
                assert!(matches!(children[1].1, Pattern::Leaf { .. }));
            }
            other => panic!("expected Op, got {other}"),
        }
    }

    #[test]
    fn nonlinearity_is_preserved() {
        // au(x + x, y + y) MUST give one variable shared by both sides,
        // not two — that is the load-bearing property of LGG.
        let (g1, r1) = parse_root("x + x");
        let (g2, r2) = parse_root("y + y");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p.arity(), 1, "got {p}");
        match &p {
            Pattern::Op { children, .. } => match (&children[0].1, &children[1].1) {
                (Pattern::Var(a), Pattern::Var(b)) => assert_eq!(a, b),
                other => panic!("expected (Var, Var), got {other:?}"),
            },
            other => panic!("expected Op, got {other}"),
        }
    }

    #[test]
    fn distinct_disagreements_get_distinct_vars() {
        // au(x + y, p + q): left=(x,p) and right=(y,q) — different memo
        // keys, so different variables.
        let (g1, r1) = parse_root("x + y");
        let (g2, r2) = parse_root("p + q");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p.arity(), 2, "got {p}");
    }

    #[test]
    fn no_common_operator_collapses_to_var() {
        // au(x + y, p * q) → $V0 — different operators at the root, so
        // there's no structural common ground at all.
        let (g1, r1) = parse_root("x + y");
        let (g2, r2) = parse_root("p * q");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p, Pattern::Var(0));
    }

    #[test]
    fn nested_pattern_is_preserved() {
        // au((x + 0) + 0, (y + 0) + 0) → (+ (+ $V0 0) 0)
        let (g1, r1) = parse_root("(x + 0) + 0");
        let (g2, r2) = parse_root("(y + 0) + 0");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p.arity(), 1);
        // Outer op
        let outer = match &p {
            Pattern::Op { label, children } => {
                assert_eq!(label, "+");
                assert_eq!(children.len(), 2);
                children
            }
            _ => panic!("expected outer Op"),
        };
        // Inner op should also be `+` with a Var on lhs and Leaf 0 on rhs.
        match &outer[0].1 {
            Pattern::Op { label, children } => {
                assert_eq!(label, "+");
                assert!(matches!(children[0].1, Pattern::Var(0)));
                assert!(
                    matches!(&children[1].1, Pattern::Leaf { kind, label } if kind == "constant" && label == "0")
                );
            }
            other => panic!("expected inner Op, got {other}"),
        }
    }

    #[test]
    fn render_round_trips_a_known_pattern() {
        let (g1, r1) = parse_root("x + 0");
        let (g2, r2) = parse_root("y + 0");
        let p = anti_unify(&g1, r1, &g2, r2);
        let rendered = p.render();
        assert!(rendered.contains("$V0"));
        assert!(rendered.contains("+"));
        assert!(rendered.contains("0"));
    }

    #[test]
    fn commutativity_is_not_assumed() {
        // au(x + y, y + x): left=(x,y), right=(y,x). Memo keys are
        // ("variable|x","variable|y") and ("variable|y","variable|x"),
        // which are DIFFERENT pairs → two distinct variables. That's
        // correct behaviour — discovering commutativity is the inducer's
        // job, not the unifier's.
        let (g1, r1) = parse_root("x + y");
        let (g2, r2) = parse_root("y + x");
        let p = anti_unify(&g1, r1, &g2, r2);
        assert_eq!(p.arity(), 2, "expected 2 vars (no commutativity), got {p}");
    }
}
