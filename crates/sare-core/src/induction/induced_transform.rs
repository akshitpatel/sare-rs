//! `InducedTransform` — a `Transform` whose body is two `Pattern`s that
//! the system anti-unified out of solved episodes.
//!
//! This is the bridge that makes induction *useful*: once a candidate
//! `(lhs, rhs)` pair has been validated, wrap it in this struct and add
//! it to a `TransformRegistry`. The search loop will then try it
//! alongside hand-coded transforms with no further plumbing.

use crate::graph::{Graph, GraphError};
use crate::transforms::{MatchContext, Transform, TransformApplication};

use super::anti_unify::Pattern;
use super::matcher::{apply_pattern_rewrite, find_matches};

/// A learned rewrite rule: `lhs → rhs`.
///
/// Field semantics:
/// - `id` — globally-unique stable id, e.g. `"induced::algebra::add_zero_v3"`.
///   Used by promotion ordering and persistence.
/// - `family` — bucket for stats / display. Inducer typically sets this
///   to the source domain, e.g. `"induced_algebra"`.
/// - `lhs` / `rhs` — patterns. Every variable in `rhs` MUST appear in
///   `lhs` (the constructor enforces this).
/// - `estimated_delta` — expected energy reduction. Reported into
///   `TransformApplication.estimated_delta` so the search can rank.
#[derive(Debug, Clone)]
pub struct InducedTransform {
    id: String,
    family: String,
    lhs: Pattern,
    rhs: Pattern,
    estimated_delta: f64,
}

impl InducedTransform {
    /// Construct, validating that the rhs is well-scoped under the lhs's
    /// pattern variables. Returns `Err` if the rhs introduces fresh
    /// variables — such a "rule" cannot fire deterministically.
    pub fn new(
        id: impl Into<String>,
        family: impl Into<String>,
        lhs: Pattern,
        rhs: Pattern,
        estimated_delta: f64,
    ) -> Result<Self, String> {
        let lhs_vars = collect_vars(&lhs);
        let rhs_vars = collect_vars(&rhs);
        if let Some(fresh) = rhs_vars.iter().find(|v| !lhs_vars.contains(v)) {
            return Err(format!(
                "rhs introduces unbound pattern variable $V{fresh}; rejected"
            ));
        }
        Ok(Self {
            id: id.into(),
            family: family.into(),
            lhs,
            rhs,
            estimated_delta,
        })
    }

    pub fn lhs(&self) -> &Pattern {
        &self.lhs
    }
    pub fn rhs(&self) -> &Pattern {
        &self.rhs
    }
}

impl Transform for InducedTransform {
    fn id(&self) -> &str {
        &self.id
    }
    fn family(&self) -> &str {
        &self.family
    }
    fn match_graph(&self, graph: &Graph) -> Vec<MatchContext> {
        find_matches(graph, &self.lhs)
    }
    fn apply(
        &self,
        graph: &Graph,
        context: &MatchContext,
    ) -> Result<TransformApplication, GraphError> {
        let next = apply_pattern_rewrite(graph, &self.rhs, context)?;
        Ok(TransformApplication {
            graph: next,
            estimated_delta: self.estimated_delta,
        })
    }
}

fn collect_vars(p: &Pattern) -> std::collections::BTreeSet<u32> {
    let mut out = std::collections::BTreeSet::new();
    walk(p, &mut out);
    out
}

fn walk(p: &Pattern, out: &mut std::collections::BTreeSet<u32>) {
    match p {
        Pattern::Var(k) => {
            out.insert(*k);
        }
        Pattern::Leaf { .. } => {}
        Pattern::Op { children, .. } => {
            for (_, c) in children {
                walk(c, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::induction::anti_unify::AntiUnifier;
    use crate::parser::parse;
    use crate::transforms::TransformRegistry;

    fn parse_root(expr: &str) -> (Graph, crate::graph::NodeId) {
        let g = parse(expr).expect("parse");
        let root = g
            .node_ids()
            .find(|id| g.incoming(*id).is_empty())
            .expect("root");
        (g, root)
    }

    fn induce_var_plus_zero() -> InducedTransform {
        let (gi1, ri1) = parse_root("x + 0");
        let (gf1, rf1) = parse_root("x");
        let (gi2, ri2) = parse_root("y + 0");
        let (gf2, rf2) = parse_root("y");
        let mut au = AntiUnifier::new();
        let lhs = au.unify(&gi1, ri1, &gi2, ri2);
        let rhs = au.unify(&gf1, rf1, &gf2, rf2);
        InducedTransform::new("induced::test::add_zero", "induced_algebra", lhs, rhs, 1.0)
            .expect("rhs must be well-scoped (it is just $V0)")
    }

    #[test]
    fn rejects_rhs_that_introduces_fresh_var() {
        // lhs has only $V0; rhs uses $V0 AND $V1 — invalid.
        let lhs = Pattern::Op {
            label: "+".into(),
            children: vec![
                ("lhs".into(), Pattern::Var(0)),
                (
                    "rhs".into(),
                    Pattern::Leaf {
                        kind: "constant".into(),
                        label: "0".into(),
                    },
                ),
            ],
        };
        let rhs = Pattern::Op {
            label: "*".into(),
            children: vec![
                ("lhs".into(), Pattern::Var(0)),
                ("rhs".into(), Pattern::Var(1)),
            ],
        };
        let err = InducedTransform::new("bad", "test", lhs, rhs, 0.0).unwrap_err();
        assert!(err.contains("$V1"), "{err}");
    }

    #[test]
    fn induced_transform_matches_and_rewrites_via_trait() {
        // Round-trip through the Transform trait — same call shape that
        // BeamSearch / MctsSearch use, so this proves a learned rule
        // can ride the existing search machinery without changes.
        let t = induce_var_plus_zero();
        let (g, _) = parse_root("z + 0");
        let matches = t.match_graph(&g);
        assert_eq!(matches.len(), 1);
        let app = t.apply(&g, &matches[0]).expect("apply");
        assert_eq!(app.graph.node_count(), 1);
        let only = app.graph.nodes().next().unwrap();
        assert_eq!(only.label, "z");
        assert!(app.estimated_delta > 0.0);
    }

    #[test]
    fn induced_transform_registers_into_registry() {
        // It must be possible to push an InducedTransform into a regular
        // TransformRegistry — that's the single integration point with
        // the search loop.
        let mut reg = TransformRegistry::new();
        reg.register(induce_var_plus_zero());
        assert_eq!(reg.len(), 1);
        let descs = reg.descriptors();
        assert_eq!(descs[0].id, "induced::test::add_zero");
        assert_eq!(descs[0].family, "induced_algebra");
    }
}
