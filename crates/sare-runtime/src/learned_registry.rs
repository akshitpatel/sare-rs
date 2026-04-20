//! `LearnedTransformRegistry` — Phase 1c.
//!
//! Materialises rows from the `learned_transforms` table back into live
//! `InducedTransform` instances, so the solver picks them up alongside
//! the hand-coded `default_registry()` rules.
//!
//! Load semantics:
//!   - Only `status = 'active'` rows are loaded.
//!   - Patterns are decoded from the JSON columns produced by
//!     `RuleInducer`. A row whose `lhs_json` / `rhs_json` is malformed
//!     is logged + skipped, never panicked over (the DB outlives any
//!     single binary version).
//!   - The caller decides whether to PREPEND learned rules (high
//!     priority) or APPEND (low priority). Phase 1d uses APPEND so
//!     hand-coded rules always run first; the learned rule fires only
//!     when nothing built-in matched at this site.

use anyhow::{Context, Result};
use sare_core::induction::{InducedTransform, Pattern};
use sare_core::TransformRegistry;
use sare_memory::{Db, LearnedTransformRepo};

/// Read all `active` induced transforms from `db`. Malformed rows are
/// dropped (with a warn log) so DB state from older binaries cannot
/// crash the runtime.
pub fn load_active_induced(db: &Db) -> Result<Vec<InducedTransform>> {
    let rows = LearnedTransformRepo::new(db)
        .list_active()
        .context("read active learned_transforms")?;
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        match decode_row(&row.lhs_json, &row.rhs_json) {
            Some((lhs, rhs)) => match InducedTransform::new(
                row.transform_id.clone(),
                row.family.clone(),
                lhs,
                rhs,
                row.estimated_delta,
            ) {
                Ok(t) => out.push(t),
                Err(e) => tracing::warn!(
                    transform_id = %row.transform_id,
                    "active induced transform rejected at load: {e}"
                ),
            },
            None => tracing::warn!(
                transform_id = %row.transform_id,
                "active induced transform has malformed lhs/rhs JSON; skipping"
            ),
        }
    }
    Ok(out)
}

fn decode_row(lhs_json: &str, rhs_json: &str) -> Option<(Pattern, Pattern)> {
    let lhs: Pattern = serde_json::from_str(lhs_json).ok()?;
    let rhs: Pattern = serde_json::from_str(rhs_json).ok()?;
    Some((lhs, rhs))
}

/// Append all `active` induced rules to `registry`. Returns the number
/// of transforms added. This is the single integration point with the
/// search loop — call it whenever a `TransformRegistry` is built.
pub fn extend_with_learned(registry: &mut TransformRegistry, db: &Db) -> Result<usize> {
    let learned = load_active_induced(db)?;
    let n = learned.len();
    for t in learned {
        registry.register(t);
    }
    Ok(n)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::NewLearnedTransform;

    fn ground_pattern() -> Pattern {
        Pattern::Op {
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
        }
    }

    #[test]
    fn load_active_skips_candidates_and_demoted() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearnedTransformRepo::new(&db);
        let lhs = ground_pattern();
        let rhs = Pattern::Var(0);
        let lhs_json = serde_json::to_string(&lhs).unwrap();
        let rhs_json = serde_json::to_string(&rhs).unwrap();

        for (id, status) in [
            ("induced::test::active", "active"),
            ("induced::test::candidate", "candidate"),
            ("induced::test::demoted", "demoted"),
        ] {
            let row = NewLearnedTransform {
                transform_id: id.into(),
                family: "induced_test".into(),
                lhs_json: lhs_json.clone(),
                rhs_json: rhs_json.clone(),
                arity: 1,
                estimated_delta: 1.0,
                status: status.into(),
                support_count: 2,
                provenance_json: "{}".into(),
            };
            repo.insert(&row).unwrap();
        }
        // Demoted needs an explicit transition because insert always
        // uses the row's status field exactly.
        // (Our test uses status="demoted" directly; insert preserves it.)

        let loaded = load_active_induced(&db).unwrap();
        assert_eq!(loaded.len(), 1, "should have loaded the single active row");
    }

    #[test]
    fn extend_with_learned_adds_to_registry() {
        let db = Db::open_in_memory().unwrap();
        let row = NewLearnedTransform {
            transform_id: "induced::test::add_zero".into(),
            family: "induced_test".into(),
            lhs_json: serde_json::to_string(&ground_pattern()).unwrap(),
            rhs_json: serde_json::to_string(&Pattern::Var(0)).unwrap(),
            arity: 1,
            estimated_delta: 1.0,
            status: "active".into(),
            support_count: 2,
            provenance_json: "{}".into(),
        };
        LearnedTransformRepo::new(&db).insert(&row).unwrap();

        let mut reg = sare_core::default_registry();
        let before = reg.len();
        let added = extend_with_learned(&mut reg, &db).unwrap();
        assert_eq!(added, 1);
        assert_eq!(reg.len(), before + 1);
    }

    #[test]
    fn malformed_row_does_not_crash() {
        // Older binaries (or a manual SQL edit) might leave junk JSON
        // in the table; the loader must degrade gracefully.
        let db = Db::open_in_memory().unwrap();
        let row = NewLearnedTransform {
            transform_id: "induced::test::garbage".into(),
            family: "induced_test".into(),
            lhs_json: "not json at all".into(),
            rhs_json: "{not json}".into(),
            arity: 1,
            estimated_delta: 1.0,
            status: "active".into(),
            support_count: 1,
            provenance_json: "{}".into(),
        };
        LearnedTransformRepo::new(&db).insert(&row).unwrap();
        let loaded = load_active_induced(&db).unwrap();
        assert!(loaded.is_empty());
    }
}
