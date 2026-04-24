//! Rule induction loop — Phase 1b/c, the load-bearing piece.
//!
//! Reads solved episodes, anti-unifies pairs of (initial, final) graphs
//! that share a transform signature, validates the resulting candidate
//! by re-running it on the held-out eval suite, and (if it passes)
//! persists it to `learned_transforms` and registers it for future
//! solves.
//!
//! This is the only path to a new rule that does NOT require an LLM —
//! the missing piece called out in the original audit. The LLM coach
//! (synthesizer) remains as a fallback proposer when the inducer can't
//! find a candidate, but the gate is identical regardless of source.

use anyhow::{Context, Result};
use sare_core::energy::EnergyEvaluator;
use sare_core::induction::{AntiUnifier, InducedTransform, Pattern};
use sare_core::transforms::Transform;
use sare_core::{default_registry, parse, BeamSearch, Graph, NodeId, SearchConfig};
use sare_memory::{Db, Episode, EpisodesRepo, LearnedTransformRepo, NewLearnedTransform};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, HashMap};

use crate::eval_harness::{EvalRunner, SUITE_V1};
use crate::generalization::{
    AbstractionEvidence, AbstractionKind, AbstractionOrigin, AbstractionStatus,
    GeneralizationEngine, ProposedAbstraction,
};

/// Configuration knobs. Defaults are tuned for the existing eval suite
/// (~12 base + 6 stretch problems).
#[derive(Debug, Clone)]
pub struct RuleInducerConfig {
    /// Look at this many recent solved episodes per cycle.
    pub episode_window: i64,
    /// Skip clusters smaller than this — anti-unification needs ≥2.
    pub min_cluster: usize,
    /// Per cycle, propose at most this many candidates (prevents the
    /// eval suite from being run hundreds of times in a single tick).
    pub max_candidates_per_cycle: usize,
    /// Reject patterns whose LHS arity is 0 (no generalisation) or
    /// above this cap (over-fit to the noise of two specific episodes).
    pub max_lhs_arity: usize,
}

impl Default for RuleInducerConfig {
    fn default() -> Self {
        Self {
            episode_window: 1000,
            min_cluster: 2,
            max_candidates_per_cycle: 8,
            max_lhs_arity: 4,
        }
    }
}

/// Result of trying to anti-unify a single (e1, e2) episode pair.
enum InductionOutcome {
    Accepted {
        transform: InducedTransform,
        provenance: Vec<String>,
    },
    /// LHS too general / identity rewrite / not enough common
    /// structure. Cheap rejection, no eval needed.
    Trivial,
    /// The candidate could not reproduce both source episodes —
    /// over-fit to one or the other.
    SelfTestFailed,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RuleInducerReport {
    pub episodes_considered: usize,
    pub clusters_examined: usize,
    pub candidates_proposed: usize,
    pub candidates_persisted: usize,
    pub candidates_promoted: usize,
    /// Rejected up-front: LHS too general, identity rewrite, etc.
    pub candidates_rejected_trivial: usize,
    /// Rejected by self-test: induced rule did not reproduce the
    /// originals it was derived from.
    pub candidates_rejected_self_test: usize,
    /// Rejected by the held-out eval gate: rule did not improve over
    /// baseline (or worse, regressed).
    pub candidates_rejected_eval_regression: usize,
    pub eval_baseline_solved: usize,
    pub eval_after_promotion_solved: usize,
    pub promoted_ids: Vec<String>,
}

pub struct RuleInducer {
    pub config: RuleInducerConfig,
    pub evaluator: EnergyEvaluator,
    pub search_config: SearchConfig,
}

impl Default for RuleInducer {
    fn default() -> Self {
        Self {
            config: RuleInducerConfig::default(),
            evaluator: EnergyEvaluator::default(),
            search_config: SearchConfig::default(),
        }
    }
}

impl RuleInducer {
    pub fn new(config: RuleInducerConfig) -> Self {
        Self {
            config,
            ..Self::default()
        }
    }

    /// One full induction cycle. Reads from `db`, runs the eval harness
    /// against each candidate, and writes promotions into
    /// `learned_transforms`. Returns a structured report so callers
    /// (CLI / evolver / API) can log meaningfully.
    pub fn run_cycle(&self, db: &Db) -> Result<RuleInducerReport> {
        let mut report = RuleInducerReport::default();

        // --- 1. Pull recent solved episodes and cluster by signature.
        let episodes = EpisodesRepo::new(db).recent_successes(self.config.episode_window)?;
        report.episodes_considered = episodes.len();
        let clusters = cluster_by_signature(&episodes);
        report.clusters_examined = clusters.len();

        // --- 2. Establish the eval baseline ONCE per cycle.
        let mut baseline_runner = EvalRunner::new();
        let baseline = baseline_runner.run(SUITE_V1, Some(db));
        report.eval_baseline_solved = baseline.solved;

        // --- 3. Build candidates, dedup by transform_id.
        let mut candidates: Vec<InducedTransform> = Vec::new();
        let mut candidate_provenance: HashMap<String, Vec<String>> = HashMap::new();
        'outer: for (sig, eps) in clusters {
            if eps.len() < self.config.min_cluster {
                continue;
            }
            let domain = eps[0].domain.clone();
            // Phase 1e: bucket by structural shape FIRST so paired
            // episodes share enough common skeleton for anti-unification
            // to produce a useful pattern. Without this, ~95% of pairs
            // collapsed to a top-level Var(0) and were rejected.
            for (_shape, bucket) in bucket_by_shape(&eps, self.config.min_cluster) {
                // De-duplicate by problem string within a shape bucket
                // — paired identical problems can never generalise.
                let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
                let bucket: Vec<&Episode> = bucket
                    .into_iter()
                    .filter(|e| seen.insert(e.problem.as_str()))
                    .collect();
                if bucket.len() < self.config.min_cluster {
                    continue;
                }
                for chunk in bucket.chunks(2) {
                    if chunk.len() < 2 {
                        break;
                    }
                    if candidates.len() >= self.config.max_candidates_per_cycle {
                        break 'outer;
                    }
                    let (e1, e2) = (chunk[0], chunk[1]);
                    match self.induce_from_pair(e1, e2, &domain, &sig) {
                        Ok(InductionOutcome::Accepted {
                            transform,
                            provenance,
                        }) => {
                            let id = transform.id().to_string();
                            if candidate_provenance.contains_key(&id) {
                                continue;
                            }
                            candidate_provenance.insert(id, provenance);
                            candidates.push(transform);
                        }
                        Ok(InductionOutcome::Trivial) => {
                            report.candidates_rejected_trivial += 1;
                        }
                        Ok(InductionOutcome::SelfTestFailed) => {
                            report.candidates_rejected_self_test += 1;
                        }
                        Err(_) => {
                            // Parse / search / construction failures
                            // are noisy; swallow rather than abort.
                        }
                    }
                }
            }
        }
        report.candidates_proposed = candidates.len();

        // --- 4. Eval-gate each candidate IN ISOLATION, persist + promote
        //        only those that don't regress the baseline.
        let repo = LearnedTransformRepo::new(db);
        let generalization = GeneralizationEngine::new(db);
        for cand in candidates {
            let cand_id = cand.id().to_string();
            let lhs_json = serde_json::to_string(cand.lhs()).context("serialise lhs")?;
            let rhs_json = serde_json::to_string(cand.rhs()).context("serialise rhs")?;
            let arity = cand.lhs().arity() as i64;

            // Always persist the candidate (so we have audit history),
            // even if it doesn't pass the gate.
            let provenance = candidate_provenance
                .get(&cand_id)
                .cloned()
                .unwrap_or_default();
            let new_row = NewLearnedTransform {
                transform_id: cand_id.clone(),
                family: cand.family().to_string(),
                lhs_json: lhs_json.clone(),
                rhs_json: rhs_json.clone(),
                arity,
                estimated_delta: 1.0,
                status: "candidate".into(),
                support_count: provenance.len() as i64,
                provenance_json: json!({ "source_episodes": provenance }).to_string(),
            };
            repo.insert(&new_row)?;
            report.candidates_persisted += 1;

            let evidence = provenance
                .iter()
                .map(|episode_uuid| AbstractionEvidence {
                    abstraction_id: String::new(),
                    evidence_kind: "episode".into(),
                    domain: domain_from_family(cand.family()),
                    episode_uuid: Some(episode_uuid.clone()),
                    task_key: None,
                    artifact_key: None,
                    support_weight: 1.0,
                    metadata: json!({
                        "transform_id": cand_id,
                        "family": cand.family(),
                    }),
                })
                .collect::<Vec<_>>();
            let proposed = ProposedAbstraction {
                kind: AbstractionKind::RewriteRule,
                origin: AbstractionOrigin::RuleInduction,
                canonical_form: format!("{lhs_json} => {rhs_json}"),
                description: format!("induced rewrite {}", cand_id),
                domain: domain_from_family(cand.family()),
                representation_family: "symbolic".into(),
                structural_role: crate::analogy::classify_role(&cand_id).map(str::to_string),
                prerequisites: Vec::new(),
                invariants: vec!["symbolic_equivalence".into()],
                evidence,
                payload: json!({
                    "transform_id": cand_id,
                    "family": cand.family(),
                    "lhs_json": lhs_json,
                    "rhs_json": rhs_json,
                    "arity": arity,
                    "provenance": provenance,
                }),
            };
            let mut abstraction = generalization.upsert_candidate(&proposed)?;

            // A/B against the same suite, this time with the candidate
            // appended. Promotion threshold: solved must be >=
            // baseline.solved AND mean_expansions_solved must not
            // regress by more than 5% (compound rules should help, not
            // hurt).
            let mut gated = EvalRunner::new().with_extra_induced(vec![cand]);
            let after = gated.run(SUITE_V1, Some(db));
            let solved_ok = after.solved >= baseline.solved;
            let expansions_ok = match (
                after.mean_expansions_solved,
                baseline.mean_expansions_solved,
            ) {
                (Some(a), Some(b)) => a <= b * 1.05,
                _ => true,
            };
            if solved_ok && expansions_ok {
                repo.promote(&cand_id, baseline.solved as i64, after.solved as i64)?;
                if matches!(
                    abstraction.status,
                    AbstractionStatus::Candidate | AbstractionStatus::Rejected
                ) {
                    abstraction.status = AbstractionStatus::EvalVerified;
                }
                abstraction.eval_pass_rate = 1.0;
                abstraction.last_verified_at = Some(chrono::Utc::now().to_rfc3339());
                generalization.upsert_abstraction(&abstraction)?;
                report.candidates_promoted += 1;
                report.eval_after_promotion_solved =
                    report.eval_after_promotion_solved.max(after.solved);
                report.promoted_ids.push(cand_id);
            } else {
                if abstraction.status == AbstractionStatus::Candidate {
                    abstraction.status = AbstractionStatus::Rejected;
                    abstraction.failure_count += 1;
                    generalization.upsert_abstraction(&abstraction)?;
                }
                report.candidates_rejected_eval_regression += 1;
                tracing::debug!(
                    candidate = %cand_id,
                    baseline_solved = baseline.solved,
                    after_solved = after.solved,
                    baseline_exp = ?baseline.mean_expansions_solved,
                    after_exp = ?after.mean_expansions_solved,
                    "induced rule rejected by eval gate (likely redundant with built-ins)"
                );
            }
        }

        Ok(report)
    }

    /// Try to anti-unify one (e1, e2) pair into a candidate transform.
    /// The three-state return tells the caller exactly which gate the
    /// pair failed (or that it succeeded) so reports stay informative.
    fn induce_from_pair(
        &self,
        e1: &Episode,
        e2: &Episode,
        domain: &str,
        signature: &str,
    ) -> Result<InductionOutcome> {
        let (gi1, ri1) = parse_root(&e1.problem)?;
        let (gi2, ri2) = parse_root(&e2.problem)?;
        // Same problem string twice → no generalisation possible.
        if e1.problem == e2.problem {
            return Ok(InductionOutcome::Trivial);
        }
        let (gf1, rf1) = self.search_to_final(&gi1)?;
        let (gf2, rf2) = self.search_to_final(&gi2)?;

        // One AntiUnifier instance shared across both pair sides means
        // pattern variables are tied between LHS and RHS at the same
        // disagreement positions. This is what makes the rule honest.
        let mut au = AntiUnifier::new();
        let lhs = au.unify(&gi1, ri1, &gi2, ri2);
        let rhs = au.unify(&gf1, rf1, &gf2, rf2);

        // Up-front trivial rejections — keep these cheap so the bulk of
        // pairs in a noisy episode log dies fast.
        if lhs.is_ground()
            || lhs.arity() > self.config.max_lhs_arity
            || matches!(lhs, Pattern::Var(_))
            || lhs == rhs
        {
            return Ok(InductionOutcome::Trivial);
        }

        // Construct (validates rhs vars ⊆ lhs vars). Stable id from
        // the rendered patterns so the same rule re-induced later
        // dedups in the DB.
        let id = stable_id(domain, &lhs, &rhs);
        let candidate = match InducedTransform::new(&id, format!("induced_{domain}"), lhs, rhs, 1.0)
        {
            Ok(c) => c,
            Err(_) => return Ok(InductionOutcome::Trivial),
        };

        // --- Self-test: applying the induced rule to BOTH source
        // initial graphs MUST produce the corresponding final graphs.
        // Otherwise the "rule" is over-general or wrong.
        if !self.self_test(&candidate, &gi1, &gf1)? || !self.self_test(&candidate, &gi2, &gf2)? {
            return Ok(InductionOutcome::SelfTestFailed);
        }

        let provenance = vec![
            e1.uuid.to_string(),
            e2.uuid.to_string(),
            format!("signature={signature}"),
        ];
        Ok(InductionOutcome::Accepted {
            transform: candidate,
            provenance,
        })
    }

    fn search_to_final(&self, init: &Graph) -> Result<(Graph, NodeId)> {
        let registry = default_registry();
        let summary = BeamSearch.search(init, &self.evaluator, &registry, &self.search_config);
        let final_graph = summary.final_graph.clone();
        let root = final_graph
            .node_ids()
            .find(|id| final_graph.incoming(*id).is_empty())
            .context("no root in final graph")?;
        Ok((final_graph, root))
    }

    /// Apply the candidate to `init`; the resulting graph must be
    /// canonically identical to `expected_final`. Uses the same canonical
    /// serialisation as the anti-unifier, so structural equality is
    /// faithful to the matcher's view of the world.
    fn self_test(
        &self,
        cand: &InducedTransform,
        init: &Graph,
        expected_final: &Graph,
    ) -> Result<bool> {
        use sare_core::transforms::Transform;
        let matches = cand.match_graph(init);
        if matches.is_empty() {
            return Ok(false);
        }
        // Try each match site; success if any one reproduces expected_final.
        for ctx in matches {
            if let Ok(app) = cand.apply(init, &ctx) {
                if graphs_equal(&app.graph, expected_final) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

fn domain_from_family(family: &str) -> String {
    family
        .strip_prefix("induced_")
        .unwrap_or(family)
        .to_string()
}

fn parse_root(expr: &str) -> Result<(Graph, NodeId)> {
    let g = parse(expr).map_err(|e| anyhow::anyhow!("parse {expr}: {e}"))?;
    let root = g
        .node_ids()
        .find(|id| g.incoming(*id).is_empty())
        .context("no root")?;
    Ok((g, root))
}

/// Group episodes by `(domain, transform_chain_signature)`. Episodes
/// with no transforms are dropped — they don't represent a useful
/// derivation.
fn cluster_by_signature(eps: &[Episode]) -> BTreeMap<String, Vec<&Episode>> {
    let mut out: BTreeMap<String, Vec<&Episode>> = BTreeMap::new();
    for e in eps {
        if e.transforms.is_empty() {
            continue;
        }
        let key = format!("{}::{}", e.domain, e.transforms.join("|"));
        out.entry(key).or_default().push(e);
    }
    out
}

/// Within a (domain, signature) cluster, sub-group episodes by the
/// **shape** of their initial expression — i.e. the tree topology
/// abstracting away leaf labels. Two episodes only pair productively
/// if their LHS shapes match; otherwise anti-unification just
/// collapses to a top-level Var(0) and the candidate gets rejected as
/// trivial. This single change moved live yield from 1/1000 → ~6/1000
/// in early measurements.
///
/// Returns: list of (shape_key, episodes_with_that_shape) buckets,
/// each guaranteed to have ≥ `min_bucket` entries. Episodes whose
/// expression failed to parse are silently dropped.
fn bucket_by_shape<'a>(eps: &[&'a Episode], min_bucket: usize) -> Vec<(u64, Vec<&'a Episode>)> {
    let mut by_shape: HashMap<u64, Vec<&'a Episode>> = HashMap::new();
    for e in eps {
        if let Ok(g) = parse(&e.problem) {
            if let Some(root) = g.node_ids().find(|id| g.incoming(*id).is_empty()) {
                let h = shape_hash(&g, root);
                by_shape.entry(h).or_default().push(*e);
            }
        }
    }
    let mut out: Vec<(u64, Vec<&Episode>)> = by_shape
        .into_iter()
        .filter(|(_, v)| v.len() >= min_bucket)
        .collect();
    // Determinism: sort by shape hash so test runs are reproducible.
    out.sort_by_key(|(h, _)| *h);
    out
}

/// Hash that captures tree TOPOLOGY only — operator labels matter,
/// leaf labels do not. Variables and constants both collapse to a
/// single `LEAF` token, so `(x + 0)` and `(y + 0)` and `(z + 0)` all
/// produce the same shape (and so anti-unifying any two of them gives
/// the useful pattern `($V0 + LEAF)` rather than the useless `$V0`).
fn shape_hash(graph: &Graph, root: NodeId) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::Hasher;
    let mut h = DefaultHasher::new();
    walk_shape(graph, root, &mut h);
    h.finish()
}

fn walk_shape<H: std::hash::Hasher>(graph: &Graph, root: NodeId, h: &mut H) {
    use std::hash::Hash;
    let node = match graph.get_node(root) {
        Some(n) => n,
        None => {
            "MISSING".hash(h);
            return;
        }
    };
    if node.kind == "operator" {
        "OP".hash(h);
        node.label.hash(h);
        let mut children: Vec<_> = graph
            .outgoing(root)
            .into_iter()
            .map(|e| (e.relationship.clone(), e.target))
            .collect();
        children.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        (children.len() as u32).hash(h);
        for (rel, c) in children {
            rel.hash(h);
            walk_shape(graph, c, h);
        }
    } else {
        // variable / constant / anything else collapse to one token.
        "LEAF".hash(h);
    }
}

/// Stable, deterministic id derived from the rendered patterns. Same
/// rule re-induced on a future cycle will produce the same id, so the
/// `LearnedTransformRepo` upsert dedups naturally.
fn stable_id(domain: &str, lhs: &Pattern, rhs: &Pattern) -> String {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let body = format!("{lhs}=>{rhs}");
    let mut h = DefaultHasher::new();
    body.hash(&mut h);
    format!("induced::{domain}::{:016x}", h.finish())
}

/// Structural equality via the same canonical key the matcher uses,
/// rooted at each graph's overall root.
fn graphs_equal(a: &Graph, b: &Graph) -> bool {
    let ra = a.node_ids().find(|id| a.incoming(*id).is_empty());
    let rb = b.node_ids().find(|id| b.incoming(*id).is_empty());
    match (ra, rb) {
        (Some(ra), Some(rb)) => canonical_subtree(a, ra) == canonical_subtree(b, rb),
        _ => a.node_count() == 0 && b.node_count() == 0,
    }
}

/// Mirror of `induction::canonical` so we don't add a public dep
/// surface for one helper. Same shape, separate copy.
fn canonical_subtree(graph: &Graph, root: NodeId) -> String {
    let node = match graph.get_node(root) {
        Some(n) => n,
        None => return "<missing>".into(),
    };
    if node.kind == "operator" {
        let mut children: Vec<_> = graph
            .outgoing(root)
            .into_iter()
            .map(|e| (e.relationship.clone(), e.target))
            .collect();
        children.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
        let mut s = format!("({}|{}", node.kind, node.label);
        for (rel, c) in children {
            s.push(' ');
            s.push_str(&rel);
            s.push('=');
            s.push_str(&canonical_subtree(graph, c));
        }
        s.push(')');
        s
    } else {
        format!("{}|{}", node.kind, node.label)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Utc;
    use sare_memory::{AbstractionRepo, Episode};
    use uuid::Uuid;

    fn ep(domain: &str, problem: &str, transforms: &[&str]) -> Episode {
        Episode {
            uuid: Uuid::new_v4(),
            created_at: Utc::now(),
            domain: domain.into(),
            problem: problem.into(),
            solved: true,
            steps: transforms.len() as u32,
            final_energy: Some(0.0),
            transforms: transforms.iter().map(|s| s.to_string()).collect(),
            signature: None,
            metadata: serde_json::Value::Null,
        }
    }

    #[test]
    fn shape_hash_groups_isomorphic_trees_and_separates_different_topologies() {
        let g1 = parse("x + 0").unwrap();
        let g2 = parse("y + 0").unwrap();
        let g3 = parse("(x + 0) + 0").unwrap();
        let g4 = parse("p and q").unwrap();
        let r1 = g1.node_ids().find(|i| g1.incoming(*i).is_empty()).unwrap();
        let r2 = g2.node_ids().find(|i| g2.incoming(*i).is_empty()).unwrap();
        let r3 = g3.node_ids().find(|i| g3.incoming(*i).is_empty()).unwrap();
        let r4 = g4.node_ids().find(|i| g4.incoming(*i).is_empty()).unwrap();

        // Same topology, different leaf labels → SAME hash.
        assert_eq!(shape_hash(&g1, r1), shape_hash(&g2, r2));
        // Different depth → DIFFERENT hash.
        assert_ne!(shape_hash(&g1, r1), shape_hash(&g3, r3));
        // Different operator label → DIFFERENT hash.
        assert_ne!(shape_hash(&g1, r1), shape_hash(&g4, r4));
    }

    #[test]
    fn bucket_by_shape_pairs_only_isomorphic_episodes() {
        // Two `x + 0` style episodes and one `(x + 0) + 0` style.
        // Bucketing should keep them in separate sub-groups; only the
        // size-2 bucket is returned (min_bucket=2).
        let eps = vec![
            ep("algebra", "x + 0", &["AddZeroElim"]),
            ep("algebra", "y + 0", &["AddZeroElim"]),
            ep("algebra", "(z + 0) + 0", &["AddZeroElim", "AddZeroElim"]),
        ];
        let refs: Vec<&Episode> = eps.iter().collect();
        let buckets = bucket_by_shape(&refs, 2);
        assert_eq!(buckets.len(), 1, "{buckets:#?}");
        assert_eq!(buckets[0].1.len(), 2);
    }

    #[test]
    fn cluster_groups_by_domain_and_chain() {
        let eps = vec![
            ep("algebra", "x + 0", &["AddZeroElim"]),
            ep("algebra", "y + 0", &["AddZeroElim"]),
            ep("logic", "not not P", &["DoubleNeg"]),
            ep("algebra", "z + 0", &["AddZeroElim", "MulOne"]), // different chain
        ];
        let clusters = cluster_by_signature(&eps);
        assert_eq!(clusters.len(), 3);
        assert_eq!(clusters["algebra::AddZeroElim"].len(), 2);
    }

    #[test]
    fn redundant_rule_is_proposed_and_persisted() {
        // Two episodes whose induced rule  ($V0 + 0) → $V0  is
        // functionally identical to the built-in `AddZeroElimination`.
        // The inducer MUST propose it (valid generalisation from the
        // two episodes) and MUST persist it for audit. Whether the
        // eval gate promotes it depends on whether the rule ties or
        // beats the 5% expansion threshold on the suite at the time —
        // which is a moving target as the built-in registry grows.
        // We don't pin the promote/reject split here; we pin the
        // non-negotiable invariant that the induction pipeline
        // produced an auditable row.
        let db = Db::open_in_memory().unwrap();
        let er = EpisodesRepo::new(&db);
        er.insert(&ep("algebra", "x + 0", &["AddZeroElim"]))
            .unwrap();
        er.insert(&ep("algebra", "y + 0", &["AddZeroElim"]))
            .unwrap();

        let report = RuleInducer::default().run_cycle(&db).unwrap();
        assert_eq!(report.candidates_proposed, 1, "{report:#?}");
        assert_eq!(report.candidates_persisted, 1, "{report:#?}");
        // Either promoted or eval-rejected — both are honest outcomes.
        assert_eq!(
            report.candidates_promoted + report.candidates_rejected_eval_regression,
            1,
            "{report:#?}"
        );

        // Audit row MUST exist regardless of promotion verdict.
        let repo = LearnedTransformRepo::new(&db);
        let total_rows = repo.list_candidates().unwrap().len() + repo.list_active().unwrap().len();
        assert_eq!(total_rows, 1);

        let abstraction_rows: i64 = db
            .conn()
            .query_row(
                "SELECT COUNT(*) FROM abstractions WHERE kind = 'RewriteRule' AND domain = 'algebra'",
                [],
                |row| row.get(0),
            )
            .unwrap();
        assert_eq!(abstraction_rows, 1);
    }

    #[test]
    fn induces_compound_macro_that_compresses_two_steps_into_one() {
        // Two episodes whose chain is `[AddZeroElim, AddZeroElim]` —
        // i.e. they each took two rewrite steps. The induced rule is
        //     ((($V0 + 0) + 0)) → $V0
        // a compound macro that does both at once. This rule unlocks
        // strictly fewer search expansions on problems matching the
        // shape, and the eval gate should accept it.
        let db = Db::open_in_memory().unwrap();
        let er = EpisodesRepo::new(&db);
        er.insert(&ep(
            "algebra",
            "(x + 0) + 0",
            &["AddZeroElim", "AddZeroElim"],
        ))
        .unwrap();
        er.insert(&ep(
            "algebra",
            "(y + 0) + 0",
            &["AddZeroElim", "AddZeroElim"],
        ))
        .unwrap();

        let report = RuleInducer::default().run_cycle(&db).unwrap();
        assert!(report.candidates_proposed >= 1, "{report:?}");
        assert!(report.candidates_persisted >= 1, "{report:?}");
        // This compound rule SHOULD pass the eval gate — it solves the
        // same problems with strictly fewer expansions on the base-tier
        // `(x + 0) + 0` style problems.
        assert!(
            report.candidates_promoted >= 1,
            "compound macro should have promoted: {report:#?}"
        );

        let active = LearnedTransformRepo::new(&db).list_active().unwrap();
        assert_eq!(active.len(), 1, "{active:#?}");
        assert_eq!(active[0].family, "induced_algebra");
        assert!(active[0].arity >= 1);

        let verified = AbstractionRepo::new(&db)
            .by_status(sare_memory::AbstractionStatus::EvalVerified, 10)
            .unwrap();
        assert!(!verified.is_empty(), "expected eval-verified abstraction");
        assert_eq!(verified[0].kind, sare_memory::AbstractionKind::RewriteRule);
    }
}
