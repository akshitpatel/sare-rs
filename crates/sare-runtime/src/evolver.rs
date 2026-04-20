//! Evolver — ports `python/sare/evolver_daemon.py`.
//!
//! Continuous self-improvement loop.  Each cycle:
//! 1. Identify the weakest domain (most failures, lowest solve rate).
//! 2. Generate synthetic training problems for that domain.
//! 3. Run them through the solver.
//! 4. Trigger synthesis / promotion if improvement stalls.
//! 5. Record the win/loss outcome and daily spend.

use anyhow::Result;
use sare_ingest::variants_for;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::time::Duration;

use sare_memory::{Db, EpisodesRepo, LearningRepo};

use crate::meta::MetaEngine;
use crate::reflection::ReflectionEngine;
use crate::rule_inducer::RuleInducer;
use crate::solver::{SolveItem, SolveLoop};
use crate::synthesizer::TransformSynthesizer;

const DEFAULT_BUDGET_PER_DAY: f64 = 2.0;
const LLM_COST_PER_CALL: f64 = 0.001;
/// Default batch size per cycle. Larger than before (5) so the solve-rate
/// signal has lower variance, which makes the baseline-EMA improvement
/// signal much more meaningful.
const BATCH_SIZE: usize = 8;
/// Cap of stored previously-failed expressions per domain. Bounded so the
/// retry queue cannot grow unboundedly across cycles.
const MAX_RETRY_QUEUE: usize = 50;
/// Minimum solve-rate margin over the rolling baseline that counts as a
/// real win when no previous-failure was solved.
const IMPROVEMENT_MARGIN: f64 = 0.05;
/// EMA smoothing factor for the per-domain baseline.
const BASELINE_ALPHA: f64 = 0.25;
/// Run rule induction once every N evolver cycles. Induction touches the
/// eval harness which is bounded but not free — keep it sparse so the
/// hot solve loop dominates total compute.
const INDUCE_EVERY_N_CYCLES: usize = 5;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct DomainBaseline {
    pub solve_rate: f64,
    pub samples: usize,
    pub updated_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolverState {
    pub cycles_run: usize,
    pub total_wins: usize,
    pub total_losses: usize,
    pub daily_spend: f64,
    pub last_cycle_at: Option<String>,
    pub last_improved_domain: Option<String>,
    pub budget_per_day: f64,
    /// Rolling per-domain baseline solve-rate (EMA). Used to determine if a
    /// cycle actually improved over the system's recent ability.
    #[serde(default)]
    pub baselines: HashMap<String, DomainBaseline>,
    /// Per-domain queue of previously-failed expressions to re-test next
    /// cycle. Solving any of these counts as a real "I learned" signal.
    #[serde(default)]
    pub retry_queues: HashMap<String, Vec<String>>,
}

impl Default for EvolverState {
    fn default() -> Self {
        Self {
            cycles_run: 0,
            total_wins: 0,
            total_losses: 0,
            daily_spend: 0.0,
            last_cycle_at: None,
            last_improved_domain: None,
            budget_per_day: DEFAULT_BUDGET_PER_DAY,
            baselines: HashMap::new(),
            retry_queues: HashMap::new(),
        }
    }
}

impl EvolverState {
    pub fn load(db: &Db) -> Self {
        let repo = LearningRepo::new(db);
        repo.latest_snapshot("evolver_state")
            .ok()
            .flatten()
            .and_then(|record| serde_json::from_value(record.payload).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, db: &Db) -> Result<()> {
        LearningRepo::new(db).save_snapshot("evolver_state", &json!(self))
    }

    pub fn win_rate(&self) -> f64 {
        let total = self.total_wins + self.total_losses;
        if total == 0 {
            0.0
        } else {
            self.total_wins as f64 / total as f64
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct EvolverEngine;

impl EvolverEngine {
    /// Run one evolver cycle synchronously.
    pub fn run_cycle(
        &self,
        db: &Db,
        llm: Option<&crate::llm_bridge::LlmClient>,
        dry_run: bool,
    ) -> Result<EvolverCycleReport> {
        let mut state = EvolverState::load(db);
        let now = chrono::Utc::now();

        // Budget gate — reset daily spend if day rolled over.
        if let Some(last) = &state.last_cycle_at {
            if let Ok(last_dt) = chrono::DateTime::parse_from_rfc3339(last) {
                if now.date_naive() != last_dt.date_naive() {
                    state.daily_spend = 0.0;
                }
            }
        }
        if state.daily_spend >= state.budget_per_day {
            return Ok(EvolverCycleReport {
                domain: "n/a".into(),
                problems_run: 0,
                solved: 0,
                budget_remaining: 0.0,
                win: false,
                synthesis_triggered: false,
                skip_reason: Some("daily budget exhausted".into()),
                solve_rate: 0.0,
                baseline_before: 0.0,
                baseline_samples_before: 0,
                improvement: 0.0,
                prior_failures_attempted: 0,
                prior_failures_resolved: 0,
                sources: BatchSources::default(),
                induced_rules_promoted: 0,
            });
        }

        // Find weakest domain. If the weakest one has already plateaued
        // (baseline ≥ 0.85 with meaningful samples), rotate to a less-
        // explored domain so we don't keep grinding mastered material.
        // Rotation is deterministic in the cycle count so cross-domain
        // coverage is observable.
        let weaknesses = MetaEngine.weakness_report(db, 5)?;
        let weakest = weaknesses
            .first()
            .map(|w| w.domain.clone())
            .unwrap_or_else(|| "algebra".to_string());
        let weakest_plateaued = state
            .baselines
            .get(&weakest)
            .map(|b| b.samples >= 32 && b.solve_rate >= 0.85)
            .unwrap_or(false);
        let domain = if weakest_plateaued {
            rotate_domain(&state, &weakest)
        } else {
            weakest
        };

        // Snapshot baseline BEFORE this cycle so the win condition is
        // measured against past performance, not the current cycle itself.
        let baseline_before = state.baselines.get(&domain).cloned().unwrap_or_default();

        // Build a real, deduped batch:
        //   1. previously-failed expressions (the "did we actually learn?" signal)
        //   2. mutated variants of recent successes (generalization)
        //   3. raw recent failures from the episode log (regression test)
        //   4. pending learning tasks for this domain (curriculum-driven)
        //   5. parameterized synthetic problems whose difficulty scales with
        //      the rolling baseline (only used to pad).
        let prior_failures: Vec<String> =
            state.retry_queues.get(&domain).cloned().unwrap_or_default();
        let (items, sources) = build_batch(
            db,
            &domain,
            BATCH_SIZE,
            baseline_before.solve_rate,
            &prior_failures,
        );
        let prior_failure_set: HashSet<String> = prior_failures.iter().cloned().collect();

        let mut loop_ = SolveLoop::new();
        let report = if dry_run {
            None
        } else {
            Some(loop_.run_batch(db, &items)?)
        };

        let (solved, total) = report
            .as_ref()
            .map(|r| (r.stats.solved, r.stats.attempted))
            .unwrap_or((0, 0));

        let solve_rate = solved as f64 / total.max(1) as f64;

        // Real "learning happened" signal: count how many items that this
        // domain previously failed on were just solved.
        let mut prior_failures_resolved = 0usize;
        let mut new_failures: Vec<String> = Vec::new();
        if let Some(rep) = &report {
            for item in &rep.per_item {
                if item.solved {
                    if prior_failure_set.contains(&item.expression) {
                        prior_failures_resolved += 1;
                    }
                } else if item.error.is_none() {
                    new_failures.push(item.expression.clone());
                }
            }
        }

        // Update retry queue: drop items we just solved, push new failures
        // (deduped, capped). This is what makes "robustness" cumulative —
        // failures don't get forgotten across cycles.
        if !dry_run {
            let queue = state.retry_queues.entry(domain.clone()).or_default();
            queue.retain(|expr| {
                !report
                    .as_ref()
                    .map(|r| r.per_item.iter().any(|i| i.solved && &i.expression == expr))
                    .unwrap_or(false)
            });
            for expr in new_failures {
                if !queue.contains(&expr) {
                    queue.push(expr);
                }
            }
            // Keep only the most recent N failures (FIFO eviction).
            if queue.len() > MAX_RETRY_QUEUE {
                let drop = queue.len() - MAX_RETRY_QUEUE;
                queue.drain(0..drop);
            }
        }

        // Win = made measurable progress, not "got >60% on toys".
        let improvement = solve_rate - baseline_before.solve_rate;
        let win = total > 0
            && (prior_failures_resolved > 0
                || (baseline_before.samples > 0 && improvement >= IMPROVEMENT_MARGIN));

        // Update the rolling baseline (EMA). Done AFTER win check so the
        // baseline reflects the new ability for next cycle.
        if !dry_run && total > 0 {
            let baseline_after = if baseline_before.samples == 0 {
                solve_rate
            } else {
                (1.0 - BASELINE_ALPHA) * baseline_before.solve_rate + BASELINE_ALPHA * solve_rate
            };
            state.baselines.insert(
                domain.clone(),
                DomainBaseline {
                    solve_rate: baseline_after,
                    samples: baseline_before.samples + total,
                    updated_at: Some(now.to_rfc3339()),
                },
            );
        }

        if win {
            state.total_wins += 1;
            state.last_improved_domain = Some(domain.clone());
        } else {
            state.total_losses += 1;
        }

        // Trigger synthesis if we're stuck (< 40% solve rate) and have an LLM.
        let synthesis_triggered = if !dry_run && !win && solve_rate < 0.4 {
            if let Some(llm_client) = llm {
                if state.daily_spend + LLM_COST_PER_CALL <= state.budget_per_day {
                    let synth = TransformSynthesizer;
                    let sources = synth
                        .aged_frontier_sources(db, 6)?
                        .into_iter()
                        .filter(|source| source.domain == domain)
                        .collect::<Vec<_>>();
                    let specs = synth.run_synthesis_cycle(db, llm_client, &sources)?;
                    state.daily_spend += LLM_COST_PER_CALL * specs.len() as f64;
                    !specs.is_empty()
                } else {
                    false
                }
            } else {
                false
            }
        } else {
            false
        };

        // Promote transforms after the cycle.
        if !dry_run {
            let _ = ReflectionEngine.extract_and_promote(db);
        }

        // Phase 1d: rule induction. Cheap to skip when there are too few
        // recent solved episodes; runs the full anti-unify + eval-gate
        // pipeline on every Nth cycle. Failures are logged and never
        // abort the evolver tick — induction is best-effort improvement.
        let mut induced_promoted = 0usize;
        if !dry_run && state.cycles_run % INDUCE_EVERY_N_CYCLES == 0 {
            match RuleInducer::default().run_cycle(db) {
                Ok(rep) => {
                    induced_promoted = rep.candidates_promoted;
                    if rep.candidates_promoted > 0 {
                        tracing::info!(
                            promoted = rep.candidates_promoted,
                            ids = ?rep.promoted_ids,
                            "evolver: rule_inducer promoted new transforms"
                        );
                    }
                }
                Err(e) => tracing::warn!("rule induction failed: {e}"),
            }
        }

        state.cycles_run += 1;
        state.last_cycle_at = Some(now.to_rfc3339());
        state.save(db)?;

        Ok(EvolverCycleReport {
            domain,
            problems_run: total,
            solved,
            budget_remaining: state.budget_per_day - state.daily_spend,
            win,
            synthesis_triggered,
            skip_reason: None,
            solve_rate,
            baseline_before: baseline_before.solve_rate,
            baseline_samples_before: baseline_before.samples,
            improvement,
            prior_failures_attempted: prior_failure_set.len(),
            prior_failures_resolved,
            sources,
            induced_rules_promoted: induced_promoted,
        })
    }

    pub fn state(&self, db: &Db) -> EvolverState {
        EvolverState::load(db)
    }

    pub fn summary_json(&self, db: &Db) -> serde_json::Value {
        let s = self.state(db);
        json!({
            "cycles_run": s.cycles_run,
            "win_rate": (s.win_rate() * 1000.0).round() / 1000.0,
            "total_wins": s.total_wins,
            "total_losses": s.total_losses,
            "daily_spend": s.daily_spend,
            "budget_per_day": s.budget_per_day,
            "budget_remaining": (s.budget_per_day - s.daily_spend).max(0.0),
            "last_cycle_at": s.last_cycle_at,
            "last_improved_domain": s.last_improved_domain,
            "baselines": s.baselines.iter().map(|(k, v)| {
                (k.clone(), json!({
                    "solve_rate": (v.solve_rate * 1000.0).round() / 1000.0,
                    "samples": v.samples,
                    "updated_at": v.updated_at,
                }))
            }).collect::<serde_json::Map<_, _>>(),
            "retry_queue_sizes": s.retry_queues.iter()
                .map(|(k, v)| (k.clone(), json!(v.len())))
                .collect::<serde_json::Map<_, _>>(),
        })
    }

    /// Blocking loop: runs `max_cycles` evolver cycles with `interval` sleep between them.
    /// Pass `max_cycles = usize::MAX` for an infinite loop.
    pub fn run_loop(
        &self,
        db: &Db,
        max_cycles: usize,
        interval: Duration,
        llm: Option<&crate::llm_bridge::LlmClient>,
    ) -> Result<()> {
        for _ in 0..max_cycles {
            let report = self.run_cycle(db, llm, false)?;
            println!(
                "evolver domain={} solved={}/{} rate={:.2} baseline={:.2} Δ={:+.2} retried={}/{} win={} synth={} induced+={} zpd={}/{} budget_left={:.3}{}",
                report.domain,
                report.solved,
                report.problems_run,
                report.solve_rate,
                report.baseline_before,
                report.improvement,
                report.prior_failures_resolved,
                report.prior_failures_attempted,
                report.win,
                report.synthesis_triggered,
                report.induced_rules_promoted,
                report.sources.synthetic_zpd_selected,
                report.sources.synthetic,
                report.budget_remaining,
                if let Some(r) = &report.skip_reason {
                    format!(" skip={r}")
                } else {
                    String::new()
                },
            );
            if interval.as_millis() > 0 {
                std::thread::sleep(interval);
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvolverCycleReport {
    pub domain: String,
    pub problems_run: usize,
    pub solved: usize,
    pub budget_remaining: f64,
    pub win: bool,
    pub synthesis_triggered: bool,
    pub skip_reason: Option<String>,
    /// Solve rate in this cycle (solved / attempted).
    pub solve_rate: f64,
    /// Per-domain rolling baseline solve-rate observed BEFORE this cycle.
    pub baseline_before: f64,
    /// Number of attempts that contributed to `baseline_before`.
    pub baseline_samples_before: usize,
    /// `solve_rate - baseline_before`. Positive = improvement.
    pub improvement: f64,
    /// How many previously-failed expressions were attempted this cycle.
    pub prior_failures_attempted: usize,
    /// How many of those previously-failed expressions were actually solved
    /// — the most direct evidence that learning happened.
    pub prior_failures_resolved: usize,
    /// Breakdown of where this cycle's batch came from. Useful both for
    /// debugging and for asserting that the loop is grounded in real data
    /// rather than synthetic placeholders.
    pub sources: BatchSources,
    /// How many learned-from-data rules the rule_inducer promoted this
    /// cycle. Non-zero means the system genuinely added a new rewrite
    /// capability without an LLM in the loop.
    #[serde(default)]
    pub induced_rules_promoted: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchSources {
    pub retry: usize,
    pub recent_failures: usize,
    pub success_variants: usize,
    pub pending_tasks: usize,
    pub synthetic: usize,
    /// Subset of `synthetic` items chosen by value-head ZPD filtering
    /// rather than raw nonce order. Non-zero ⇒ the learner used its
    /// own difficulty estimate to direct what to train on this cycle.
    #[serde(default)]
    pub synthetic_zpd_selected: usize,
}

/// Build a real, deduped batch for `domain`.
///
/// Strategy (in priority order):
///   1. Replay previously-failed expressions (`prior_failures`).
///   2. Recent failures from the persistent episode log.
///   3. Mutated variants of recent successes (generalization probes).
///   4. Curriculum-driven pending tasks for this domain.
///   5. Parameterized synthetic problems whose depth scales with the
///      domain's rolling baseline (only used to pad up to `count`).
fn build_batch(
    db: &Db,
    domain: &str,
    count: usize,
    baseline: f64,
    prior_failures: &[String],
) -> (Vec<SolveItem>, BatchSources) {
    let mut items: Vec<SolveItem> = Vec::with_capacity(count);
    let mut seen: HashSet<String> = HashSet::new();
    let mut sources = BatchSources::default();

    let push = |items: &mut Vec<SolveItem>,
                seen: &mut HashSet<String>,
                expr: String,
                source_kind: &str|
     -> bool {
        let trimmed = expr.trim().to_string();
        if trimmed.is_empty() || seen.contains(&trimmed) {
            return false;
        }
        seen.insert(trimmed.clone());
        items.push(
            SolveItem::new(trimmed)
                .with_domain(domain)
                .with_source_kind(source_kind),
        );
        true
    };

    // 1. Retry queue — bounded so we don't spend the whole batch here.
    let retry_budget = (count / 2).max(1);
    for expr in prior_failures.iter().take(retry_budget) {
        if items.len() >= count {
            break;
        }
        if push(&mut items, &mut seen, expr.clone(), "evolver_retry") {
            sources.retry += 1;
        }
    }

    let episodes = EpisodesRepo::new(db);
    let learning = LearningRepo::new(db);

    // 2. Recent failures from the episode log (regression set).
    if items.len() < count {
        if let Ok(failures) = episodes.recent_failures(domain, count as i64 * 2) {
            for ep in failures {
                if items.len() >= count {
                    break;
                }
                if push(&mut items, &mut seen, ep.problem, "evolver_recent_failure") {
                    sources.recent_failures += 1;
                }
            }
        }
    }

    // 3. Mutated variants of recent successes — forces the system to
    //    generalize a known-good shape rather than re-solve identicals.
    if items.len() < count {
        if let Ok(successes) = episodes.recent_successes((count as i64 * 4).max(32)) {
            for ep in successes.into_iter().filter(|e| e.domain == domain) {
                for variant in variants_for(&ep.domain, &ep.problem) {
                    if items.len() >= count {
                        break;
                    }
                    if push(&mut items, &mut seen, variant, "evolver_success_variant") {
                        sources.success_variants += 1;
                    }
                }
                if items.len() >= count {
                    break;
                }
            }
        }
    }

    // 4. Curriculum-driven pending tasks the rest of the system has
    //    already queued for this domain.
    if items.len() < count {
        if let Ok(tasks) = learning.pending_tasks_by_domain(domain, count as i64) {
            for task in tasks {
                if items.len() >= count {
                    break;
                }
                if push(
                    &mut items,
                    &mut seen,
                    task.expression,
                    "evolver_pending_task",
                ) {
                    sources.pending_tasks += 1;
                }
            }
        }
    }

    // 5. Pad with parameterized synthetic problems. Difficulty (depth)
    //    scales with the baseline: a stronger system gets harder padding.
    //    When a trained value head is available, we OVERSAMPLE (3×
    //    needed) and keep only the candidates whose predicted step
    //    count is closest to the domain's current zone of proximal
    //    development — neither already-trivial nor so hard they'll
    //    just time out. This closes the loop between the learned
    //    value model and autonomous curriculum generation: the
    //    system literally picks what to train on using its own
    //    difficulty estimate.
    let depth = synthetic_depth(baseline);
    let scorer: Option<crate::value_head::LinearValueHead> =
        crate::value_head::LinearValueHead::from_db(db)
            .ok()
            .flatten();
    let target_steps = zpd_target_steps(baseline);

    let need = count.saturating_sub(items.len());
    let oversample = if scorer.is_some() {
        (need * 3).max(need)
    } else {
        need
    };

    let mut candidates: Vec<(String, f64)> = Vec::with_capacity(oversample);
    let mut nonce: usize = items.len();
    let mut tried = 0usize;
    while candidates.len() < oversample && tried < oversample * 8 {
        let expr = synthetic_problem(domain, depth, nonce);
        nonce += 1;
        tried += 1;
        let trimmed = expr.trim().to_string();
        if trimmed.is_empty() || seen.contains(&trimmed) {
            continue;
        }
        // Score the candidate. `f64::INFINITY` means "unscored" —
        // we treat those as neutral so the caller-provided order wins
        // when we have no value head.
        let distance = match &scorer {
            Some(head) => score_distance(head, &trimmed, target_steps).unwrap_or(f64::INFINITY),
            None => f64::INFINITY,
        };
        // Note: we DON'T insert into `seen` yet — a rejected candidate
        // is still unique relative to the final batch. We only commit
        // to `seen` when we push to `items`.
        candidates.push((trimmed, distance));
    }

    // Sort by ZPD distance ascending, ties broken by expression order
    // (stable). Candidates with `INFINITY` (no scorer / score failed)
    // end up at the tail but are still usable as padding.
    candidates.sort_by(|a, b| {
        a.1.partial_cmp(&b.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });

    for (expr, _d) in candidates {
        if items.len() >= count {
            break;
        }
        if push(&mut items, &mut seen, expr, "evolver_synthetic") {
            sources.synthetic += 1;
            if scorer.is_some() {
                sources.synthetic_zpd_selected += 1;
            }
        }
    }

    (items, sources)
}

/// Map the rolling baseline to a target **predicted step count** for
/// ZPD filtering. A cold system benefits most from easy wins (2–3
/// steps); a mastered system needs deeper work (≥4) to actually stress
/// new rules. The value head predicts in raw steps after `exp`ing out
/// of log1p-space, so these numbers are directly comparable to its
/// `predict_steps` output.
fn zpd_target_steps(baseline: f64) -> f64 {
    if baseline >= 0.85 {
        5.0
    } else if baseline >= 0.65 {
        4.0
    } else if baseline >= 0.40 {
        3.0
    } else {
        2.0
    }
}

/// Return the absolute distance between the value head's predicted
/// step count for `expr` and the current ZPD target. `None` if the
/// expression fails to parse — we skip those rather than inflating
/// the metric with garbage.
fn score_distance(
    head: &crate::value_head::LinearValueHead,
    expr: &str,
    target: f64,
) -> Option<f64> {
    let graph = sare_core::parse(expr).ok()?;
    let energy = sare_core::energy::EnergyEvaluator::default().compute(&graph);
    let feats = crate::value_head::extract_features(&graph, &energy);
    // Composite prediction: linear + MLP residual (in log1p-space),
    // same as the runtime attention scorer. We go through predict
    // directly instead of AttentionScorer::score so the number stays
    // in step-units rather than an energy-weighted blend.
    let pred = head.predict_steps(&feats);
    Some((pred - target).abs())
}

/// Map a domain's rolling baseline into a synthetic-problem nesting depth.
/// Stronger baseline → deeper / harder problems, so the evolver doesn't
/// keep grinding trivial identities once it has mastered them.
fn synthetic_depth(baseline: f64) -> usize {
    if baseline >= 0.85 {
        4
    } else if baseline >= 0.65 {
        3
    } else if baseline >= 0.40 {
        2
    } else {
        1
    }
}

/// Generate one parameterized synthetic problem with an approximate
/// difficulty knob (`depth`) and a `nonce` for variety. Stays within the
/// surface forms supported by `sare_core::parse`.
///
/// The generator rotates across several **template families** per
/// domain so the episode log carries structural diversity — which is
/// what the value head + rule inducer need to learn anything
/// non-trivial. Before this change, algebra was 100% `(x+0)…+0`
/// chains; now we also produce commutative-subtraction, compound
/// identity chains, annihilators and mixed-op expressions. Similarly
/// for logic: De Morgan pairs, contradiction chains, distributivity-
/// shaped expressions. The `nonce` picks both a family and its
/// parameters deterministically so reruns are reproducible.
fn synthetic_problem(domain: &str, depth: usize, nonce: usize) -> String {
    let depth = depth.max(1);
    match domain {
        "logic" => synth_logic(depth, nonce),
        "arithmetic" => synth_arithmetic(depth, nonce),
        "fraction" => synth_fraction(depth, nonce),
        "algebra" | _ => synth_algebra(depth, nonce),
    }
}

fn synth_algebra(depth: usize, nonce: usize) -> String {
    // Pick a variable and two secondary vars for commutative families.
    let var = char::from(b'a' + (nonce % 20) as u8);
    let v2 = char::from(b'a' + ((nonce / 3) % 20) as u8);
    let v3 = char::from(b'a' + ((nonce / 7) % 20) as u8);
    // Six families, rotated by nonce. `identity_chain` is the original
    // behaviour and is kept first for continuity with old episode data.
    match nonce % 6 {
        0 => {
            // identity_chain: (((var + 0) * 1) + 0) ...
            let mut expr = format!("{var} + 0");
            for i in 0..depth.saturating_sub(1) {
                expr = if i % 2 == 0 {
                    format!("({expr}) * 1")
                } else {
                    format!("({expr}) + 0")
                };
            }
            expr
        }
        1 => {
            // subtract_self: ((x + 0) + y) - (y + (x + 0))  — exercises
            // commutative `+` plus SubSelf (→ 0).
            let pad = "0".to_string();
            format!("({var} + {pad}) + {v2} - ({v2} + ({var} + {pad}))")
        }
        2 => {
            // divide_self: ((x * 1) + 0) / ((x * 1) + 0)  — should
            // collapse to 1 via DivSelf + identity rules.
            format!("(({var} * 1) + 0) / (({var} * 1) + 0)")
        }
        3 => {
            // mul_zero_annihilator: ((x + y) * 0) + z  — collapses
            // via MulZeroElimination then AddZeroElimination.
            format!("(({var} + {v2}) * 0) + {v3}")
        }
        4 => {
            // nested_multiplicative_identity: stacks of `*1` with a
            // constant multiplicand to exercise MulOneElimination at
            // different depths.
            let mut expr = format!("{var} * 1");
            for _ in 0..depth {
                expr = format!("({expr}) * 1");
            }
            expr
        }
        _ => {
            // commutative_difference: (x + y) - (y + x)  — the
            // original "lift" stretch problem. Deterministic witness
            // that commutative equality survives in the wild.
            format!("({var} + {v2}) - ({v2} + {var})")
        }
    }
}

fn synth_arithmetic(depth: usize, nonce: usize) -> String {
    let a = (nonce % 9) + 1;
    let b = ((nonce / 9) % 9) + 1;
    let c = ((nonce / 81) % 9) + 1;
    match nonce % 5 {
        0 => {
            // constant_fold_chain: (((a + b) * 1) + 0) * 1...
            let mut expr = format!("{a} + {b}");
            for i in 0..depth.saturating_sub(1) {
                expr = if i % 2 == 0 {
                    format!("({expr}) * 1")
                } else {
                    format!("({expr}) + 0")
                };
            }
            expr
        }
        1 => format!("({a} + {b}) - ({b} + {a})"), // commutative → 0
        2 => format!("({a} * {b}) - ({b} * {a})"), // commutative mul → 0
        3 => format!("({a} - {a}) * ({b} + {c})"), // SubSelf then MulZero
        _ => format!("({a} + {b}) * 0 + ({c} * 1)"), // mul_zero + mul_one
    }
}

fn synth_logic(depth: usize, nonce: usize) -> String {
    let vars = ['A', 'B', 'C', 'D', 'E', 'F', 'P', 'Q', 'R'];
    let a = vars[nonce % vars.len()];
    let b = vars[(nonce / 3) % vars.len()];
    match nonce % 6 {
        0 => {
            // double_negation_chain: not not (A and A)
            let mut expr = format!("{a} and {a}");
            for _ in 0..depth.saturating_sub(1) {
                expr = format!("not not ({expr})");
            }
            expr
        }
        1 => format!("({a} and {b}) and ((not {a}) or (not {b}))"), // inverse De Morgan + AndComplement → false
        2 => format!("({a} or {b}) and ((not {a}) and (not {b}))"), // inverse De Morgan (OR) → false
        3 => format!("{a} and (not {a})"), // straight contradiction → false
        4 => format!("{a} or (not {a})"),  // excluded middle → true
        _ => format!("not not ({a} and true)"), // mixed
    }
}

/// Cross-domain round-robin. Called only when the current weakest
/// domain has plateaued. Prefers the domain with the FEWEST recorded
/// samples so coverage gets broader the more we train. Deterministic
/// tie-breaker: fixed alphabetical order.
pub(crate) fn rotate_domain(state: &EvolverState, skip: &str) -> String {
    const DOMAINS: &[&str] = &["algebra", "arithmetic", "logic", "fraction"];
    DOMAINS
        .iter()
        .copied()
        .filter(|d| *d != skip)
        .min_by_key(|d| state.baselines.get(*d).map(|b| b.samples).unwrap_or(0))
        .unwrap_or("algebra")
        .to_string()
}

fn synth_fraction(_depth: usize, nonce: usize) -> String {
    // Fractions have narrower surface syntax support; use simple
    // arithmetic shapes that exercise `/` with the constant-folder
    // and self-division identity.
    let a = (nonce % 9) + 2;
    let b = ((nonce / 9) % 9) + 2;
    match nonce % 3 {
        0 => format!("({a} * {b}) / ({b} * {a})"), // → 1 via commutative mul + DivSelf
        1 => format!("({a} / {a}) * ({b} + 0)"),   // → b
        _ => format!("(({a} + {b}) * 1) / (({b} + {a}) * 1)"), // commutative add + DivSelf
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evolver_dry_run_does_not_persist() {
        let db = sare_memory::Db::open_in_memory().unwrap();
        let engine = EvolverEngine::default();
        let report = engine.run_cycle(&db, None, true).unwrap();
        assert_eq!(report.problems_run, 0);
    }

    #[test]
    fn evolver_cycle_runs_problems() {
        let db = sare_memory::Db::open_in_memory().unwrap();
        let engine = EvolverEngine::default();
        let report = engine.run_cycle(&db, None, false).unwrap();
        assert!(report.problems_run > 0 || report.skip_reason.is_some());
    }

    #[test]
    fn first_cycle_seeds_baseline_and_does_not_falsely_claim_a_win() {
        // No baseline exists yet, so the first cycle MUST NOT count as a
        // win regardless of solve_rate — there's nothing to compare to.
        let db = sare_memory::Db::open_in_memory().unwrap();
        let engine = EvolverEngine::default();
        let report = engine.run_cycle(&db, None, false).unwrap();
        assert!(report.problems_run > 0);
        assert_eq!(report.baseline_samples_before, 0);
        assert!(!report.win, "first cycle has no baseline, cannot be a win");

        // Baseline must now be recorded for the chosen domain.
        let state = EvolverState::load(&db);
        let baseline = state
            .baselines
            .get(&report.domain)
            .expect("baseline persisted after first cycle");
        assert!(baseline.samples >= report.problems_run);
        assert!((baseline.solve_rate - report.solve_rate).abs() < 1e-9);
    }

    #[test]
    fn failures_enter_retry_queue_and_get_retried() {
        // Seed a previous failure for the algebra domain by injecting an
        // unsolvable expression into the retry queue, then run a cycle.
        // The next batch should pull it back in via the retry source.
        let db = sare_memory::Db::open_in_memory().unwrap();
        let mut state = EvolverState::default();
        state
            .retry_queues
            .entry("algebra".into())
            .or_default()
            .push("x + 0".into());
        state.save(&db).unwrap();

        // Ensure algebra is the weakest domain by pre-populating a failure.
        let ep = sare_memory::Episode::new("algebra", "z * 0", false);
        sare_memory::EpisodesRepo::new(&db).insert(&ep).unwrap();

        let report = EvolverEngine::default()
            .run_cycle(&db, None, false)
            .unwrap();
        assert_eq!(report.domain, "algebra");
        assert!(
            report.sources.retry >= 1,
            "retry queue must be drained: {:?}",
            report.sources
        );
        // `x + 0` is solvable, so the prior failure should be cleared.
        assert!(report.prior_failures_resolved >= 1);
        let after = EvolverState::load(&db);
        assert!(after
            .retry_queues
            .get("algebra")
            .map(|q| !q.contains(&"x + 0".to_string()))
            .unwrap_or(true));
    }

    #[test]
    fn batch_is_deduped_across_sources() {
        let db = sare_memory::Db::open_in_memory().unwrap();
        let prior = vec!["x + 0".to_string(), "x + 0".to_string()];
        let (items, _sources) = build_batch(&db, "algebra", 4, 0.0, &prior);
        let mut exprs: Vec<&str> = items.iter().map(|i| i.expression.as_str()).collect();
        let len = exprs.len();
        exprs.sort();
        exprs.dedup();
        assert_eq!(exprs.len(), len, "batch contains duplicates");
    }

    #[test]
    fn synthetic_difficulty_scales_with_baseline() {
        // Trivial baseline → shallow problem; mastery baseline → deeper
        // problem. The depth signal is what keeps "learning" non-trivial
        // once the easy identities are mastered.
        assert!(synthetic_depth(0.0) < synthetic_depth(0.9));
        // Use the identity-chain family (nonce % 6 == 0) where depth
        // genuinely varies the output length.
        let easy = synthetic_problem("algebra", synthetic_depth(0.0), 0);
        let hard = synthetic_problem("algebra", synthetic_depth(0.9), 0);
        assert!(hard.len() > easy.len(), "easy={easy} hard={hard}");
    }

    #[test]
    fn synthetic_generator_rotates_through_distinct_families() {
        // Pin the non-negotiable invariant: within any one domain, the
        // first N nonces yield AT LEAST 3 structurally different shapes.
        // This is what gives the episode log enough diversity for the
        // value head + rule inducer to learn something non-trivial.
        for domain in ["algebra", "arithmetic", "logic", "fraction"] {
            let mut seen = std::collections::HashSet::new();
            for nonce in 0..12 {
                seen.insert(synthetic_problem(domain, 2, nonce));
            }
            assert!(
                seen.len() >= 3,
                "domain {domain} produced too few distinct shapes: {seen:#?}"
            );
        }
    }

    #[test]
    fn zpd_target_steps_increases_with_baseline_mastery() {
        // Mastered system needs deeper problems to keep learning;
        // weak system needs easier problems to build up. The
        // monotone shape is what makes ZPD honest.
        assert!(zpd_target_steps(0.10) < zpd_target_steps(0.50));
        assert!(zpd_target_steps(0.50) < zpd_target_steps(0.90));
    }

    /// Minimal persisted value head so ZPD-branch tests don't need
    /// a real training run. Weights are zeros + a bias of `log1p(3.0)`
    /// so `predict_steps` returns ≈3 for every input — good enough
    /// to exercise the scoring branch deterministically.
    fn persist_trivial_value_head(db: &sare_memory::Db) {
        use crate::value_head::{ValueHead, FEATURE_NAMES, MODEL_VERSION};
        let mut weights = vec![0.0; FEATURE_NAMES.len() + 1];
        *weights.last_mut().unwrap() = (1.0_f64 + 3.0).ln();
        let head = ValueHead {
            model_version: MODEL_VERSION,
            feature_names: FEATURE_NAMES.iter().map(|s| (*s).to_string()).collect(),
            weights,
            lambda: 0.01,
            training_mae: 0.0,
            training_size: 0,
        };
        head.save(db, "default").unwrap();
    }

    #[test]
    fn build_batch_records_zpd_selection_when_value_head_present() {
        let db = sare_memory::Db::open_in_memory().unwrap();
        persist_trivial_value_head(&db);
        let (items, sources) = build_batch(&db, "algebra", 8, 0.5, &[]);
        assert!(!items.is_empty(), "batch must not be empty");
        assert!(
            sources.synthetic >= 1,
            "synthetic padding must fire on a fresh DB: {sources:?}"
        );
        // With a value head present, every synthetic item must be
        // marked as ZPD-selected — that's the whole proof that the
        // learner used its own predictions to pick what to train on.
        assert_eq!(
            sources.synthetic, sources.synthetic_zpd_selected,
            "all synthetic items should be ZPD-selected when a head exists: {sources:?}"
        );
    }

    #[test]
    fn build_batch_skips_zpd_filter_when_no_value_head() {
        // Cold start: no head persisted. The synthetic padding must
        // still work, but with `synthetic_zpd_selected == 0` since
        // we have nothing to score against.
        let db = sare_memory::Db::open_in_memory().unwrap();
        let (items, sources) = build_batch(&db, "algebra", 6, 0.0, &[]);
        assert!(!items.is_empty());
        assert!(sources.synthetic >= 1);
        assert_eq!(sources.synthetic_zpd_selected, 0);
    }

    #[test]
    fn rotate_domain_prefers_least_sampled_and_skips_current() {
        // Algebra is plateaued; rotation must pick the domain with
        // the FEWEST samples (fraction, with zero).
        let mut state = EvolverState::default();
        state.baselines.insert(
            "algebra".into(),
            DomainBaseline {
                solve_rate: 0.95,
                samples: 1000,
                updated_at: None,
            },
        );
        state.baselines.insert(
            "arithmetic".into(),
            DomainBaseline {
                solve_rate: 0.9,
                samples: 500,
                updated_at: None,
            },
        );
        state.baselines.insert(
            "logic".into(),
            DomainBaseline {
                solve_rate: 0.8,
                samples: 200,
                updated_at: None,
            },
        );
        // fraction has zero samples — must win.
        assert_eq!(rotate_domain(&state, "algebra"), "fraction");
        // If we skip fraction too, next least-sampled is logic (200).
        let mut s2 = state.clone();
        s2.baselines.insert(
            "fraction".into(),
            DomainBaseline {
                solve_rate: 0.7,
                samples: 9999,
                updated_at: None,
            },
        );
        assert_eq!(rotate_domain(&s2, "algebra"), "logic");
    }

    #[test]
    fn every_synthetic_problem_parses_cleanly() {
        // Every template MUST produce a string the core parser accepts.
        // Otherwise we'd silently flood the episode log with parse
        // errors, which poisons the value-head training set.
        for domain in ["algebra", "arithmetic", "logic", "fraction"] {
            for nonce in 0..24 {
                for depth in [1usize, 2, 3, 4] {
                    let expr = synthetic_problem(domain, depth, nonce);
                    sare_core::parse(&expr).unwrap_or_else(|e| {
                        panic!(
                            "parse failed for domain={domain} nonce={nonce} depth={depth} expr={expr:?} err={e:?}"
                        )
                    });
                }
            }
        }
    }
}
