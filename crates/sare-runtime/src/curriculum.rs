use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use sare_memory::{Db, EpisodesRepo, LearningRepo, LearningTask, SourceTaskCount};

use crate::acquisition::AcquisitionPlanner;
use crate::meta::{MetaEngine, WeaknessSignal};

use crate::self_model::SelfModelSnapshot;
use crate::working_memory::{WorkingMemoryEngine, WorkingMemoryKind, WorkingMemorySnapshot};
use sare_ingest::WorldModelDelta;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum CurriculumLane {
    WeaknessRepair,        // Targets domains with low solve-rate (exploitation)
    ConceptGeneralization, // Targets recently promoted concepts (exploration)
    WorldModelUncertainty, // Targets domains with high surprise (revision)
    Retention,             // Periodic review of mastered items (stability)
}

impl CurriculumLane {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::WeaknessRepair => "weakness_repair",
            Self::ConceptGeneralization => "concept_generalization",
            Self::WorldModelUncertainty => "uncertainty_reduction",
            Self::Retention => "retention",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CurriculumTask {
    pub task: LearningTask,
    pub lane: CurriculumLane,
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CurriculumPlan {
    pub focus_domains: Vec<String>,
    pub tasks: Vec<CurriculumTask>,
    pub weakness_signals: Vec<WeaknessSignal>,
    pub lane_targets: HashMap<CurriculumLane, usize>,
    pub lane_distribution: HashMap<CurriculumLane, usize>,
    pub queue_mix: Vec<SourceTaskCount>,
    pub fallback_excluded_sources: Vec<String>,
    pub retention_throttled: bool,
}

#[derive(Debug, Clone, Default)]
pub struct CurriculumBroker;

impl CurriculumBroker {
    /// Plans the next learning cycle by allocating the compute budget across
    /// specialized lanes informed by the system's self-model and world model state.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_cycle(
        &self,
        db: &Db,
        planner: &AcquisitionPlanner,
        meta: &MetaEngine,
        self_model: &SelfModelSnapshot,
        policy: &crate::learning_policy::AutonomousQuotas,
        wm_delta: &WorldModelDelta,
        autonomy: &crate::orchestrator::AutonomyConfig,
        limit: usize,
    ) -> Result<CurriculumPlan> {
        let repo = LearningRepo::new(db);
        repo.reprioritize_learning_tasks()?;
        let recent_revision_focus = recent_revision_focus(&repo)?;
        let recent_replay_window = recent_replay_window(db, 512)?;

        let weakness_signals = meta.weakness_report(db, 5)?;
        let focus_domains: Vec<String> = weakness_signals
            .iter()
            .take(3)
            .map(|w| w.domain.clone())
            .collect();
        let mut combined_focus_domains = focus_domains.clone();
        for domain in &recent_revision_focus.domains {
            if !combined_focus_domains.iter().any(|d| d == domain) {
                combined_focus_domains.push(domain.clone());
            }
        }
        let working_memory = WorkingMemoryEngine
            .build_snapshot(
                db,
                combined_focus_domains
                    .first()
                    .map(String::as_str)
                    .unwrap_or("general"),
                None,
                12,
            )
            .unwrap_or_else(|_| WorkingMemorySnapshot::empty("general", None));

        // 1. Determine lane budgets from the explicit learning policy
        let queue_mix = repo.source_task_counts(16)?;
        let retention_backlog = queue_mix
            .iter()
            .find(|row| row.source_kind == "retention_review")
            .map(|row| row.pending)
            .unwrap_or(0);
        let exploratory_backlog: i64 = queue_mix
            .iter()
            .filter(|row| {
                matches!(
                    row.source_kind.as_str(),
                    "concept_generalization"
                        | "uncertainty_reduction"
                        | "contradiction_probe"
                        | "transfer_probe"
                )
            })
            .map(|row| row.pending)
            .sum();
        let retention_throttled = retention_backlog > exploratory_backlog.max(1) * 3;
        let budgets = compute_lane_budgets(limit, policy, autonomy, retention_throttled);
        let max_per_domain = max_tasks_per_domain(limit);

        let mut tasks = Vec::with_capacity(limit);
        let mut lane_distribution = HashMap::new();
        let lane_planner = AutonomousLanePlanner;

        // 2. Fill lanes
        for (lane, &budget) in &budgets {
            if budget == 0 {
                continue;
            }
            let before = tasks.len();
            let lane_tasks = lane_planner.fill_lane(
                db,
                planner,
                *lane,
                budget,
                self_model,
                policy,
                wm_delta,
                &working_memory,
                autonomy,
                &recent_replay_window,
            )?;
            for task in lane_tasks {
                push_unique_task_limited(&mut tasks, task, max_per_domain, &recent_replay_window);
                if tasks.len() >= limit {
                    break;
                }
            }
            lane_distribution.insert(*lane, tasks.len().saturating_sub(before));
            if tasks.len() >= limit {
                break;
            }
        }

        // 3. Global fallback: if lanes are starving, fill from general queue
        if tasks.len() < limit {
            let needed = limit - tasks.len();
            let mut pending = repo.pending_learning_tasks_excluding_sources(
                needed as i64,
                &autonomy.fallback_exclude_sources,
            )?;
            pending.sort_by(|a, b| {
                info_gain_score(
                    b,
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    &working_memory,
                )
                .partial_cmp(&info_gain_score(
                    a,
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    &working_memory,
                ))
                .unwrap_or(std::cmp::Ordering::Equal)
            });
            for task in pending {
                push_unique_task_limited(
                    &mut tasks,
                    CurriculumTask {
                        lane: lane_for_task(&task),
                        rationale: format!(
                            "global_fallback:info_gain={:.2}",
                            info_gain_score(
                                &task,
                                policy,
                                self_model,
                                wm_delta,
                                &recent_revision_focus,
                                &working_memory,
                            )
                        ),
                        task,
                    },
                    max_per_domain,
                    &recent_replay_window,
                );
                if tasks.len() >= limit {
                    break;
                }
            }
        }
        if tasks.is_empty() {
            let fallback_domains =
                supplemented_fallback_domains(&combined_focus_domains, self_model, 5);
            let mut seeded = Vec::new();
            push_ranked_acquisition_seed_tasks(
                &repo,
                &mut seeded,
                planner,
                &fallback_domains,
                CurriculumLane::WeaknessRepair,
                "acquisition_seed",
                limit,
                policy,
                self_model,
                wm_delta,
                &recent_revision_focus,
                &working_memory,
                &recent_replay_window,
            )?;
            for task in seeded {
                push_unique_task_limited(&mut tasks, task, max_per_domain, &recent_replay_window);
                if tasks.len() >= limit {
                    break;
                }
            }
        }

        if tasks.len() < limit {
            let needed = limit - tasks.len();
            let mut pending = repo.pending_learning_tasks_excluding_sources(
                needed as i64,
                &autonomy.fallback_exclude_sources,
            )?;
            pending.sort_by(|a, b| {
                info_gain_score(
                    b,
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    &working_memory,
                )
                .partial_cmp(&info_gain_score(
                    a,
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    &working_memory,
                ))
                .unwrap_or(std::cmp::Ordering::Equal)
            });
            for task in pending {
                push_unique_task(
                    &mut tasks,
                    CurriculumTask {
                        lane: lane_for_task(&task),
                        rationale: format!(
                            "global_refill:info_gain={:.2}",
                            info_gain_score(
                                &task,
                                policy,
                                self_model,
                                wm_delta,
                                &recent_revision_focus,
                                &working_memory,
                            )
                        ),
                        task,
                    },
                    &recent_replay_window,
                );
                if tasks.len() >= limit {
                    break;
                }
            }
        }

        let tasks = diversify_task_front(tasks, std::cmp::min(3, limit));

        Ok(CurriculumPlan {
            focus_domains: combined_focus_domains,
            tasks,
            weakness_signals,
            lane_targets: budgets,
            lane_distribution,
            queue_mix,
            fallback_excluded_sources: autonomy.fallback_exclude_sources.clone(),
            retention_throttled,
        })
    }
}

pub struct AutonomousLanePlanner;

impl AutonomousLanePlanner {
    #[allow(clippy::too_many_arguments)]
    fn fill_lane(
        &self,
        db: &Db,
        planner: &AcquisitionPlanner,
        lane: CurriculumLane,
        budget: usize,
        self_model: &SelfModelSnapshot,
        policy: &crate::learning_policy::AutonomousQuotas,
        wm_delta: &WorldModelDelta,
        working_memory: &WorkingMemorySnapshot,
        autonomy: &crate::orchestrator::AutonomyConfig,
        recent_replay_window: &RecentReplayWindow,
    ) -> Result<Vec<CurriculumTask>> {
        let repo = LearningRepo::new(db);
        let mut tasks = Vec::new();
        let recent_revision_focus = recent_revision_focus(&repo)?;
        let lane_domain_cap = max_tasks_per_domain(budget);

        match lane {
            CurriculumLane::WeaknessRepair => {
                let frontier_budget = explicit_frontier_budget(budget, policy.frontier_quota);
                if frontier_budget > 0 {
                    fill_from_sources_ranked(
                        &repo,
                        &mut tasks,
                        lane,
                        frontier_budget,
                        &["file_learning", "hard_problem"],
                        "frontier_budget",
                        policy,
                        self_model,
                        wm_delta,
                        &recent_revision_focus,
                        working_memory,
                        recent_replay_window,
                        lane_domain_cap,
                    )?;
                }

                // Pull from pending tasks in weak domains identified by self-model
                // and prioritized by policy weights.
                let mut domains: Vec<_> = self_model.weak_domains.iter().collect();
                domains.sort_by(|a, b| {
                    let wa = policy.domain_weights.get(&a.domain).copied().unwrap_or(0.0);
                    let wb = policy.domain_weights.get(&b.domain).copied().unwrap_or(0.0);
                    wb.partial_cmp(&wa).unwrap_or(std::cmp::Ordering::Equal)
                });

                let min_per_domain = if budget >= domains.len().saturating_mul(2) {
                    2
                } else {
                    1
                };
                for (index, domain_score) in domains.iter().enumerate() {
                    if tasks.len() >= budget {
                        break;
                    }
                    let domain_budget = ((budget as f64)
                        * policy
                            .domain_weights
                            .get(&domain_score.domain)
                            .copied()
                            .unwrap_or(0.1))
                    .round() as usize;
                    let remaining_budget = budget.saturating_sub(tasks.len());
                    let remaining_domains = domains.len().saturating_sub(index + 1);
                    let reserve_for_rest = remaining_domains.saturating_mul(min_per_domain);
                    let fair_cap = if remaining_budget > reserve_for_rest {
                        (remaining_budget - reserve_for_rest).max(min_per_domain)
                    } else {
                        min_per_domain.min(remaining_budget)
                    };
                    let requested = domain_budget
                        .max(min_per_domain)
                        .min(fair_cap)
                        .min(remaining_budget);
                    if requested == 0 {
                        continue;
                    }

                    let mut domain_tasks = repo.pending_tasks_by_domain_excluding_sources(
                        &domain_score.domain,
                        requested as i64,
                        &autonomy.fallback_exclude_sources,
                    )?;
                    domain_tasks.sort_by(|a, b| {
                        info_gain_score(
                            b,
                            policy,
                            self_model,
                            wm_delta,
                            &recent_revision_focus,
                            working_memory,
                        )
                        .partial_cmp(&info_gain_score(
                            a,
                            policy,
                            self_model,
                            wm_delta,
                            &recent_revision_focus,
                            working_memory,
                        ))
                        .unwrap_or(std::cmp::Ordering::Equal)
                    });
                    let mut added_for_domain = 0usize;
                    for task in domain_tasks {
                        if added_for_domain >= requested || tasks.len() >= budget {
                            break;
                        }
                        let before = tasks.len();
                        push_unique_task(
                            &mut tasks,
                            CurriculumTask {
                                lane: CurriculumLane::WeaknessRepair,
                                rationale: format!("weak_domain_repair:{}", domain_score.domain),
                                task,
                            },
                            recent_replay_window,
                        );
                        if tasks.len() > before {
                            added_for_domain += 1;
                        }
                    }
                    if tasks.len() >= budget {
                        break;
                    }
                }
            }
            CurriculumLane::ConceptGeneralization => {
                fill_from_sources_ranked(
                    &repo,
                    &mut tasks,
                    lane,
                    budget,
                    &["concept_generalization", "transfer_probe", "dataset"],
                    "concept_generalization",
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    working_memory,
                    recent_replay_window,
                    lane_domain_cap,
                )?;
            }
            CurriculumLane::WorldModelUncertainty => {
                fill_from_sources_ranked(
                    &repo,
                    &mut tasks,
                    lane,
                    budget,
                    &[
                        "uncertainty_reduction",
                        "contradiction_probe",
                        "grounded_review",
                    ],
                    "uncertainty_reduction",
                    policy,
                    self_model,
                    wm_delta,
                    &recent_revision_focus,
                    working_memory,
                    recent_replay_window,
                    lane_domain_cap,
                )?;
                if tasks.len() < budget
                    && (wm_delta.surprise_score > autonomy.surprise_threshold * 0.5
                        || recent_revision_focus.surprise_peak > autonomy.surprise_threshold * 0.5
                        || recent_revision_focus.contradictions > 0
                        || recent_revision_focus.weakened > 0)
                {
                    let focus_domains: Vec<String> = if !wm_delta.domains_affected.is_empty() {
                        wm_delta.domains_affected.clone()
                    } else if !recent_revision_focus.domains.is_empty() {
                        recent_revision_focus.domains.clone()
                    } else {
                        self_model
                            .weak_domains
                            .iter()
                            .take(2)
                            .map(|row| row.domain.clone())
                            .collect()
                    };
                    let focus_domains =
                        supplemented_fallback_domains(&focus_domains, self_model, 5);
                    push_ranked_acquisition_seed_tasks(
                        &repo,
                        &mut tasks,
                        planner,
                        &focus_domains,
                        CurriculumLane::WorldModelUncertainty,
                        &format!(
                            "uncertainty_reduction:recent_rev_contra={}:recent_rev_weakened={}",
                            recent_revision_focus.contradictions, recent_revision_focus.weakened
                        ),
                        budget,
                        policy,
                        self_model,
                        wm_delta,
                        &recent_revision_focus,
                        working_memory,
                        recent_replay_window,
                    )?;
                }
            }
            CurriculumLane::Retention => {
                let pending = repo.pending_tasks_by_source("retention_review", budget as i64)?;
                for task in pending {
                    push_unique_task(
                        &mut tasks,
                        CurriculumTask {
                            lane: CurriculumLane::Retention,
                            rationale: "scheduled_retention".into(),
                            task,
                        },
                        recent_replay_window,
                    );
                }
            }
        }

        Ok(tasks)
    }
}

#[derive(Debug, Clone, Default)]
struct RecentRevisionFocus {
    domains: Vec<String>,
    contradictions: usize,
    weakened: usize,
    surprise_peak: f64,
}

#[derive(Debug, Clone, Default)]
struct RecentReplayWindow {
    total_solved: usize,
    domain_counts: HashMap<String, usize>,
    source_counts: HashMap<String, usize>,
    family_counts: HashMap<String, usize>,
    canonical_counts: HashMap<String, usize>,
}

fn recent_revision_focus(repo: &LearningRepo<'_>) -> Result<RecentRevisionFocus> {
    let snapshots = repo.recent_snapshots("world_model_revision", 8)?;
    let mut focus = RecentRevisionFocus::default();

    for snapshot in snapshots {
        let summary = snapshot.payload.get("revision_summary").or_else(|| {
            snapshot
                .payload
                .get("payload")
                .and_then(|p| p.get("revision_summary"))
        });
        let delta = snapshot
            .payload
            .get("delta")
            .or_else(|| snapshot.payload.get("payload").and_then(|p| p.get("delta")));

        focus.contradictions += summary_count(summary, "contradictions_found");
        focus.weakened += summary_count(summary, "beliefs_weakened");
        focus.surprise_peak = focus.surprise_peak.max(
            snapshot
                .payload
                .get("surprise_score")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
        );

        if let Some(domains) = delta
            .and_then(|d| d.get("domains_affected"))
            .and_then(Value::as_array)
        {
            for domain in domains.iter().filter_map(Value::as_str) {
                if !focus.domains.iter().any(|d| d == domain) {
                    focus.domains.push(domain.to_string());
                }
            }
        }
    }

    Ok(focus)
}

fn recent_replay_window(db: &Db, limit: i64) -> Result<RecentReplayWindow> {
    let mut window = RecentReplayWindow::default();
    for episode in EpisodesRepo::new(db).recent_episodes(limit)? {
        if !episode.solved {
            continue;
        }
        window.total_solved += 1;
        *window
            .domain_counts
            .entry(episode.domain.clone())
            .or_insert(0usize) += 1;
        if let Some(source_kind) = episode.metadata.get("source_kind").and_then(Value::as_str) {
            *window
                .source_counts
                .entry(source_kind.to_string())
                .or_insert(0usize) += 1;
        }
        *window
            .family_counts
            .entry(expression_replay_penalty_family(
                &episode.domain,
                &episode.problem,
            ))
            .or_insert(0usize) += 1;
        *window
            .canonical_counts
            .entry(canonical_replay_label(&episode.domain, &episode.problem))
            .or_insert(0usize) += 1;
    }
    Ok(window)
}

fn summary_count(summary: Option<&Value>, key: &str) -> usize {
    summary
        .and_then(|s| s.get(key))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize
}

fn compute_lane_budgets(
    limit: usize,
    policy: &crate::learning_policy::AutonomousQuotas,
    autonomy: &crate::orchestrator::AutonomyConfig,
    retention_throttled: bool,
) -> HashMap<CurriculumLane, usize> {
    let mut retention = policy
        .lane_weights
        .get(&CurriculumLane::Retention)
        .copied()
        .unwrap_or(0.0)
        .min(autonomy.retention_max_share);
    if retention_throttled {
        retention = retention.min((autonomy.retention_max_share * 0.5).max(0.05));
    }
    let generalization = policy
        .lane_weights
        .get(&CurriculumLane::ConceptGeneralization)
        .copied()
        .unwrap_or(0.0)
        .max(autonomy.generalization_min_share);
    let uncertainty = policy
        .lane_weights
        .get(&CurriculumLane::WorldModelUncertainty)
        .copied()
        .unwrap_or(0.0)
        .max(autonomy.uncertainty_min_share);
    let mut repair = (1.0 - retention - generalization - uncertainty).max(0.0);
    let total = retention + generalization + uncertainty + repair;
    let scale = if total > 1.0 { 1.0 / total } else { 1.0 };
    retention *= scale;
    repair *= scale;
    let generalization = generalization * scale;
    let uncertainty = uncertainty * scale;

    let mut budgets = HashMap::new();
    budgets.insert(
        CurriculumLane::ConceptGeneralization,
        ((limit as f64) * generalization).round() as usize,
    );
    budgets.insert(
        CurriculumLane::WorldModelUncertainty,
        ((limit as f64) * uncertainty).round() as usize,
    );
    budgets.insert(
        CurriculumLane::Retention,
        ((limit as f64) * retention).round() as usize,
    );
    budgets.insert(
        CurriculumLane::WeaknessRepair,
        ((limit as f64) * repair).round() as usize,
    );

    let mut allocated: isize = budgets.values().copied().map(|v| v as isize).sum();
    while allocated < limit as isize {
        *budgets
            .entry(CurriculumLane::ConceptGeneralization)
            .or_default() += 1;
        allocated += 1;
    }
    while allocated > limit as isize {
        for lane in [
            CurriculumLane::Retention,
            CurriculumLane::WeaknessRepair,
            CurriculumLane::WorldModelUncertainty,
            CurriculumLane::ConceptGeneralization,
        ] {
            if let Some(value) = budgets.get_mut(&lane) {
                if *value > 0 {
                    *value -= 1;
                    allocated -= 1;
                    break;
                }
            }
        }
    }
    budgets
}

fn explicit_frontier_budget(budget: usize, frontier_quota: f64) -> usize {
    if budget == 0 {
        return 0;
    }
    let capped = frontier_quota.clamp(0.05, 0.35);
    ((budget as f64) * capped).round() as usize
}

fn fill_from_sources_ranked(
    repo: &LearningRepo<'_>,
    tasks: &mut Vec<CurriculumTask>,
    lane: CurriculumLane,
    budget: usize,
    sources: &[&str],
    rationale: &str,
    policy: &crate::learning_policy::AutonomousQuotas,
    self_model: &SelfModelSnapshot,
    wm_delta: &WorldModelDelta,
    recent_revision_focus: &RecentRevisionFocus,
    working_memory: &WorkingMemorySnapshot,
    recent_replay_window: &RecentReplayWindow,
    max_tasks_per_domain: usize,
) -> Result<()> {
    let mut candidates = Vec::new();
    let mut ranked_sources = sources.iter().copied().collect::<Vec<_>>();
    ranked_sources.sort_by(|a, b| {
        policy
            .source_expected_gain
            .get(*b)
            .copied()
            .unwrap_or(0.52)
            .partial_cmp(&policy.source_expected_gain.get(*a).copied().unwrap_or(0.52))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for source in ranked_sources {
        let pending = repo.pending_tasks_by_source(source, (budget.max(1) * 3) as i64)?;
        for task in pending {
            candidates.push(CurriculumTask {
                lane,
                rationale: format!("{rationale}:{source}"),
                task,
            });
        }
    }
    candidates.sort_by(|a, b| {
        info_gain_score(
            &b.task,
            policy,
            self_model,
            wm_delta,
            recent_revision_focus,
            working_memory,
        )
        .partial_cmp(&info_gain_score(
            &a.task,
            policy,
            self_model,
            wm_delta,
            recent_revision_focus,
            working_memory,
        ))
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    for candidate in candidates {
        if tasks.len() >= budget {
            break;
        }
        push_unique_task_limited(tasks, candidate, max_tasks_per_domain, recent_replay_window);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_ranked_acquisition_seed_tasks(
    repo: &LearningRepo<'_>,
    tasks: &mut Vec<CurriculumTask>,
    planner: &AcquisitionPlanner,
    domains: &[String],
    lane: CurriculumLane,
    rationale: &str,
    budget: usize,
    policy: &crate::learning_policy::AutonomousQuotas,
    self_model: &SelfModelSnapshot,
    wm_delta: &WorldModelDelta,
    recent_revision_focus: &RecentRevisionFocus,
    working_memory: &WorkingMemorySnapshot,
    recent_replay_window: &RecentReplayWindow,
) -> Result<()> {
    if budget == 0 {
        return Ok(());
    }
    let mut candidates = Vec::new();
    for suggestion in planner.suggestions_for_domains(domains.iter().map(String::as_str)) {
        for task in planner.heldout_tasks_for_suggestion_with_repo(repo, &suggestion)? {
            candidates.push(CurriculumTask {
                lane,
                rationale: format!("{rationale}:{}", suggestion.domain),
                task,
            });
        }
    }
    candidates.sort_by(|a, b| {
        info_gain_score(
            &b.task,
            policy,
            self_model,
            wm_delta,
            recent_revision_focus,
            working_memory,
        )
        .partial_cmp(&info_gain_score(
            &a.task,
            policy,
            self_model,
            wm_delta,
            recent_revision_focus,
            working_memory,
        ))
        .unwrap_or(std::cmp::Ordering::Equal)
    });
    let candidates = diversify_task_front(candidates, budget.min(5));
    for candidate in candidates {
        if tasks.len() >= budget {
            break;
        }
        push_unique_task_limited(
            tasks,
            candidate,
            max_tasks_per_domain(budget),
            recent_replay_window,
        );
    }
    Ok(())
}

fn push_unique_task(
    tasks: &mut Vec<CurriculumTask>,
    next: CurriculumTask,
    recent_replay_window: &RecentReplayWindow,
) {
    if tasks
        .iter()
        .any(|task| task.task.task_key == next.task.task_key)
    {
        return;
    }
    if replay_window_blocks_task(&next.task, tasks, recent_replay_window) {
        return;
    }
    tasks.push(next);
}

fn push_unique_task_limited(
    tasks: &mut Vec<CurriculumTask>,
    next: CurriculumTask,
    max_tasks_per_domain: usize,
    recent_replay_window: &RecentReplayWindow,
) {
    if tasks
        .iter()
        .any(|task| task.task.task_key == next.task.task_key)
    {
        return;
    }
    let domain_count = tasks
        .iter()
        .filter(|task| task.task.domain == next.task.domain)
        .count();
    if domain_count >= max_tasks_per_domain {
        return;
    }
    if replay_window_blocks_task(&next.task, tasks, recent_replay_window) {
        return;
    }
    tasks.push(next);
}

fn replay_window_blocks_task(
    task: &LearningTask,
    selected: &[CurriculumTask],
    recent_replay_window: &RecentReplayWindow,
) -> bool {
    if recent_replay_window.total_solved == 0 {
        return false;
    }

    let total = recent_replay_window.total_solved as f64;
    let domain_recent = recent_replay_window
        .domain_counts
        .get(&task.domain)
        .copied()
        .unwrap_or(0);
    let domain_share = domain_recent as f64 / total;
    let selected_same_domain = selected
        .iter()
        .filter(|item| item.task.domain == task.domain)
        .count();
    if domain_recent >= 96 && domain_share >= 0.60 {
        return true;
    }
    if domain_recent >= 48 && domain_share >= 0.40 && selected_same_domain >= 1 {
        return true;
    }

    let family = expression_replay_penalty_family(&task.domain, &task.expression);
    let family_recent = recent_replay_window
        .family_counts
        .get(&family)
        .copied()
        .unwrap_or(0);
    let selected_same_family = selected
        .iter()
        .filter(|item| {
            expression_replay_penalty_family(&item.task.domain, &item.task.expression) == family
        })
        .count();
    if family_recent >= 4 {
        return true;
    }
    if family_recent >= 2 && selected_same_family >= 1 {
        return true;
    }

    let canonical = canonical_replay_label(&task.domain, &task.expression);
    let canonical_recent = recent_replay_window
        .canonical_counts
        .get(&canonical)
        .copied()
        .unwrap_or(0);
    let selected_same_canonical = selected
        .iter()
        .filter(|item| {
            canonical_replay_label(&item.task.domain, &item.task.expression) == canonical
        })
        .count();
    if canonical_recent >= 2 {
        return true;
    }
    if canonical_recent >= 1 && selected_same_canonical >= 1 {
        return true;
    }

    let source_recent = recent_replay_window
        .source_counts
        .get(&task.source_kind)
        .copied()
        .unwrap_or(0);
    let source_share = source_recent as f64 / total;
    let selected_same_source = selected
        .iter()
        .filter(|item| item.task.source_kind == task.source_kind)
        .count();
    if task.source_kind == "failure_replay" && source_recent >= 24 && source_share >= 0.18 {
        return true;
    }
    if source_recent >= 160 && source_share >= 0.65 && selected_same_source >= 1 {
        return true;
    }

    false
}

fn info_gain_score(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
    self_model: &SelfModelSnapshot,
    wm_delta: &WorldModelDelta,
    recent_revision_focus: &RecentRevisionFocus,
    working_memory: &WorkingMemorySnapshot,
) -> f64 {
    let mut score = task.priority;
    if wm_delta
        .domains_affected
        .iter()
        .any(|domain| domain == &task.domain)
    {
        score += 2.0;
    }
    if recent_revision_focus
        .domains
        .iter()
        .any(|domain| domain == &task.domain)
    {
        score += 1.6;
    }
    score += self_model
        .transfer_failure_pressure
        .get(&task.domain)
        .copied()
        .unwrap_or(0.0)
        .min(1.5);
    if self_model
        .weak_domains
        .iter()
        .any(|domain| domain.domain == task.domain)
    {
        score += 0.8;
    }
    if self_model
        .unstable_beliefs
        .iter()
        .any(|belief| belief.starts_with(&format!("{}::", task.domain)))
    {
        score += 1.1;
    }
    if matches!(
        task.source_kind.as_str(),
        "uncertainty_reduction" | "contradiction_probe" | "transfer_probe"
    ) {
        score += 1.2;
    }
    score += goal_alignment_bonus(task, policy);
    score += curiosity_bonus(task, policy);
    score += abstraction_alignment_bonus(task, policy);
    score += transfer_opportunity_bonus(task, policy);
    score += source_expected_gain_bonus(task, policy, self_model);
    score += workspace_focus_bonus(task, policy);
    score += working_memory.salience_for_domain(&task.domain).min(2.0) * 0.35;
    if working_memory.kind_count_in_domain(WorkingMemoryKind::Contradiction, &task.domain) > 0
        && matches!(
            task.source_kind.as_str(),
            "uncertainty_reduction" | "contradiction_probe" | "grounded_review"
        )
    {
        score += 1.2;
    }
    if working_memory.kind_count_in_domain(WorkingMemoryKind::Hypothesis, &task.domain) > 0
        && matches!(
            task.source_kind.as_str(),
            "uncertainty_reduction" | "transfer_probe" | "concept_generalization"
        )
    {
        score += 0.8;
    }
    if let Some(generator_kind) = task
        .last_result
        .get("generator_kind")
        .and_then(Value::as_str)
    {
        if matches!(
            generator_kind,
            "hypothesis_probe"
                | "semantic_transfer_probe"
                | "cross_representation_transfer"
                | "semantic_memory_transfer"
                | "analogy_repair"
        ) {
            score += 1.0;
        }
        if generator_kind.contains("explanation") || generator_kind.contains("causal") {
            score += 0.9;
        }
    }
    if symbolic_bias_domain(&task.domain) {
        score -= 0.9;
    }
    score -= replay_family_penalty(task, policy);
    score -= symbolic_replay_penalty(task);
    score += grounded_prompt_shape_adjustment(task);
    score
}

fn source_expected_gain_bonus(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
    self_model: &SelfModelSnapshot,
) -> f64 {
    let weak_domain = self_model
        .weak_domains
        .iter()
        .find(|domain| domain.domain == task.domain)
        .map(|domain| domain.solve_rate < 0.55)
        .unwrap_or(false);
    let expected = policy
        .source_expected_gain
        .get(&task.source_kind)
        .copied()
        .unwrap_or_else(|| default_source_expected_gain(&task.source_kind));
    let mut bonus = (expected - 0.52) * 2.5;

    if task.source_kind == "failure_replay" && weak_domain {
        bonus = bonus.max(-0.15);
    }
    if matches!(
        task.source_kind.as_str(),
        "dataset" | "book" | "wikipedia" | "file_learning"
    ) && !symbolic_bias_domain(&task.domain)
    {
        bonus += 0.08;
    }

    bonus
}

fn goal_alignment_bonus(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
) -> f64 {
    let weight = policy
        .goal_weights
        .get(&task.domain)
        .copied()
        .unwrap_or(1.0);
    if weight <= 1.0 {
        0.0
    } else {
        (weight - 1.0) * 1.2
    }
}

fn curiosity_bonus(task: &LearningTask, policy: &crate::learning_policy::AutonomousQuotas) -> f64 {
    let curiosity = policy
        .curiosity_weights
        .get(&task.domain)
        .copied()
        .unwrap_or(0.0);
    (curiosity * 0.9).min(1.2)
}

fn abstraction_alignment_bonus(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
) -> f64 {
    let pressure = policy
        .abstraction_pressure
        .get(&task.domain)
        .copied()
        .unwrap_or(0.0);
    if pressure <= 0.0 {
        return 0.0;
    }
    let multiplier = if matches!(
        task.source_kind.as_str(),
        "transfer_probe" | "concept_generalization" | "grounded_review"
    ) {
        1.0
    } else {
        0.35
    };
    pressure.min(1.2) * multiplier
}

fn transfer_opportunity_bonus(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
) -> f64 {
    let pressure = policy
        .transfer_opportunity_pressure
        .get(&task.domain)
        .copied()
        .unwrap_or(0.0);
    if pressure <= 0.0 {
        return 0.0;
    }
    let task_bonus = if task.source_kind == "transfer_probe"
        || task
            .last_result
            .get("generator_kind")
            .and_then(Value::as_str)
            == Some("abstraction_transfer")
    {
        1.0
    } else {
        0.25
    };
    pressure.min(1.4) * task_bonus
}

fn workspace_focus_bonus(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
) -> f64 {
    let mut bonus = 0.0;
    if let Some(domain) = policy.workspace_focus_domain.as_deref() {
        if domain == task.domain {
            bonus += (0.25 + policy.workspace_focus_score * 0.6).min(1.1);
        }
    }
    if let Some(source_kind) = policy.workspace_focus_source.as_deref() {
        if source_kind == task.source_kind {
            bonus += 0.25;
        }
    }
    bonus
}

fn replay_family_penalty(
    task: &LearningTask,
    policy: &crate::learning_policy::AutonomousQuotas,
) -> f64 {
    let explicit_family = task
        .last_result
        .get("mutation_family")
        .and_then(Value::as_str)
        .or_else(|| {
            task.last_result
                .get("generator_kind")
                .and_then(Value::as_str)
        })
        .map(normalize_replay_penalty_label);
    let derived_family = expression_replay_penalty_family(&task.domain, &task.expression);
    let mut penalty = 0.0;
    if let Some(family) = explicit_family {
        penalty += policy
            .replay_family_penalty
            .get(&family)
            .copied()
            .unwrap_or(0.0);
        penalty += policy
            .replay_family_penalty
            .get(&format!("family::{family}"))
            .copied()
            .unwrap_or(0.0);
    }
    penalty += policy
        .replay_family_penalty
        .get(&format!("family::{derived_family}"))
        .copied()
        .unwrap_or(0.0);
    penalty += policy
        .replay_family_penalty
        .get(&format!("domain::{}", task.domain))
        .copied()
        .unwrap_or(0.0);
    penalty += policy
        .replay_family_penalty
        .get(&format!("source::{}", task.source_kind))
        .copied()
        .unwrap_or(0.0);
    penalty
}

fn default_source_expected_gain(source_kind: &str) -> f64 {
    match source_kind {
        "uncertainty_reduction" | "contradiction_probe" | "transfer_probe" => 0.68,
        "grounded_review" => 0.66,
        "dataset" | "book" | "wikipedia" | "file_learning" => 0.58,
        "failure_replay" => 0.32,
        "retention_review" => 0.40,
        "hard_problem" => 0.46,
        _ => 0.52,
    }
}

fn max_tasks_per_domain(limit: usize) -> usize {
    if limit == 0 {
        return 0;
    }
    std::cmp::max(2, ((limit as f64) * 0.35).ceil() as usize)
}

fn symbolic_replay_penalty(task: &LearningTask) -> f64 {
    let normalized = normalize_expression(&task.expression);
    if normalized.is_empty() {
        return 0.0;
    }
    let mutation_family = task
        .last_result
        .get("mutation_family")
        .and_then(Value::as_str)
        .unwrap_or("");
    let generator_kind = task
        .last_result
        .get("generator_kind")
        .and_then(Value::as_str)
        .unwrap_or("");
    let formulaic = is_formulaic_expression(&normalized);
    let mut penalty = 0.0;

    if formulaic && symbolic_bias_domain(&task.domain) {
        penalty += 1.25;
    } else if formulaic {
        penalty += 0.6;
    }
    if matches!(mutation_family, "identity" | "numeric_perturbation") {
        penalty += 0.45;
    }
    if task.attempts > 0 && task.successes >= task.attempts {
        penalty += 0.35;
    }
    if matches!(
        generator_kind,
        "concept_generalization" | "cross_representation_transfer"
    ) && formulaic
    {
        penalty += 0.25;
    }

    penalty
}

fn grounded_prompt_shape_adjustment(task: &LearningTask) -> f64 {
    if task.source_kind != "grounded_review" {
        return 0.0;
    }
    let lower = task.expression.trim().to_ascii_lowercase();
    if lower.starts_with("grounded relation check:")
        || lower.starts_with("grounded causal check:")
        || lower.starts_with("grounded procedure check:")
        || lower.starts_with("grounded concrete-case check:")
    {
        return 0.55;
    }
    if [
        "explain ",
        "describe ",
        "compare ",
        "apply this ",
        "give a real-world case ",
        "find grounded evidence ",
        "identify a concrete ",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle))
    {
        return -1.15;
    }
    0.0
}

fn lane_for_task(task: &LearningTask) -> CurriculumLane {
    match task.source_kind.as_str() {
        "retention_review" => CurriculumLane::Retention,
        "grounded_review" | "uncertainty_reduction" | "contradiction_probe" => {
            CurriculumLane::WorldModelUncertainty
        }
        "transfer_probe" | "concept_generalization" => CurriculumLane::ConceptGeneralization,
        "dataset" | "book" | "wikipedia" => CurriculumLane::WeaknessRepair,
        _ => CurriculumLane::ConceptGeneralization,
    }
}

fn symbolic_bias_domain(domain: &str) -> bool {
    matches!(
        domain,
        "mathematics" | "arithmetic" | "algebra" | "logic" | "calculus" | "set_theory"
    )
}

fn acquisition_fallback_domains(domains: &[String]) -> Vec<String> {
    let mut filtered = Vec::new();
    for domain in domains {
        if symbolic_bias_domain(domain) {
            continue;
        }
        if !filtered.iter().any(|existing| existing == domain) {
            filtered.push(domain.clone());
        }
    }
    if filtered.is_empty() {
        vec![
            "technology".to_string(),
            "knowledge".to_string(),
            "code".to_string(),
        ]
    } else {
        filtered
    }
}

fn supplemented_fallback_domains(
    domains: &[String],
    self_model: &SelfModelSnapshot,
    target_count: usize,
) -> Vec<String> {
    let mut out = acquisition_fallback_domains(domains);
    for domain in self_model
        .weak_domains
        .iter()
        .map(|row| row.domain.as_str())
        .filter(|domain| !symbolic_bias_domain(domain))
    {
        if out.iter().any(|existing| existing == domain) {
            continue;
        }
        out.push(domain.to_string());
        if out.len() >= target_count {
            break;
        }
    }
    if out.is_empty() {
        acquisition_fallback_domains(domains)
    } else {
        out
    }
}

fn expression_replay_penalty_family(domain: &str, expression: &str) -> String {
    let trimmed = expression.trim();
    let label = if let Some((prefix, _)) = trimmed.split_once(':') {
        let words = prefix.split_whitespace().count();
        if (2..=18).contains(&words) {
            prefix.trim().to_string()
        } else {
            trimmed
                .split_whitespace()
                .take(10)
                .collect::<Vec<_>>()
                .join(" ")
        }
    } else {
        trimmed
            .split_whitespace()
            .take(10)
            .collect::<Vec<_>>()
            .join(" ")
    };
    format!("{domain}::{}", normalize_replay_penalty_label(&label))
}

fn canonical_replay_label(domain: &str, expression: &str) -> String {
    format!("{domain}::{}", canonical_replay_expression(expression))
}

fn canonical_replay_expression(expression: &str) -> String {
    let mut current = expression.trim().to_string();
    for _ in 0..8 {
        let next = unwrap_replay_prompt(&current);
        if next == current {
            break;
        }
        current = next;
    }
    normalize_expression(&current)
}

fn unwrap_replay_prompt(expression: &str) -> String {
    let trimmed = expression.trim();
    if let Some(rest) = trimmed.strip_prefix("Restate this idea in different words:") {
        return rest.trim().to_string();
    }
    if let Some(rest) = trimmed.strip_prefix("Using evidence, explain why") {
        return rest.trim().to_string();
    }
    for prefix in [
        "Grounded relation check:",
        "Grounded causal check:",
        "Grounded procedure check:",
        "Grounded concrete-case check:",
        "Grounded critique check:",
    ] {
        if let Some(rest) = trimmed.strip_prefix(prefix) {
            if let Some((_, rhs)) = rest.rsplit_once(':') {
                return rhs.trim().to_string();
            }
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply the same idea to a fresh ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Apply this ") {
        if let Some((_, rhs)) = rest.split_once(" case:") {
            return rhs.trim().to_string();
        }
    }
    if let Some(rest) = trimmed.strip_prefix("Explain in words what relationship ") {
        if let Some(core) = rest.strip_suffix(" expresses") {
            return core.trim().to_string();
        }
    }
    trimmed.to_string()
}

fn normalize_replay_penalty_label(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut last_was_sep = false;
    for ch in value.chars().flat_map(char::to_lowercase) {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            last_was_sep = false;
        } else if !last_was_sep {
            out.push('_');
            last_was_sep = true;
        }
    }
    out.trim_matches('_').chars().take(72).collect()
}

fn diversify_task_front(
    mut tasks: Vec<CurriculumTask>,
    target_unique: usize,
) -> Vec<CurriculumTask> {
    if tasks.len() <= 1 || target_unique <= 1 {
        return tasks;
    }

    let available_unique = tasks
        .iter()
        .map(|task| task.task.domain.as_str())
        .collect::<HashSet<_>>()
        .len();
    let target_unique = target_unique.min(available_unique);
    if target_unique <= 1 {
        return tasks;
    }

    let mut prefix = Vec::with_capacity(target_unique);
    let mut seen = HashSet::new();
    while prefix.len() < target_unique {
        let Some(position) = tasks
            .iter()
            .position(|task| seen.insert(task.task.domain.clone()))
        else {
            break;
        };
        prefix.push(tasks.remove(position));
    }
    prefix.extend(tasks);
    prefix
}

fn normalize_expression(expression: &str) -> String {
    expression
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_ascii_lowercase()
}

fn is_formulaic_expression(expression: &str) -> bool {
    let compact = expression.trim();
    if compact.is_empty() || compact.len() > 64 {
        return false;
    }
    let has_operator = compact.contains('=')
        || compact.contains('+')
        || compact.contains('-')
        || compact.contains('*')
        || compact.contains('/')
        || compact.contains('^');
    if !has_operator {
        return false;
    }
    let alpha_tokens = compact
        .split_whitespace()
        .filter(|token| token.chars().any(|ch| ch.is_ascii_alphabetic()))
        .count();
    let long_word_tokens = compact
        .split_whitespace()
        .filter(|token| token.chars().all(|ch| ch.is_ascii_alphabetic()) && token.len() > 3)
        .count();
    let punctuation_ratio = compact
        .chars()
        .filter(|ch| !ch.is_ascii_alphanumeric() && !ch.is_ascii_whitespace())
        .count() as f64
        / compact.len() as f64;
    punctuation_ratio >= 0.08 && alpha_tokens <= 6 && long_word_tokens <= 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use sare_memory::LearningTask;
    use serde_json::Value;

    fn test_policy() -> crate::learning_policy::AutonomousQuotas {
        crate::learning_policy::AutonomousQuotas {
            domain_weights: HashMap::new(),
            lane_weights: HashMap::new(),
            source_expected_gain: HashMap::new(),
            goal_weights: HashMap::new(),
            curiosity_weights: HashMap::new(),
            abstraction_pressure: HashMap::new(),
            transfer_opportunity_pressure: HashMap::new(),
            replay_family_penalty: HashMap::new(),
            global_difficulty: 0.5,
            frontier_quota: 0.2,
            workspace_focus_domain: None,
            workspace_focus_source: None,
            workspace_focus_module: None,
            workspace_focus_score: 0.0,
        }
    }

    #[test]
    fn broker_generates_tasks_when_queue_is_empty() {
        let db = Db::open_in_memory().unwrap();
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            &db,
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
        )
        .unwrap();
        let plan = CurriculumBroker
            .plan_cycle(
                &db,
                &AcquisitionPlanner,
                &MetaEngine,
                &SelfModelSnapshot::default(),
                &policy,
                &WorldModelDelta::default(),
                &crate::orchestrator::AutonomyConfig::default(),
                4,
            )
            .unwrap();
        assert!(!plan.tasks.is_empty());
    }

    #[test]
    fn lane_mapping_works() {
        let task = LearningTask {
            task_key: "x".into(),
            domain: "mathematics".into(),
            expression: "2 + 2".into(),
            source_kind: "retention_review".into(),
            artifact_key: "a".into(),
            suite_name: "s".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        assert_eq!(lane_for_task(&task), CurriculumLane::Retention);

        let grounded = LearningTask {
            source_kind: "grounded_review".into(),
            ..task.clone()
        };
        assert_eq!(
            lane_for_task(&grounded),
            CurriculumLane::WorldModelUncertainty
        );

        let contradiction = LearningTask {
            source_kind: "contradiction_probe".into(),
            ..task.clone()
        };
        assert_eq!(
            lane_for_task(&contradiction),
            CurriculumLane::WorldModelUncertainty
        );

        let transfer = LearningTask {
            source_kind: "transfer_probe".into(),
            ..task.clone()
        };
        assert_eq!(
            lane_for_task(&transfer),
            CurriculumLane::ConceptGeneralization
        );

        let dataset = LearningTask {
            source_kind: "dataset".into(),
            ..task
        };
        assert_eq!(lane_for_task(&dataset), CurriculumLane::WeaknessRepair);
    }

    #[test]
    fn plan_cycle_deduplicates_tasks_selected_by_multiple_lanes() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);
        let shared = LearningTask {
            task_key: "shared::logic".into(),
            domain: "logic".into(),
            expression: "a or (not a)".into(),
            source_kind: "concept_generalization".into(),
            artifact_key: "promotion::logic::double_negation".into(),
            suite_name: "concepts".into(),
            priority: 10.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        repo.upsert_learning_task(&shared).unwrap();

        let mut self_model = SelfModelSnapshot::default();
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "logic".into(),
                solve_rate: 0.2,
                pending_tasks: 1,
                unstable_concept_count: 0,
                priority: 1.0,
            });
        let policy = crate::learning_policy::LearningDirector::compute_policy(
            &db,
            &self_model,
            &WorldModelDelta::default(),
        )
        .unwrap();

        let plan = CurriculumBroker
            .plan_cycle(
                &db,
                &AcquisitionPlanner,
                &MetaEngine,
                &self_model,
                &policy,
                &WorldModelDelta::default(),
                &crate::orchestrator::AutonomyConfig::default(),
                4,
            )
            .unwrap();

        let shared_count = plan
            .tasks
            .iter()
            .filter(|task| task.task.task_key == "shared::logic")
            .count();
        assert_eq!(shared_count, 1);
    }

    #[test]
    fn info_gain_uses_working_memory_pressure() {
        let task = LearningTask {
            task_key: "chem::probe".into(),
            domain: "chemistry".into(),
            expression: "PV = nRT".into(),
            source_kind: "uncertainty_reduction".into(),
            artifact_key: "a".into(),
            suite_name: "s".into(),
            priority: 0.5,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let baseline = info_gain_score(
            &task,
            &test_policy(),
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &WorkingMemorySnapshot::empty("chemistry", None),
        );
        let working_memory = WorkingMemorySnapshot {
            generated_at: chrono::Utc::now(),
            focus_domain: "chemistry".into(),
            focus_expression: None,
            items: vec![crate::working_memory::WorkingMemoryItem {
                kind: WorkingMemoryKind::Contradiction,
                domain: "chemistry".into(),
                key: "chem::conflict".into(),
                summary: "belief_tension".into(),
                salience: 2.0,
                source: "test".into(),
            }],
            active_beliefs: 0,
            active_hypotheses: 0,
            active_contradictions: 1,
            active_causal_links: 0,
            total_salience: 2.0,
        };
        let boosted = info_gain_score(
            &task,
            &test_policy(),
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &working_memory,
        );
        assert!(boosted > baseline);
    }

    #[test]
    fn explicit_frontier_budget_caps_frontier_pressure() {
        assert_eq!(explicit_frontier_budget(0, 0.9), 0);
        assert_eq!(explicit_frontier_budget(10, 0.9), 4);
        assert_eq!(explicit_frontier_budget(10, 0.1), 1);
    }

    #[test]
    fn info_gain_penalizes_formulaic_symbolic_replay() {
        let formulaic = LearningTask {
            task_key: "math-repeat".into(),
            domain: "mathematics".into(),
            expression: "PV = nRT".into(),
            source_kind: "concept_generalization".into(),
            artifact_key: "math-repeat".into(),
            suite_name: "repeat".into(),
            priority: 2.8,
            heldout: true,
            status: "pending".into(),
            attempts: 2,
            successes: 2,
            last_result: serde_json::json!({
                "mutation_family": "identity",
                "generator_kind": "concept_generalization",
            }),
        };
        let grounded = LearningTask {
            task_key: "grounded".into(),
            domain: "technology".into(),
            expression: "ownership prevents mutable aliasing".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "grounded".into(),
            suite_name: "grounded".into(),
            priority: 2.2,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        let score_formulaic = info_gain_score(
            &formulaic,
            &test_policy(),
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &WorkingMemorySnapshot::empty("general", None),
        );
        let score_grounded = info_gain_score(
            &grounded,
            &test_policy(),
            &SelfModelSnapshot::default(),
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &WorkingMemorySnapshot::empty("general", None),
        );

        assert!(score_grounded > score_formulaic);
    }

    #[test]
    fn info_gain_prefers_grounded_work_over_failure_replay() {
        let grounded = LearningTask {
            task_key: "grounded".into(),
            domain: "biology".into(),
            expression: "Describe how a membrane controls diffusion".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "grounded".into(),
            suite_name: "s".into(),
            priority: 1.5,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let replay = LearningTask {
            task_key: "replay".into(),
            domain: "biology".into(),
            expression: "PV = nRT".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "replay".into(),
            suite_name: "s".into(),
            priority: 1.5,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        let mut self_model = SelfModelSnapshot::default();
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "biology".into(),
                solve_rate: 0.72,
                pending_tasks: 0,
                unstable_concept_count: 0,
                priority: 1.0,
            });

        let grounded_score = info_gain_score(
            &grounded,
            &test_policy(),
            &self_model,
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &WorkingMemorySnapshot::empty("biology", None),
        );
        let replay_score = info_gain_score(
            &replay,
            &test_policy(),
            &self_model,
            &WorldModelDelta::default(),
            &RecentRevisionFocus::default(),
            &WorkingMemorySnapshot::empty("biology", None),
        );

        assert!(grounded_score > replay_score);
    }

    #[test]
    fn domain_cap_limits_monoculture_when_alternatives_exist() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);

        for idx in 0..5 {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("math::{idx}"),
                domain: "mathematics".into(),
                expression: format!("x + {idx}"),
                source_kind: "failure_replay".into(),
                artifact_key: format!("math::{idx}"),
                suite_name: "test".into(),
                priority: 2.0,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        for idx in 0..3 {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("bio::{idx}"),
                domain: "biology".into(),
                expression: format!("membrane process {idx}"),
                source_kind: "grounded_review".into(),
                artifact_key: format!("bio::{idx}"),
                suite_name: "test".into(),
                priority: 1.9,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        let mut self_model = SelfModelSnapshot::default();
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "biology".into(),
                solve_rate: 0.65,
                pending_tasks: 3,
                unstable_concept_count: 0,
                priority: 1.0,
            });
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "mathematics".into(),
                solve_rate: 0.70,
                pending_tasks: 5,
                unstable_concept_count: 0,
                priority: 1.0,
            });

        let policy = crate::learning_policy::LearningDirector::compute_policy(
            &db,
            &self_model,
            &WorldModelDelta::default(),
        )
        .unwrap();
        let plan = CurriculumBroker
            .plan_cycle(
                &db,
                &AcquisitionPlanner,
                &MetaEngine,
                &self_model,
                &policy,
                &WorldModelDelta::default(),
                &crate::orchestrator::AutonomyConfig::default(),
                6,
            )
            .unwrap();

        let math_count = plan
            .tasks
            .iter()
            .filter(|task| task.task.domain == "mathematics")
            .count();
        let biology_count = plan
            .tasks
            .iter()
            .filter(|task| task.task.domain == "biology")
            .count();

        assert!(math_count <= max_tasks_per_domain(6));
        assert!(biology_count >= 2);
    }

    #[test]
    fn weakness_repair_reserves_room_for_multiple_weak_domains() {
        let db = Db::open_in_memory().unwrap();
        let repo = LearningRepo::new(&db);

        for idx in 0..6 {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("math-heavy::{idx}"),
                domain: "mathematics".into(),
                expression: format!("x + {idx}"),
                source_kind: "dataset".into(),
                artifact_key: format!("math-heavy::{idx}"),
                suite_name: "weakness".into(),
                priority: 3.0,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }
        for idx in 0..3 {
            repo.upsert_learning_task(&LearningTask {
                task_key: format!("bio-weak::{idx}"),
                domain: "biology".into(),
                expression: format!("membrane evidence {idx}"),
                source_kind: "dataset".into(),
                artifact_key: format!("bio-weak::{idx}"),
                suite_name: "weakness".into(),
                priority: 2.5,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            })
            .unwrap();
        }

        let mut self_model = SelfModelSnapshot::default();
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "mathematics".into(),
                solve_rate: 0.25,
                pending_tasks: 6,
                unstable_concept_count: 0,
                priority: 1.0,
            });
        self_model
            .weak_domains
            .push(crate::self_model::DomainScore {
                domain: "biology".into(),
                solve_rate: 0.20,
                pending_tasks: 3,
                unstable_concept_count: 0,
                priority: 1.0,
            });

        let mut policy = test_policy();
        policy.domain_weights.insert("mathematics".into(), 0.95);
        policy.domain_weights.insert("biology".into(), 0.05);

        let tasks = AutonomousLanePlanner
            .fill_lane(
                &db,
                &AcquisitionPlanner,
                CurriculumLane::WeaknessRepair,
                4,
                &self_model,
                &policy,
                &WorldModelDelta::default(),
                &WorkingMemorySnapshot::empty("general", None),
                &crate::orchestrator::AutonomyConfig::default(),
                &RecentReplayWindow::default(),
            )
            .unwrap();

        let math_count = tasks
            .iter()
            .filter(|task| task.task.domain == "mathematics")
            .count();
        let biology_count = tasks
            .iter()
            .filter(|task| task.task.domain == "biology")
            .count();

        assert_eq!(tasks.len(), 4);
        assert!(math_count <= 2);
        assert!(biology_count >= 1);
    }

    #[test]
    fn goal_weight_boosts_otherwise_equal_task() {
        let self_model = SelfModelSnapshot::default();
        let wm_delta = WorldModelDelta::default();
        let working_memory = WorkingMemorySnapshot::empty("general", None);
        let recent_focus = RecentRevisionFocus::default();
        let mut policy = test_policy();
        policy.goal_weights.insert("physics".into(), 1.6);

        let neutral = LearningTask {
            task_key: "neutral".into(),
            domain: "chemistry".into(),
            expression: "chemistry relation".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "neutral".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let goal = LearningTask {
            task_key: "goal".into(),
            domain: "physics".into(),
            expression: "physics relation".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "goal".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        assert!(
            info_gain_score(
                &goal,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            ) > info_gain_score(
                &neutral,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            )
        );
    }

    #[test]
    fn workspace_focus_bonus_applies_to_matching_domain() {
        let self_model = SelfModelSnapshot::default();
        let wm_delta = WorldModelDelta::default();
        let working_memory = WorkingMemorySnapshot::empty("general", None);
        let recent_focus = RecentRevisionFocus::default();
        let mut policy = test_policy();
        policy.workspace_focus_domain = Some("technology".into());
        policy.workspace_focus_score = 0.8;

        let focused = LearningTask {
            task_key: "focused".into(),
            domain: "technology".into(),
            expression: "technology relation".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "focused".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let other = LearningTask {
            task_key: "other".into(),
            domain: "history".into(),
            expression: "history relation".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "other".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        assert!(
            info_gain_score(
                &focused,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            ) > info_gain_score(
                &other,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            )
        );
    }

    #[test]
    fn acquisition_fallback_domains_skip_symbolic_only_focus() {
        let domains = vec!["logic".to_string(), "algebra".to_string()];
        assert_eq!(
            acquisition_fallback_domains(&domains),
            vec![
                "technology".to_string(),
                "knowledge".to_string(),
                "code".to_string()
            ]
        );
    }

    #[test]
    fn acquisition_fallback_domains_preserve_non_symbolic_focus() {
        let domains = vec![
            "logic".to_string(),
            "technology".to_string(),
            "knowledge".to_string(),
            "technology".to_string(),
        ];
        assert_eq!(
            acquisition_fallback_domains(&domains),
            vec!["technology".to_string(), "knowledge".to_string()]
        );
    }

    #[test]
    fn diversify_task_front_promotes_unique_domains_first() {
        let make_task = |key: &str, domain: &str| CurriculumTask {
            task: LearningTask {
                task_key: key.into(),
                domain: domain.into(),
                expression: format!("{domain} prompt"),
                source_kind: "grounded_review".into(),
                artifact_key: format!("artifact::{key}"),
                suite_name: "test".into(),
                priority: 1.0,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            },
            lane: CurriculumLane::WorldModelUncertainty,
            rationale: "test".into(),
        };

        let diversified = diversify_task_front(
            vec![
                make_task("tech-1", "technology"),
                make_task("tech-2", "technology"),
                make_task("tech-3", "technology"),
                make_task("knowledge-1", "knowledge"),
                make_task("code-1", "code"),
            ],
            3,
        );

        let front_domains: Vec<_> = diversified
            .iter()
            .take(3)
            .map(|task| task.task.domain.clone())
            .collect();
        assert_eq!(
            front_domains,
            vec![
                "technology".to_string(),
                "knowledge".to_string(),
                "code".to_string()
            ]
        );
    }

    #[test]
    fn diversify_task_front_keeps_single_domain_batches_stable() {
        let make_task = |key: &str| CurriculumTask {
            task: LearningTask {
                task_key: key.into(),
                domain: "technology".into(),
                expression: format!("{key} prompt"),
                source_kind: "grounded_review".into(),
                artifact_key: format!("artifact::{key}"),
                suite_name: "test".into(),
                priority: 1.0,
                heldout: false,
                status: "pending".into(),
                attempts: 0,
                successes: 0,
                last_result: Value::Null,
            },
            lane: CurriculumLane::WorldModelUncertainty,
            rationale: "test".into(),
        };

        let original = vec![make_task("a"), make_task("b"), make_task("c")];
        let diversified = diversify_task_front(original.clone(), 3);
        let original_keys: Vec<_> = original
            .into_iter()
            .map(|task| task.task.task_key)
            .collect();
        let diversified_keys: Vec<_> = diversified
            .into_iter()
            .map(|task| task.task.task_key)
            .collect();
        assert_eq!(diversified_keys, original_keys);
    }

    #[test]
    fn supplemented_fallback_domains_expands_narrow_focus_with_more_weak_domains() {
        let self_model = SelfModelSnapshot {
            weak_domains: vec![
                crate::self_model::DomainScore {
                    domain: "knowledge".into(),
                    solve_rate: 0.8,
                    pending_tasks: 0,
                    unstable_concept_count: 0,
                    priority: 1.0,
                },
                crate::self_model::DomainScore {
                    domain: "chemistry".into(),
                    solve_rate: 0.78,
                    pending_tasks: 0,
                    unstable_concept_count: 0,
                    priority: 1.0,
                },
                crate::self_model::DomainScore {
                    domain: "physics".into(),
                    solve_rate: 0.7,
                    pending_tasks: 0,
                    unstable_concept_count: 0,
                    priority: 1.0,
                },
                crate::self_model::DomainScore {
                    domain: "technology".into(),
                    solve_rate: 0.75,
                    pending_tasks: 0,
                    unstable_concept_count: 0,
                    priority: 1.0,
                },
            ],
            ..SelfModelSnapshot::default()
        };

        let domains = supplemented_fallback_domains(
            &["knowledge".to_string(), "chemistry".to_string()],
            &self_model,
            4,
        );
        assert_eq!(domains.len(), 4);
        assert_eq!(domains[0], "knowledge");
        assert_eq!(domains[1], "chemistry");
        assert!(domains.contains(&"physics".to_string()));
        assert!(domains.contains(&"technology".to_string()));
    }

    #[test]
    fn replay_family_penalty_applies_domain_source_and_expression_family_keys() {
        let mut policy = test_policy();
        policy
            .replay_family_penalty
            .insert("domain::knowledge".into(), 0.5);
        policy
            .replay_family_penalty
            .insert("source::dataset".into(), 0.25);
        policy
            .replay_family_penalty
            .insert("family::knowledge::grounded_causal_check".into(), 0.75);

        let task = LearningTask {
            task_key: "k".into(),
            domain: "knowledge".into(),
            expression: "Grounded causal check: In knowledge, identify one concrete cause -> effect link and cite the supporting evidence".into(),
            source_kind: "dataset".into(),
            artifact_key: "a".into(),
            suite_name: "s".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };

        assert!((replay_family_penalty(&task, &policy) - 1.5).abs() < 1e-9);
    }

    #[test]
    fn replay_window_hard_cap_blocks_hot_family() {
        let task = LearningTask {
            task_key: "hot".into(),
            domain: "knowledge".into(),
            expression: "Grounded causal check: In knowledge, identify one concrete cause -> effect link and cite the supporting evidence".into(),
            source_kind: "grounded_review".into(),
            artifact_key: "a".into(),
            suite_name: "s".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let recent = RecentReplayWindow {
            total_solved: 128,
            family_counts: HashMap::from([(
                expression_replay_penalty_family(&task.domain, &task.expression),
                6usize,
            )]),
            canonical_counts: HashMap::from([(
                canonical_replay_label(&task.domain, &task.expression),
                6usize,
            )]),
            ..RecentReplayWindow::default()
        };
        assert!(replay_window_blocks_task(&task, &[], &recent));
    }

    #[test]
    fn replay_window_blocks_dominant_failure_replay_source() {
        let task = LearningTask {
            task_key: "replay".into(),
            domain: "chemistry".into(),
            expression: "Explain how pressure, volume, temperature, and amount of gas constrain the same physical state".into(),
            source_kind: "failure_replay".into(),
            artifact_key: "a".into(),
            suite_name: "s".into(),
            priority: 1.0,
            heldout: false,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: Value::Null,
        };
        let recent = RecentReplayWindow {
            total_solved: 200,
            source_counts: HashMap::from([("failure_replay".into(), 80usize)]),
            ..RecentReplayWindow::default()
        };
        assert!(replay_window_blocks_task(&task, &[], &recent));
    }

    #[test]
    fn transfer_opportunity_pressure_boosts_matching_transfer_probe() {
        let self_model = SelfModelSnapshot::default();
        let wm_delta = WorldModelDelta::default();
        let working_memory = WorkingMemorySnapshot::empty("general", None);
        let recent_focus = RecentRevisionFocus::default();
        let mut policy = test_policy();
        policy
            .transfer_opportunity_pressure
            .insert("technology".into(), 1.1);

        let focused = LearningTask {
            task_key: "focused-transfer".into(),
            domain: "technology".into(),
            expression: "Grounded relation check: technology claim".into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "focused".into(),
            suite_name: "abstraction_transfer::algebra::technology".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: serde_json::json!({
                "generator_kind": "abstraction_transfer",
                "mutation_family": "abstraction_transfer",
            }),
        };
        let other = LearningTask {
            task_key: "other-transfer".into(),
            domain: "physics".into(),
            expression: "Grounded relation check: physics claim".into(),
            source_kind: "transfer_probe".into(),
            artifact_key: "other".into(),
            suite_name: "test".into(),
            priority: 1.0,
            heldout: true,
            status: "pending".into(),
            attempts: 0,
            successes: 0,
            last_result: serde_json::json!({
                "generator_kind": "abstraction_transfer",
                "mutation_family": "abstraction_transfer",
            }),
        };

        assert!(
            info_gain_score(
                &focused,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            ) > info_gain_score(
                &other,
                &policy,
                &self_model,
                &wm_delta,
                &recent_focus,
                &working_memory
            )
        );
    }
}
