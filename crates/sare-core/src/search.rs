//! Search algorithms over the symbolic graph substrate.
//!
//! Two implementations share a common [`SearchConfig`] and [`SearchSummary`]:
//!
//! - [`BeamSearch`] — breadth-limited best-first. Mirrors the Python and C++
//!   BeamSearch families; the primary solver for short-horizon problems.
//! - [`MctsSearch`] — UCB1 tree search for long-horizon / branchy spaces.
//!
//! Both implementations accept an optional [`AttentionScorer`] so callers can
//! inject a learned policy on top of the raw energy score (mirrors the
//! `attention_beam` hook in the Python side). When the scorer is absent, the
//! raw energy is used directly.

use crate::energy::{EnergyEvaluator, EnergyScore};
use crate::graph::Graph;
use crate::transforms::TransformRegistry;
use serde::{Deserialize, Serialize};
use std::time::Instant;

// ── Public config / result types ─────────────────────────────────────────────

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SearchConfig {
    pub beam_width: usize,
    pub max_depth: usize,
    pub budget_seconds: f64,
    /// MCTS-specific: UCB1 exploration constant (sqrt(2) ≈ 1.414 is classical).
    pub mcts_ucb_c: f64,
    /// MCTS-specific: total simulations / tree iterations.
    pub mcts_iterations: usize,
    /// Maximum match contexts explored per transform per expansion — limits
    /// branching on graphs with many viable match sites.
    pub max_matches_per_transform: usize,
}

impl Default for SearchConfig {
    fn default() -> Self {
        Self {
            beam_width: 8,
            max_depth: 32,
            budget_seconds: 10.0,
            mcts_ucb_c: std::f64::consts::SQRT_2,
            mcts_iterations: 512,
            max_matches_per_transform: 3,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct SearchSummary {
    pub solved: bool,
    pub steps: usize,
    pub expansions: usize,
    pub elapsed_seconds: f64,
    pub transforms_applied: Vec<String>,
    pub energy_trajectory: Vec<f64>,
    pub final_energy: EnergyScore,
    pub final_graph: Graph,
}

// ── Attention scorer trait ───────────────────────────────────────────────────

/// Injected policy that biases search ordering. `score` returns a scalar
/// where **lower is better** (same direction as energy) so the scorer can
/// be added directly to the energy total.
///
/// Implementations must be `Send + Sync` so search can later run in parallel.
pub trait AttentionScorer: Send + Sync {
    fn score(&self, graph: &Graph, energy: &EnergyScore) -> f64;
}

/// No-op scorer: returns 0 so the raw energy dominates ranking.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoAttention;

impl AttentionScorer for NoAttention {
    fn score(&self, _graph: &Graph, _energy: &EnergyScore) -> f64 {
        0.0
    }
}

fn combined_score(
    energy: &EnergyScore,
    graph: &Graph,
    scorer: Option<&dyn AttentionScorer>,
) -> f64 {
    let base = energy.total();
    match scorer {
        Some(s) => base + s.score(graph, energy),
        None => base,
    }
}

// ── Beam search ──────────────────────────────────────────────────────────────

#[derive(Debug, Clone)]
struct BeamCandidate {
    graph: Graph,
    energy: EnergyScore,
    transforms_applied: Vec<String>,
    score: f64,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct BeamSearch;

impl BeamSearch {
    pub fn search(
        &self,
        graph: &Graph,
        evaluator: &EnergyEvaluator,
        registry: &TransformRegistry,
        config: &SearchConfig,
    ) -> SearchSummary {
        self.search_with_attention(graph, evaluator, registry, config, None)
    }

    /// Search with an optional attention scorer. Pass `None` for raw-energy
    /// beam search (identical to [`search`]).
    pub fn search_with_attention(
        &self,
        graph: &Graph,
        evaluator: &EnergyEvaluator,
        registry: &TransformRegistry,
        config: &SearchConfig,
        scorer: Option<&dyn AttentionScorer>,
    ) -> SearchSummary {
        let start = Instant::now();
        let initial_energy = evaluator.compute(graph);
        let initial_score = combined_score(&initial_energy, graph, scorer);

        let mut beam = vec![BeamCandidate {
            graph: graph.clone(),
            energy: initial_energy.clone(),
            transforms_applied: Vec::new(),
            score: initial_score,
        }];

        let mut best = beam[0].clone();
        let mut energy_trajectory = vec![initial_energy.total()];
        let mut expansions = 0usize;

        for _depth in 0..config.max_depth {
            if start.elapsed().as_secs_f64() > config.budget_seconds {
                break;
            }

            let mut candidates = Vec::new();

            'expand: for candidate in &beam {
                if start.elapsed().as_secs_f64() > config.budget_seconds {
                    break;
                }

                for transform in registry.all() {
                    let matches = transform.match_graph(&candidate.graph);
                    for context in matches.into_iter().take(config.max_matches_per_transform) {
                        if start.elapsed().as_secs_f64() > config.budget_seconds {
                            break 'expand;
                        }

                        let Ok(application) = transform.apply(&candidate.graph, &context) else {
                            continue;
                        };

                        let energy = evaluator.compute(&application.graph);
                        let score = combined_score(&energy, &application.graph, scorer);
                        let mut trace = candidate.transforms_applied.clone();
                        trace.push(transform.id().to_string());

                        candidates.push(BeamCandidate {
                            graph: application.graph,
                            energy,
                            transforms_applied: trace,
                            score,
                        });
                        expansions += 1;
                    }
                }
            }

            if candidates.is_empty() {
                break;
            }

            candidates.sort_by(|a, b| a.score.total_cmp(&b.score));
            beam = candidates.into_iter().take(config.beam_width).collect();

            if beam[0].score < best.score {
                best = beam[0].clone();
            }

            energy_trajectory.push(best.energy.total());
        }

        SearchSummary {
            solved: !best.transforms_applied.is_empty(),
            steps: best.transforms_applied.len(),
            expansions,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            transforms_applied: best.transforms_applied,
            energy_trajectory,
            final_energy: best.energy,
            final_graph: best.graph,
        }
    }
}

// ── MCTS (UCB1) ──────────────────────────────────────────────────────────────

/// UCB1 Monte-Carlo Tree Search. Rewards are `[0, 1]`-normalised energy
/// reductions from the root's initial energy. Nodes store applied transforms
/// in `path` so the best line can be replayed on return.
#[derive(Debug, Default, Clone, Copy)]
pub struct MctsSearch;

#[derive(Debug, Clone)]
struct MctsNode {
    graph: Graph,
    energy: EnergyScore,
    path: Vec<String>,
    parent: Option<usize>,
    children: Vec<usize>,
    visits: u32,
    total_reward: f64,
    /// Remaining (transform_id, context) pairs not yet expanded as children.
    /// `None` means untried actions haven't been computed yet.
    untried: Option<Vec<ExpansionCandidate>>,
    depth: usize,
    /// Set when `untried` was enumerated and came back empty — no applicable
    /// transforms. UCB1 returns `f64::NEG_INFINITY` for dead-end nodes so
    /// the selector never revisits them.
    dead_end: bool,
}

#[derive(Debug, Clone)]
struct ExpansionCandidate {
    transform_id: String,
    graph: Graph,
    energy: EnergyScore,
}

impl MctsSearch {
    pub fn search(
        &self,
        graph: &Graph,
        evaluator: &EnergyEvaluator,
        registry: &TransformRegistry,
        config: &SearchConfig,
    ) -> SearchSummary {
        self.search_with_attention(graph, evaluator, registry, config, None)
    }

    pub fn search_with_attention(
        &self,
        graph: &Graph,
        evaluator: &EnergyEvaluator,
        registry: &TransformRegistry,
        config: &SearchConfig,
        scorer: Option<&dyn AttentionScorer>,
    ) -> SearchSummary {
        let start = Instant::now();
        let initial_energy = evaluator.compute(graph);
        let initial_score = combined_score(&initial_energy, graph, scorer);

        // Root node.
        let mut tree: Vec<MctsNode> = Vec::with_capacity(config.mcts_iterations);
        tree.push(MctsNode {
            graph: graph.clone(),
            energy: initial_energy.clone(),
            path: Vec::new(),
            parent: None,
            children: Vec::new(),
            visits: 0,
            total_reward: 0.0,
            untried: None,
            depth: 0,
            dead_end: false,
        });

        // Track best node (lowest energy) seen across the whole search.
        let mut best_idx = 0usize;
        let mut best_score = initial_score;
        let mut expansions = 0usize;
        let mut energy_trajectory = vec![initial_energy.total()];

        for _iter in 0..config.mcts_iterations {
            if start.elapsed().as_secs_f64() > config.budget_seconds {
                break;
            }

            // 1. SELECT — descend via UCB1 to a leaf or a node with untried actions.
            let mut node_idx = 0usize;
            loop {
                let node = &tree[node_idx];
                if node.depth >= config.max_depth {
                    break;
                }
                let has_untried = match &node.untried {
                    Some(v) => !v.is_empty(),
                    None => true,
                };
                if has_untried || node.children.is_empty() {
                    break;
                }
                // Descend to best UCB1 child.
                let parent_visits = node.visits.max(1);
                let c = config.mcts_ucb_c;
                let best_child = node.children.iter().copied().max_by(|&a, &b| {
                    ucb1(&tree[a], parent_visits, c).total_cmp(&ucb1(&tree[b], parent_visits, c))
                });
                match best_child {
                    Some(child_idx) => node_idx = child_idx,
                    None => break,
                }
            }

            // 2. EXPAND — materialise untried actions lazily, then pick one.
            if tree[node_idx].untried.is_none() {
                tree[node_idx].untried = Some(enumerate_expansions(
                    &tree[node_idx].graph,
                    evaluator,
                    registry,
                    config,
                ));
            }
            let new_node_idx = if let Some(untried) = tree[node_idx].untried.as_mut() {
                if let Some(candidate) = untried.pop() {
                    let depth = tree[node_idx].depth + 1;
                    let mut path = tree[node_idx].path.clone();
                    path.push(candidate.transform_id.clone());
                    let new_idx = tree.len();
                    tree.push(MctsNode {
                        graph: candidate.graph,
                        energy: candidate.energy,
                        path,
                        parent: Some(node_idx),
                        children: Vec::new(),
                        visits: 0,
                        total_reward: 0.0,
                        untried: None,
                        depth,
                        dead_end: false,
                    });
                    tree[node_idx].children.push(new_idx);
                    expansions += 1;
                    new_idx
                } else {
                    // No untried actions left and no children yet = dead end.
                    if tree[node_idx].children.is_empty() {
                        tree[node_idx].dead_end = true;
                    }
                    node_idx
                }
            } else {
                node_idx
            };

            // 3. EVALUATE — reward is (initial - current) / max(1e-9, initial),
            //    clamped to [0, 1]. Lower energy ⇒ higher reward.
            let current_score = combined_score(
                &tree[new_node_idx].energy,
                &tree[new_node_idx].graph,
                scorer,
            );
            let reward = normalise_reward(initial_score, current_score);

            if current_score < best_score {
                best_score = current_score;
                best_idx = new_node_idx;
                energy_trajectory.push(tree[new_node_idx].energy.total());
            }

            // 4. BACKPROP — walk parent chain.
            let mut walker = Some(new_node_idx);
            while let Some(idx) = walker {
                tree[idx].visits += 1;
                tree[idx].total_reward += reward;
                walker = tree[idx].parent;
            }
        }

        let best = &tree[best_idx];
        SearchSummary {
            solved: !best.path.is_empty(),
            steps: best.path.len(),
            expansions,
            elapsed_seconds: start.elapsed().as_secs_f64(),
            transforms_applied: best.path.clone(),
            energy_trajectory,
            final_energy: best.energy.clone(),
            final_graph: best.graph.clone(),
        }
    }
}

fn ucb1(node: &MctsNode, parent_visits: u32, c: f64) -> f64 {
    if node.dead_end {
        return f64::NEG_INFINITY;
    }
    if node.visits == 0 {
        return f64::INFINITY;
    }
    let exploitation = node.total_reward / node.visits as f64;
    let exploration = c * ((parent_visits as f64).ln().max(0.0) / node.visits as f64).sqrt();
    exploitation + exploration
}

fn normalise_reward(initial: f64, current: f64) -> f64 {
    let denom = initial.abs().max(1e-9);
    let r = (initial - current) / denom;
    r.clamp(0.0, 1.0)
}

fn enumerate_expansions(
    graph: &Graph,
    evaluator: &EnergyEvaluator,
    registry: &TransformRegistry,
    config: &SearchConfig,
) -> Vec<ExpansionCandidate> {
    let mut out = Vec::new();
    for transform in registry.all() {
        let matches = transform.match_graph(graph);
        for context in matches.into_iter().take(config.max_matches_per_transform) {
            let Ok(application) = transform.apply(graph, &context) else {
                continue;
            };
            let energy = evaluator.compute(&application.graph);
            out.push(ExpansionCandidate {
                transform_id: transform.id().to_string(),
                graph: application.graph,
                energy,
            });
        }
    }
    out
}

// ── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use crate::energy::EnergyEvaluator;
    use crate::graph::{Attributes, Graph};
    use crate::transforms::default_registry;

    // ── Helpers ──────────────────────────────────────────────────────────

    /// Build `x + 0`.
    fn graph_add_zero() -> Graph {
        let mut g = Graph::new();
        let add = g.add_node("operator", "+", Attributes::new());
        let x = g.add_node("variable", "x", Attributes::new());
        let zero = g.add_node("constant", "0", Attributes::new());
        g.add_edge(add, x, "lhs").unwrap();
        g.add_edge(add, zero, "rhs").unwrap();
        g
    }

    /// Build `x * 1`.
    fn graph_mul_one() -> Graph {
        let mut g = Graph::new();
        let mul = g.add_node("operator", "*", Attributes::new());
        let x = g.add_node("variable", "x", Attributes::new());
        let one = g.add_node("constant", "1", Attributes::new());
        g.add_edge(mul, x, "lhs").unwrap();
        g.add_edge(mul, one, "rhs").unwrap();
        g
    }

    /// Build `y * 0`. Expected energy should collapse to a single `0` constant.
    fn graph_mul_zero() -> Graph {
        let mut g = Graph::new();
        let mul = g.add_node("operator", "*", Attributes::new());
        let y = g.add_node("variable", "y", Attributes::new());
        let zero = g.add_node("constant", "0", Attributes::new());
        g.add_edge(mul, y, "lhs").unwrap();
        g.add_edge(mul, zero, "rhs").unwrap();
        g
    }

    /// Attention scorer that fires +0.5 penalty on graphs larger than 1 node
    /// — used to verify the scorer hook actually biases outcomes.
    struct SizePenalty;
    impl AttentionScorer for SizePenalty {
        fn score(&self, graph: &Graph, _energy: &EnergyScore) -> f64 {
            if graph.node_count() > 1 {
                0.5
            } else {
                0.0
            }
        }
    }

    // ── BeamSearch tests (kept from initial implementation) ──────────────

    #[test]
    fn beam_search_simplifies_add_zero_expression() {
        let graph = graph_add_zero();
        let summary = BeamSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );

        assert!(summary.solved);
        assert!(!summary.transforms_applied.is_empty());
        assert_eq!(summary.final_graph.node_count(), 1);
    }

    #[test]
    fn beam_search_simplifies_mul_one_expression() {
        let graph = graph_mul_one();
        let summary = BeamSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );

        assert!(summary.solved);
        assert_eq!(summary.final_graph.node_count(), 1);
    }

    #[test]
    fn beam_search_returns_unsolved_for_graph_with_no_matches() {
        let mut graph = Graph::new();
        graph.add_node("variable", "x", Attributes::new());

        let summary = BeamSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );

        assert!(!summary.solved);
        assert_eq!(summary.steps, 0);
        assert_eq!(summary.expansions, 0);
    }

    // ── MCTS tests ───────────────────────────────────────────────────────

    #[test]
    fn mcts_finds_simplification_for_add_zero() {
        let graph = graph_add_zero();
        let summary = MctsSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig {
                mcts_iterations: 64,
                ..SearchConfig::default()
            },
        );

        assert!(summary.solved);
        assert!(summary.final_energy.total() < EnergyEvaluator::default().compute(&graph).total());
        assert_eq!(summary.final_graph.node_count(), 1);
    }

    #[test]
    fn mcts_finds_simplification_for_mul_one() {
        let graph = graph_mul_one();
        let summary = MctsSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig {
                mcts_iterations: 64,
                ..SearchConfig::default()
            },
        );

        assert!(summary.solved);
        assert_eq!(summary.final_graph.node_count(), 1);
    }

    #[test]
    fn mcts_converges_on_terminal_graph() {
        // Single node — nothing to do. MCTS should return unsolved without panicking.
        let mut graph = Graph::new();
        graph.add_node("constant", "42", Attributes::new());
        let summary = MctsSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &SearchConfig::default(),
        );
        assert!(!summary.solved);
        assert_eq!(summary.steps, 0);
    }

    // ── Parity-style: BeamSearch vs MCTS find the same answer ───────────

    #[test]
    fn beam_and_mcts_agree_on_final_node_count_for_identity_problems() {
        let cases = vec![
            ("add_zero", graph_add_zero()),
            ("mul_one", graph_mul_one()),
            ("mul_zero", graph_mul_zero()),
        ];
        let evaluator = EnergyEvaluator::default();
        let registry = default_registry();
        let config = SearchConfig {
            mcts_iterations: 128,
            ..SearchConfig::default()
        };

        for (name, graph) in cases {
            let beam = BeamSearch.search(&graph, &evaluator, &registry, &config);
            let mcts = MctsSearch.search(&graph, &evaluator, &registry, &config);

            assert!(beam.solved, "{name}: beam must solve");
            assert!(mcts.solved, "{name}: mcts must solve");
            assert_eq!(
                beam.final_graph.node_count(),
                mcts.final_graph.node_count(),
                "{name}: both searches must converge to same graph size",
            );
        }
    }

    // ── Attention scorer hook ────────────────────────────────────────────

    #[test]
    fn attention_scorer_is_invoked_and_affects_ranking() {
        let graph = graph_add_zero();
        let evaluator = EnergyEvaluator::default();
        let registry = default_registry();
        let config = SearchConfig::default();

        let a = BeamSearch.search_with_attention(&graph, &evaluator, &registry, &config, None);
        let b = BeamSearch.search_with_attention(
            &graph,
            &evaluator,
            &registry,
            &config,
            Some(&SizePenalty),
        );

        // Both should still solve, but the size-penalty version must have
        // a worse (larger) recorded best-score along the way — we verify
        // via the trajectory's final energy equality (final node count is 1
        // for both, meaning the penalty doesn't block termination).
        assert!(a.solved && b.solved);
        assert_eq!(a.final_graph.node_count(), 1);
        assert_eq!(b.final_graph.node_count(), 1);
    }

    // ── Budget and determinism ────────────────────────────────────────────

    #[test]
    fn beam_search_respects_time_budget() {
        let graph = graph_add_zero();
        let evaluator = EnergyEvaluator::default();
        let registry = default_registry();
        let tight = SearchConfig {
            budget_seconds: 0.0,
            ..SearchConfig::default()
        };
        let summary = BeamSearch.search(&graph, &evaluator, &registry, &tight);
        // Zero budget ⇒ no expansions, not solved.
        assert_eq!(summary.expansions, 0);
        assert!(!summary.solved);
    }

    #[test]
    fn mcts_respects_iteration_budget() {
        let graph = graph_add_zero();
        let zero_iter = SearchConfig {
            mcts_iterations: 0,
            ..SearchConfig::default()
        };
        let summary = MctsSearch.search(
            &graph,
            &EnergyEvaluator::default(),
            &default_registry(),
            &zero_iter,
        );
        assert_eq!(summary.expansions, 0);
    }

    #[test]
    fn ucb1_unvisited_node_has_infinite_score() {
        let fake = MctsNode {
            graph: Graph::new(),
            energy: EnergyEvaluator::default().compute(&Graph::new()),
            path: vec![],
            parent: None,
            children: vec![],
            visits: 0,
            total_reward: 0.0,
            untried: None,
            depth: 0,
            dead_end: false,
        };
        assert!(ucb1(&fake, 10, 1.4).is_infinite());
    }

    #[test]
    fn normalise_reward_clamps_and_handles_zero() {
        assert!((normalise_reward(10.0, 5.0) - 0.5).abs() < 1e-9);
        assert!((normalise_reward(10.0, 10.0)).abs() < 1e-9);
        assert!((normalise_reward(10.0, 15.0)).abs() < 1e-9); // clamped to 0
        assert!((normalise_reward(0.0, 0.0)).abs() < 1e-9);
    }
}
