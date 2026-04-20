use anyhow::Result;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::learning::LearningResult;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingProblem {
    pub expression: String,
    pub domain: String,
    pub source: String,
    pub difficulty: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingResultStats {
    pub expression: String,
    pub domain: String,
    pub source: String,
    pub success: bool,
    pub delta: f64,
    pub elapsed_ms: f64,
}

/// The background daemon that feeds the brain a continuous stream of problems
/// without human intervention.
pub struct AutonomousTrainer {
    interval: Duration,
    batch_size: usize,
    history: Arc<Mutex<VecDeque<TrainingResultStats>>>,
    domain_success: Arc<Mutex<HashMap<String, f64>>>,
    source_success: Arc<Mutex<HashMap<String, f64>>>,
    replay_queue: Arc<Mutex<VecDeque<TrainingProblem>>>,
    running: Arc<Mutex<bool>>,
}

impl AutonomousTrainer {
    pub fn new(interval_secs: u64, batch_size: usize) -> Self {
        Self {
            interval: Duration::from_secs(interval_secs),
            batch_size,
            history: Arc::new(Mutex::new(VecDeque::with_capacity(500))),
            domain_success: Arc::new(Mutex::new(HashMap::new())),
            source_success: Arc::new(Mutex::new(HashMap::new())),
            replay_queue: Arc::new(Mutex::new(VecDeque::with_capacity(200))),
            running: Arc::new(Mutex::new(false)),
        }
    }

    pub fn start<F>(&self, solve_fn: F) -> Result<()>
    where
        F: Fn(TrainingProblem) -> LearningResult + Send + Sync + 'static,
    {
        let mut running_guard = self.running.lock().unwrap();
        if *running_guard {
            return Ok(());
        }
        *running_guard = true;
        let running_flag = Arc::clone(&self.running);
        let history = Arc::clone(&self.history);
        let domain_success = Arc::clone(&self.domain_success);
        let source_success = Arc::clone(&self.source_success);
        let replay_queue = Arc::clone(&self.replay_queue);
        let interval = self.interval;
        let batch_size = self.batch_size;
        let solver = Arc::new(solve_fn);

        std::thread::Builder::new()
            .name("AutonomousTrainer".into())
            .spawn(move || {
                tracing::info!("AutonomousTrainer started");
                while *running_flag.lock().unwrap() {
                    let start = Instant::now();

                    let problems = Self::sample_batch(
                        batch_size,
                        &history,
                        &replay_queue,
                        &domain_success,
                        &source_success,
                    );
                    for prob in problems {
                        if !*running_flag.lock().unwrap() {
                            break;
                        }

                        let p = prob.clone();
                        let res = solver(p);

                        let stats = TrainingResultStats {
                            expression: prob.expression.clone(),
                            domain: prob.domain.clone(),
                            source: prob.source.clone(),
                            success: res.solved,
                            delta: res.confidence,
                            elapsed_ms: res.elapsed_ms,
                        };

                        let mut hist = history.lock().unwrap();
                        if hist.len() >= 500 {
                            hist.pop_front();
                        }
                        hist.push_back(stats);
                        Self::update_scores(
                            &domain_success,
                            &source_success,
                            &replay_queue,
                            &prob,
                            &res,
                        );
                    }

                    let elapsed = start.elapsed();
                    if elapsed < interval {
                        std::thread::sleep(interval - elapsed);
                    }
                }
                tracing::info!("AutonomousTrainer stopped");
            })?;

        Ok(())
    }

    pub fn stop(&self) {
        let mut running = self.running.lock().unwrap();
        *running = false;
    }

    fn sample_batch(
        size: usize,
        history: &Arc<Mutex<VecDeque<TrainingResultStats>>>,
        replay_queue: &Arc<Mutex<VecDeque<TrainingProblem>>>,
        domain_success: &Arc<Mutex<HashMap<String, f64>>>,
        source_success: &Arc<Mutex<HashMap<String, f64>>>,
    ) -> Vec<TrainingProblem> {
        let sources = ["seed_library", "generated_problems", "failure_replay"];
        let domains = [
            "logic",
            "algebra",
            "arithmetic",
            "mathematics",
            "physics",
            "chemistry",
            "technology",
            "word_problems",
        ];
        let mut batch = Vec::new();

        // Replay a few recently failed problems first so the trainer actually
        // re-visits its weak spots instead of sampling the same easy items.
        {
            let mut replay = replay_queue.lock().unwrap();
            while batch.len() < size / 3 {
                if let Some(problem) = replay.pop_front() {
                    batch.push(problem);
                } else {
                    break;
                }
            }
        }

        let hist_len = history.lock().unwrap().len().max(1) as f64;
        let domain_scores = domain_success.lock().unwrap().clone();
        let source_scores = source_success.lock().unwrap().clone();

        for i in batch.len()..size {
            let domain = weighted_pick(
                &domains,
                |d| {
                    let success = domain_scores.get(d).copied().unwrap_or(0.5);
                    (1.0 - success).clamp(0.05, 1.0) + (1.0 / hist_len)
                },
                i,
            );
            let source = weighted_pick(
                &sources,
                |s| {
                    let success = source_scores.get(s).copied().unwrap_or(0.5);
                    match s {
                        "failure_replay" => 1.5 + (1.0 - success),
                        _ => (1.0 - success).clamp(0.05, 1.0),
                    }
                },
                i,
            );
            let difficulty = match domain.as_str() {
                "logic" | "mathematics" => 0.70,
                "physics" | "chemistry" => 0.65,
                "technology" => 0.60,
                "word_problems" => 0.55,
                _ => 0.50,
            };
            batch.push(TrainingProblem {
                expression: expression_for(&domain, &source, i),
                domain,
                source,
                difficulty,
            });
        }
        batch
    }

    fn update_scores(
        domain_success: &Arc<Mutex<HashMap<String, f64>>>,
        source_success: &Arc<Mutex<HashMap<String, f64>>>,
        replay_queue: &Arc<Mutex<VecDeque<TrainingProblem>>>,
        problem: &TrainingProblem,
        result: &LearningResult,
    ) {
        fn bump(map: &mut HashMap<String, f64>, key: &str, success: bool) {
            let alpha = 0.2;
            let target = if success { 1.0 } else { 0.0 };
            let entry = map.entry(key.to_string()).or_insert(0.5);
            *entry = (1.0 - alpha) * *entry + alpha * target;
        }

        {
            let mut domains = domain_success.lock().unwrap();
            bump(&mut domains, &problem.domain, result.solved);
        }
        {
            let mut sources = source_success.lock().unwrap();
            bump(&mut sources, &problem.source, result.solved);
        }
        if !result.solved {
            let mut replay = replay_queue.lock().unwrap();
            if replay.len() >= 200 {
                replay.pop_front();
            }
            replay.push_back(TrainingProblem {
                expression: problem.expression.clone(),
                domain: problem.domain.clone(),
                source: "failure_replay".into(),
                difficulty: (problem.difficulty + 0.10).min(1.0),
            });
        }
    }
}

fn weighted_pick(items: &[&str], weight_fn: impl Fn(&str) -> f64, seed: usize) -> String {
    let mut weighted: Vec<(&str, f64)> = items
        .iter()
        .copied()
        .map(|item| (item, weight_fn(item).max(0.0)))
        .collect();
    if weighted.is_empty() {
        return String::new();
    }
    let total: f64 = weighted.iter().map(|(_, weight)| *weight).sum();
    if total <= f64::EPSILON {
        return weighted
            .get(seed % weighted.len())
            .map(|(item, _)| (*item).to_string())
            .unwrap_or_default();
    }
    let mut cursor = pseudo_random(seed) * total;
    weighted.sort_by(|a, b| a.0.cmp(b.0));
    for (item, weight) in weighted {
        if cursor <= weight {
            return item.to_string();
        }
        cursor -= weight;
    }
    items.last().map(|s| s.to_string()).unwrap_or_default()
}

fn pseudo_random(seed: usize) -> f64 {
    let mut x = seed as u64;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    (x as f64 / u64::MAX as f64).clamp(0.0, 1.0)
}

fn expression_for(domain: &str, source: &str, index: usize) -> String {
    match (domain, source) {
        ("logic", "failure_replay") => format!("not not p{index}"),
        ("logic", _) => format!("p{index} and not not p{index}"),
        ("algebra", _) => format!("x{index} + 0"),
        ("arithmetic", _) => format!("({index} + 0) * 1"),
        ("mathematics", _) => format!("(x{index} + 0) * 1"),
        ("physics", _) => format!("force{index} + motion{index}"),
        ("chemistry", _) => format!("reaction{index} -> product{index}"),
        ("technology", _) => format!("system{index} -> component{index}"),
        ("word_problems", _) => format!("word_problem_{index}"),
        _ => format!("Test expr {index}"),
    }
}
