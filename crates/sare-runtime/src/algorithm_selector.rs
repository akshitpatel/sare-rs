//! ε-greedy algorithm selector — picks the best search strategy per
//! task type based on observed win rate. Replaces
//! `python/sare/meta/algorithm_selector.py`.
//!
//! The Python version stored rolling windows of last-100 outcomes. We use
//! aggregate `(wins, attempts)` counts in the `algorithm_selector_winrates`
//! SQLite table — mathematically equivalent for the mean estimator, and
//! doesn't grow unbounded.

use anyhow::Result;
use rusqlite::params;
use sare_memory::Db;
use serde::{Deserialize, Serialize};

/// The fixed set of candidate strategies. Callers may pass a narrower list
/// to [`AlgorithmSelector::select`] when not all strategies apply.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Strategy {
    Beam,
    Mcts,
    Greedy,
    RandomRestart,
}

impl Strategy {
    pub fn as_str(&self) -> &'static str {
        match self {
            Strategy::Beam => "beam_search",
            Strategy::Mcts => "mcts",
            Strategy::Greedy => "greedy",
            Strategy::RandomRestart => "random_restart",
        }
    }

    pub const ALL: &'static [Strategy] = &[
        Strategy::Beam,
        Strategy::Mcts,
        Strategy::Greedy,
        Strategy::RandomRestart,
    ];
}

/// Config for the selector — mostly the exploration rate.
#[derive(Debug, Clone, Copy)]
pub struct SelectorConfig {
    pub epsilon: f64,
    /// Optional RNG seed for reproducible exploration in tests.
    pub seed: Option<u64>,
}

impl std::str::FromStr for Strategy {
    type Err = ();
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "beam_search" | "beam" => Ok(Strategy::Beam),
            "mcts" => Ok(Strategy::Mcts),
            "greedy" => Ok(Strategy::Greedy),
            "random_restart" => Ok(Strategy::RandomRestart),
            _ => Err(()),
        }
    }
}

impl Default for SelectorConfig {
    fn default() -> Self {
        Self {
            epsilon: 0.1,
            seed: None,
        }
    }
}

pub struct AlgorithmSelector {
    config: SelectorConfig,
    rng_state: u64,
}

impl AlgorithmSelector {
    pub fn new(config: SelectorConfig) -> Self {
        let rng_state = config.seed.unwrap_or_else(|| {
            use std::time::{SystemTime, UNIX_EPOCH};
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xdead_beef)
        });
        Self { config, rng_state }
    }

    /// Probability ε of exploring — otherwise exploit the current best.
    pub fn epsilon(&self) -> f64 {
        self.config.epsilon
    }

    pub fn set_epsilon(&mut self, v: f64) {
        self.config.epsilon = v.clamp(0.0, 1.0);
    }

    /// Pick a strategy for `task`. `options` narrows the menu; pass
    /// `Strategy::ALL` for the unrestricted case.
    ///
    /// Behaviour: with probability ε, pick uniformly at random; otherwise,
    /// read each option's aggregate win rate from the DB and pick the max.
    /// Ties break toward the first option.
    pub fn select(&mut self, db: &Db, task: &str, options: &[Strategy]) -> Result<Strategy> {
        if options.is_empty() {
            return Ok(Strategy::Beam);
        }

        let r = self.next_f64();
        if r < self.config.epsilon {
            let idx = self.next_index(options.len());
            tracing::trace!(
                task,
                epsilon = self.config.epsilon,
                selected = options[idx].as_str(),
                "exploring"
            );
            return Ok(options[idx]);
        }

        // Exploit — fetch each option's win rate in one query.
        let mut best = options[0];
        let mut best_rate = -1.0;
        for opt in options {
            let rate = win_rate(db, task, opt.as_str())?.unwrap_or(0.0);
            if rate > best_rate {
                best_rate = rate;
                best = *opt;
            }
        }
        tracing::trace!(
            task,
            selected = best.as_str(),
            win_rate = best_rate,
            "exploiting"
        );
        Ok(best)
    }

    /// Record a win/loss. Uses `ON CONFLICT DO UPDATE` so the row accumulates.
    pub fn record_outcome(&self, db: &Db, task: &str, strategy: Strategy, won: bool) -> Result<()> {
        let wins = if won { 1 } else { 0 };
        db.conn().execute(
            "INSERT INTO algorithm_selector_winrates (task, strategy, wins, attempts)
             VALUES (?1, ?2, ?3, 1)
             ON CONFLICT (task, strategy) DO UPDATE SET
                wins = wins + excluded.wins,
                attempts = attempts + 1,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            params![task, strategy.as_str(), wins],
        )?;
        Ok(())
    }

    /// Aggregate stats snapshot — useful for telemetry endpoints.
    pub fn snapshot(&self, db: &Db) -> Result<Vec<StrategyStats>> {
        let mut stmt = db.conn().prepare(
            "SELECT task, strategy, wins, attempts
             FROM algorithm_selector_winrates
             ORDER BY attempts DESC",
        )?;
        let rows = stmt
            .query_map([], |row| {
                let task: String = row.get(0)?;
                let strategy: String = row.get(1)?;
                let wins: i64 = row.get(2)?;
                let attempts: i64 = row.get(3)?;
                Ok(StrategyStats {
                    task,
                    strategy,
                    wins,
                    attempts,
                    win_rate: if attempts > 0 {
                        wins as f64 / attempts as f64
                    } else {
                        0.0
                    },
                })
            })?
            .collect::<std::result::Result<Vec<_>, _>>()?;
        Ok(rows)
    }

    // ── Reproducible PRNG (xorshift64*). Good enough for bandit sampling;
    //    avoids pulling in the rand crate for one use.
    fn next_u64(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn next_f64(&mut self) -> f64 {
        // 53-bit mantissa precision.
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn next_index(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() as usize) % n
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StrategyStats {
    pub task: String,
    pub strategy: String,
    pub wins: i64,
    pub attempts: i64,
    pub win_rate: f64,
}

fn win_rate(db: &Db, task: &str, strategy: &str) -> Result<Option<f64>> {
    let mut stmt = db.conn().prepare_cached(
        "SELECT wins, attempts FROM algorithm_selector_winrates
         WHERE task = ?1 AND strategy = ?2",
    )?;
    let row: Option<(i64, i64)> = stmt
        .query_row(params![task, strategy], |r| Ok((r.get(0)?, r.get(1)?)))
        .ok();
    Ok(row.and_then(|(w, a)| {
        if a > 0 {
            Some(w as f64 / a as f64)
        } else {
            None
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strategy_roundtrip_string() {
        for s in Strategy::ALL {
            assert_eq!(s.as_str().parse::<Strategy>(), Ok(*s));
        }
        assert_eq!("beam".parse::<Strategy>(), Ok(Strategy::Beam));
        assert_eq!("nope".parse::<Strategy>(), Err(()));
    }

    #[test]
    fn selector_exploits_winner_when_epsilon_zero() {
        let db = Db::open_in_memory().unwrap();
        let mut sel = AlgorithmSelector::new(SelectorConfig {
            epsilon: 0.0,
            seed: Some(1),
        });
        // Give Mcts a clear edge on "algebra".
        for _ in 0..20 {
            sel.record_outcome(&db, "algebra", Strategy::Mcts, true)
                .unwrap();
        }
        for _ in 0..20 {
            sel.record_outcome(&db, "algebra", Strategy::Beam, false)
                .unwrap();
        }
        let pick = sel.select(&db, "algebra", Strategy::ALL).unwrap();
        assert_eq!(pick, Strategy::Mcts);
    }

    #[test]
    fn selector_explores_when_epsilon_one() {
        let db = Db::open_in_memory().unwrap();
        let mut sel = AlgorithmSelector::new(SelectorConfig {
            epsilon: 1.0,
            seed: Some(42),
        });
        // Even with no data, ε=1 must return a valid option.
        for _ in 0..5 {
            let pick = sel.select(&db, "logic", Strategy::ALL).unwrap();
            assert!(Strategy::ALL.contains(&pick));
        }
    }

    #[test]
    fn record_outcome_accumulates_via_upsert() {
        let db = Db::open_in_memory().unwrap();
        let sel = AlgorithmSelector::new(SelectorConfig::default());
        sel.record_outcome(&db, "arithmetic", Strategy::Greedy, true)
            .unwrap();
        sel.record_outcome(&db, "arithmetic", Strategy::Greedy, false)
            .unwrap();
        sel.record_outcome(&db, "arithmetic", Strategy::Greedy, true)
            .unwrap();
        let snap = sel.snapshot(&db).unwrap();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].attempts, 3);
        assert_eq!(snap[0].wins, 2);
        assert!((snap[0].win_rate - 2.0 / 3.0).abs() < 1e-9);
    }

    #[test]
    fn empty_options_falls_back_to_beam() {
        let db = Db::open_in_memory().unwrap();
        let mut sel = AlgorithmSelector::new(SelectorConfig::default());
        assert_eq!(sel.select(&db, "task", &[]).unwrap(), Strategy::Beam);
    }

    #[test]
    fn epsilon_is_clamped() {
        let mut sel = AlgorithmSelector::new(SelectorConfig::default());
        sel.set_epsilon(-1.0);
        assert_eq!(sel.epsilon(), 0.0);
        sel.set_epsilon(2.0);
        assert_eq!(sel.epsilon(), 1.0);
    }
}
