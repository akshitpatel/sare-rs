//! Parity harness — runs the SARE-RS solver against a frozen fixture and
//! reports per-case pass/fail against an expected outcome.
//!
//! Mirrors the role of the Python-side `benchmarks/` suite. Every transform
//! family × canonical identity problem lives in `benchmarks/parity/*.json`;
//! a regression here means the Rust solver drifted from its design.

use anyhow::{Context, Result};
use sare_core::energy::EnergyEvaluator;
use sare_core::{default_registry, parse, BeamSearch, SearchConfig};
use serde::{Deserialize, Serialize};
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParitySuite {
    pub name: String,
    #[serde(default)]
    pub description: String,
    pub problems: Vec<ParityCase>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ParityCase {
    pub expression: String,
    #[serde(default)]
    pub domain: Option<String>,
    pub expected_solved: bool,
    pub expected_final_nodes: usize,
    #[serde(default)]
    pub expected_transforms_contains: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ParityOutcome {
    pub expression: String,
    pub pass: bool,
    pub solved: bool,
    pub final_nodes: usize,
    pub steps: usize,
    pub transforms: Vec<String>,
    pub elapsed_ms: f64,
    pub failures: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct ParityReport {
    pub total: usize,
    pub passed: usize,
    pub failed: usize,
    pub cases: Vec<ParityOutcome>,
    pub total_elapsed_ms: f64,
}

impl ParityReport {
    pub fn all_passed(&self) -> bool {
        self.failed == 0 && self.total > 0
    }

    pub fn failures(&self) -> impl Iterator<Item = &ParityOutcome> {
        self.cases.iter().filter(|c| !c.pass)
    }
}

/// Load a suite from a JSON file.
pub fn load_suite(path: impl AsRef<Path>) -> Result<ParitySuite> {
    let path = path.as_ref();
    let text = std::fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("parse {}", path.display()))
}

/// Run one suite through `BeamSearch`. Uses `SearchConfig::default()` so the
/// fixture is comparable across commits unless the default changes.
pub fn run_parity(suite: &ParitySuite) -> ParityReport {
    let evaluator = EnergyEvaluator::default();
    let registry = default_registry();
    let config = SearchConfig::default();
    let mut report = ParityReport::default();

    for case in &suite.problems {
        let outcome = run_case(case, &evaluator, &registry, &config);
        report.total += 1;
        report.total_elapsed_ms += outcome.elapsed_ms;
        if outcome.pass {
            report.passed += 1;
        } else {
            report.failed += 1;
        }
        report.cases.push(outcome);
    }

    report
}

fn run_case(
    case: &ParityCase,
    evaluator: &EnergyEvaluator,
    registry: &sare_core::TransformRegistry,
    config: &SearchConfig,
) -> ParityOutcome {
    let mut failures = Vec::new();

    let graph = match parse(&case.expression) {
        Ok(g) => g,
        Err(e) => {
            return ParityOutcome {
                expression: case.expression.clone(),
                pass: false,
                solved: false,
                final_nodes: 0,
                steps: 0,
                transforms: vec![],
                elapsed_ms: 0.0,
                failures: vec![format!("parse error: {e}")],
            };
        }
    };

    let start = std::time::Instant::now();
    let summary = BeamSearch.search(&graph, evaluator, registry, config);
    let elapsed_ms = start.elapsed().as_secs_f64() * 1000.0;
    let final_nodes = summary.final_graph.node_count();

    if summary.solved != case.expected_solved {
        failures.push(format!(
            "solved={} but expected {}",
            summary.solved, case.expected_solved
        ));
    }
    if final_nodes != case.expected_final_nodes {
        failures.push(format!(
            "final_nodes={final_nodes} but expected {}",
            case.expected_final_nodes
        ));
    }
    for must_contain in &case.expected_transforms_contains {
        if !summary.transforms_applied.iter().any(|t| t == must_contain) {
            failures.push(format!(
                "transforms did not include {must_contain:?} (got {:?})",
                summary.transforms_applied
            ));
        }
    }

    ParityOutcome {
        expression: case.expression.clone(),
        pass: failures.is_empty(),
        solved: summary.solved,
        final_nodes,
        steps: summary.steps,
        transforms: summary.transforms_applied,
        elapsed_ms,
        failures,
    }
}

/// Pretty-print a report to stdout. Returns the exit code the CLI should use.
pub fn print_report(report: &ParityReport, verbose: bool) -> i32 {
    println!(
        "parity:  total={}  passed={}  failed={}  elapsed={:.1}ms",
        report.total, report.passed, report.failed, report.total_elapsed_ms
    );
    let show = if verbose {
        report.cases.iter().collect::<Vec<_>>()
    } else {
        report.cases.iter().filter(|c| !c.pass).collect()
    };
    for c in show {
        let tag = if c.pass { "✓" } else { "✗" };
        println!(
            "  {} {:<40}  nodes={}  steps={}  transforms={:?}  ({:.2}ms)",
            tag,
            c.expression.chars().take(40).collect::<String>(),
            c.final_nodes,
            c.steps,
            c.transforms,
            c.elapsed_ms,
        );
        for f in &c.failures {
            println!("      {f}");
        }
    }
    if report.all_passed() {
        0
    } else {
        1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_case_passes_when_outcome_matches() {
        let suite = ParitySuite {
            name: "t".into(),
            description: "".into(),
            problems: vec![ParityCase {
                expression: "x + 0".into(),
                domain: None,
                expected_solved: true,
                expected_final_nodes: 1,
                expected_transforms_contains: vec!["add_zero_elim".into()],
            }],
        };
        let r = run_parity(&suite);
        assert_eq!(r.total, 1);
        assert_eq!(r.passed, 1);
        assert!(r.all_passed());
    }

    #[test]
    fn expected_solved_mismatch_marks_failure() {
        let suite = ParitySuite {
            name: "t".into(),
            description: "".into(),
            problems: vec![ParityCase {
                expression: "x".into(),
                domain: None,
                expected_solved: true, // wrong on purpose — lone variable can't be solved
                expected_final_nodes: 1,
                expected_transforms_contains: vec![],
            }],
        };
        let r = run_parity(&suite);
        assert_eq!(r.failed, 1);
        assert!(r.cases[0].failures.iter().any(|f| f.contains("solved")));
    }

    #[test]
    fn parse_error_is_single_failure() {
        let suite = ParitySuite {
            name: "t".into(),
            description: "".into(),
            problems: vec![ParityCase {
                expression: "+++".into(),
                domain: None,
                expected_solved: false,
                expected_final_nodes: 0,
                expected_transforms_contains: vec![],
            }],
        };
        let r = run_parity(&suite);
        assert_eq!(r.failed, 1);
        assert!(r.cases[0].failures[0].contains("parse error"));
    }
}
