use sare_core::energy::EnergyEvaluator;
use sare_core::{parse, BeamSearch, SearchConfig, TransformRegistry};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldoutReport {
    pub tests: usize,
    pub wins: usize,
    pub variants: Vec<String>,
}

impl HeldoutReport {
    pub fn pass_rate(&self) -> f64 {
        if self.tests == 0 {
            0.0
        } else {
            self.wins as f64 / self.tests as f64
        }
    }

    pub fn promotion_ready(&self) -> bool {
        self.tests == 0 || self.pass_rate() >= 0.5
    }
}

pub fn evaluate_variants(
    domain: &str,
    expression: &str,
    evaluator: &EnergyEvaluator,
    registry: &TransformRegistry,
    config: &SearchConfig,
) -> HeldoutReport {
    let variants = variants_for(domain, expression);
    let mut report = HeldoutReport {
        variants: variants.clone(),
        ..HeldoutReport::default()
    };
    for variant in variants {
        let graph = match parse(&variant) {
            Ok(graph) => graph,
            Err(_) => continue,
        };
        report.tests += 1;
        let summary = BeamSearch.search(&graph, evaluator, registry, config);
        if summary.solved {
            report.wins += 1;
        }
    }
    report
}

pub fn variants_for(domain: &str, expression: &str) -> Vec<String> {
    match domain {
        "mathematics" => math_variants(expression),
        "logic" => logic_variants(expression),
        "technology" => code_proxy_variants(expression),
        _ => Vec::new(),
    }
}

fn math_variants(expression: &str) -> Vec<String> {
    let digits: Vec<char> = expression
        .chars()
        .filter(|ch| ch.is_ascii_digit())
        .collect();
    if digits.is_empty() {
        return Vec::new();
    }
    [1_i64, 2_i64]
        .into_iter()
        .map(|delta| increment_numeric_literals(expression, delta))
        .filter(|variant| variant != expression)
        .collect()
}

fn logic_variants(expression: &str) -> Vec<String> {
    let mut variants = Vec::new();
    let lower = normalize_logic(expression);
    let renamed = [("a", "p"), ("b", "q"), ("x", "m"), ("y", "n")]
        .into_iter()
        .fold(lower.clone(), |acc, (src, dst)| {
            rename_logic_symbol(&acc, src, dst)
        });
    if renamed != lower {
        variants.push(renamed);
    }
    let double_negated = format!("not not ({lower})");
    if parse(&double_negated).is_ok() {
        variants.push(double_negated);
    }
    variants
}

fn code_proxy_variants(expression: &str) -> Vec<String> {
    if expression.contains('+')
        || expression.contains('*')
        || expression.contains('/')
        || expression.contains('-')
    {
        return math_variants(expression);
    }
    if expression.contains("and") || expression.contains("or") || expression.contains("not") {
        return logic_variants(expression);
    }
    Vec::new()
}

fn normalize_logic(expression: &str) -> String {
    expression
        .replace('(', " ( ")
        .replace(')', " ) ")
        .split_whitespace()
        .map(|token| match token {
            "AND" => "and".to_string(),
            "OR" => "or".to_string(),
            "NOT" => "not".to_string(),
            "TRUE" => "true".to_string(),
            "FALSE" => "false".to_string(),
            other if other.chars().all(|c| c.is_ascii_uppercase()) => other.to_ascii_lowercase(),
            other => other.to_string(),
        })
        .collect::<Vec<_>>()
        .join(" ")
        .replace("( ", "(")
        .replace(" )", ")")
}

fn increment_numeric_literals(expression: &str, delta: i64) -> String {
    let mut out = String::new();
    let mut current = String::new();
    for ch in expression.chars() {
        if ch.is_ascii_digit() {
            current.push(ch);
            continue;
        }
        if !current.is_empty() {
            if let Ok(value) = current.parse::<i64>() {
                out.push_str(&(value + delta).to_string());
            } else {
                out.push_str(&current);
            }
            current.clear();
        }
        out.push(ch);
    }
    if !current.is_empty() {
        if let Ok(value) = current.parse::<i64>() {
            out.push_str(&(value + delta).to_string());
        } else {
            out.push_str(&current);
        }
    }
    out
}

fn rename_logic_symbol(expression: &str, from: &str, to: &str) -> String {
    expression
        .split_whitespace()
        .map(|token| {
            let stripped = token.trim_matches(|ch: char| ch == '(' || ch == ')');
            if stripped == from {
                token.replacen(from, to, 1)
            } else {
                token.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn math_variants_are_deterministic() {
        assert_eq!(variants_for("mathematics", "2 + 2"), vec!["3 + 3", "4 + 4"]);
    }

    #[test]
    fn logic_variants_are_deterministic() {
        let variants = variants_for("logic", "A OR (NOT A)");
        assert!(!variants.is_empty());
        assert!(variants
            .iter()
            .all(|variant| variant.contains("not") || variant.contains("or")));
    }

    #[test]
    fn promotion_gate_requires_half_when_tests_exist() {
        let report = HeldoutReport {
            tests: 2,
            wins: 1,
            variants: vec!["x".into(), "y".into()],
        };
        assert!(report.promotion_ready());
        let report = HeldoutReport {
            tests: 3,
            wins: 1,
            variants: vec!["x".into(), "y".into(), "z".into()],
        };
        assert!(!report.promotion_ready());
    }
}
