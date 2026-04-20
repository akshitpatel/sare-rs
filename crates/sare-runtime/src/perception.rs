//! Multimodal Perception — ports `python/sare/perception/multimodal.py`.
//!
//! Converts structured inputs (text, tables, CSV, key-value pairs) into
//! graph-compatible node/edge descriptions.  The resulting `PerceptGraph` can
//! be fed into the concept-formation pipeline or persisted as world-model facts.

use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptNode {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub value: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptEdge {
    pub from: String,
    pub to: String,
    pub relation: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PerceptGraph {
    pub source_type: String,
    pub nodes: Vec<PerceptNode>,
    pub edges: Vec<PerceptEdge>,
    pub domain_hint: Option<String>,
    pub raw_text: String,
}

impl PerceptGraph {
    pub fn to_json(&self) -> serde_json::Value {
        json!(self)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MultimodalPerception {
    history: Vec<PerceptGraph>,
}

impl MultimodalPerception {
    pub fn new() -> Self {
        Self::default()
    }

    /// Parse any input string into a PerceptGraph based on detected format.
    pub fn perceive(&mut self, input: &str) -> PerceptGraph {
        let graph = if is_csv(input) {
            self.parse_csv(input)
        } else if is_key_value(input) {
            self.parse_key_value(input)
        } else if is_equation(input) {
            self.parse_equation(input)
        } else {
            self.parse_text(input)
        };
        self.history.push(graph.clone());
        graph
    }

    /// Stats for the dashboard.
    pub fn stats(&self) -> serde_json::Value {
        let by_type: std::collections::HashMap<&str, usize> =
            self.history
                .iter()
                .fold(std::collections::HashMap::new(), |mut m, g| {
                    *m.entry(g.source_type.as_str()).or_default() += 1;
                    m
                });
        json!({
            "total_perceptions": self.history.len(),
            "by_type": by_type,
            "recent": self.history.iter().rev().take(5).map(|g| json!({
                "type": g.source_type,
                "nodes": g.nodes.len(),
                "domain_hint": g.domain_hint,
            })).collect::<Vec<_>>(),
        })
    }

    // ── parsers ──────────────────────────────────────────────────────────────

    fn parse_csv(&self, input: &str) -> PerceptGraph {
        let lines: Vec<&str> = input.lines().filter(|l| !l.trim().is_empty()).collect();
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        if lines.is_empty() {
            return empty_graph("csv", input);
        }

        // First line is header.
        let headers: Vec<&str> = lines[0].split(',').map(str::trim).collect();
        for (row_i, row) in lines[1..].iter().enumerate() {
            let cells: Vec<&str> = row.split(',').map(str::trim).collect();
            let row_id = format!("row_{row_i}");
            nodes.push(PerceptNode {
                id: row_id.clone(),
                kind: "record".into(),
                label: format!("row_{row_i}"),
                value: None,
            });
            for (col_i, header) in headers.iter().enumerate() {
                let val = cells.get(col_i).copied().unwrap_or("");
                let cell_id = format!("cell_{row_i}_{col_i}");
                nodes.push(PerceptNode {
                    id: cell_id.clone(),
                    kind: "value".into(),
                    label: header.to_string(),
                    value: Some(val.to_string()),
                });
                edges.push(PerceptEdge {
                    from: row_id.clone(),
                    to: cell_id,
                    relation: header.to_string(),
                });
            }
        }

        PerceptGraph {
            source_type: "csv".into(),
            nodes,
            edges,
            domain_hint: None,
            raw_text: input.to_string(),
        }
    }

    fn parse_key_value(&self, input: &str) -> PerceptGraph {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();
        let root_id = "root".to_string();
        nodes.push(PerceptNode {
            id: root_id.clone(),
            kind: "object".into(),
            label: "root".into(),
            value: None,
        });

        for (i, line) in input.lines().enumerate() {
            if let Some((k, v)) = line.split_once([':', '=']) {
                let key_id = format!("key_{i}");
                nodes.push(PerceptNode {
                    id: key_id.clone(),
                    kind: "property".into(),
                    label: k.trim().to_string(),
                    value: Some(v.trim().to_string()),
                });
                edges.push(PerceptEdge {
                    from: root_id.clone(),
                    to: key_id,
                    relation: "has_property".into(),
                });
            }
        }

        PerceptGraph {
            source_type: "key_value".into(),
            nodes,
            edges,
            domain_hint: infer_domain_from_keys(input),
            raw_text: input.to_string(),
        }
    }

    fn parse_equation(&self, input: &str) -> PerceptGraph {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        let parts: Vec<&str> = input.splitn(2, '=').collect();
        let lhs_id = "lhs".to_string();
        let rhs_id = "rhs".to_string();
        let eq_id = "eq".to_string();

        nodes.push(PerceptNode {
            id: eq_id.clone(),
            kind: "operator".into(),
            label: "=".into(),
            value: None,
        });
        nodes.push(PerceptNode {
            id: lhs_id.clone(),
            kind: "expression".into(),
            label: parts.first().copied().unwrap_or("").trim().to_string(),
            value: None,
        });
        nodes.push(PerceptNode {
            id: rhs_id.clone(),
            kind: "expression".into(),
            label: parts.get(1).copied().unwrap_or("").trim().to_string(),
            value: None,
        });
        edges.push(PerceptEdge {
            from: eq_id.clone(),
            to: lhs_id,
            relation: "lhs".into(),
        });
        edges.push(PerceptEdge {
            from: eq_id,
            to: rhs_id,
            relation: "rhs".into(),
        });

        let domain_hint = infer_domain_from_expr(input);
        PerceptGraph {
            source_type: "equation".into(),
            nodes,
            edges,
            domain_hint,
            raw_text: input.to_string(),
        }
    }

    fn parse_text(&self, input: &str) -> PerceptGraph {
        let mut nodes = Vec::new();
        let mut edges = Vec::new();

        // Simple subject-verb-object extraction from sentences.
        let sentences: Vec<&str> = input
            .split(['.', '!', '?'])
            .filter(|s| !s.trim().is_empty())
            .collect();
        for (i, sentence) in sentences.iter().enumerate() {
            let words: Vec<&str> = sentence.split_whitespace().collect();
            if words.is_empty() {
                continue;
            }
            let sent_id = format!("sent_{i}");
            nodes.push(PerceptNode {
                id: sent_id.clone(),
                kind: "sentence".into(),
                label: sentence.trim().to_string(),
                value: None,
            });
            // Extract noun-like words as concept nodes.
            for (j, &word) in words.iter().enumerate() {
                if word.len() >= 4 && word.chars().all(|c| c.is_alphabetic()) {
                    let word_id = format!("word_{i}_{j}");
                    nodes.push(PerceptNode {
                        id: word_id.clone(),
                        kind: "concept".into(),
                        label: word.to_lowercase(),
                        value: None,
                    });
                    edges.push(PerceptEdge {
                        from: sent_id.clone(),
                        to: word_id,
                        relation: "mentions".into(),
                    });
                }
            }
        }

        PerceptGraph {
            source_type: "text".into(),
            nodes,
            edges,
            domain_hint: None,
            raw_text: input.to_string(),
        }
    }
}

// ── helpers ──────────────────────────────────────────────────────────────────

fn empty_graph(src: &str, raw: &str) -> PerceptGraph {
    PerceptGraph {
        source_type: src.to_string(),
        nodes: vec![],
        edges: vec![],
        domain_hint: None,
        raw_text: raw.to_string(),
    }
}

fn is_csv(s: &str) -> bool {
    let lines: Vec<&str> = s.lines().take(3).collect();
    lines.len() >= 2 && lines.iter().all(|l| l.contains(','))
}

fn is_key_value(s: &str) -> bool {
    let lines: Vec<&str> = s.lines().take(5).collect();
    lines.len() >= 2
        && lines
            .iter()
            .filter(|l| l.contains(':') || l.contains('='))
            .count()
            >= 2
}

fn is_equation(s: &str) -> bool {
    s.contains('=') && !s.contains('\n') && s.len() < 200
}

fn infer_domain_from_keys(input: &str) -> Option<String> {
    let lower = input.to_lowercase();
    if lower.contains("force") || lower.contains("velocity") || lower.contains("mass") {
        return Some("physics".to_string());
    }
    if lower.contains("ph") || lower.contains("mole") || lower.contains("reaction") {
        return Some("chemistry".to_string());
    }
    if lower.contains("variable") || lower.contains("equation") {
        return Some("algebra".to_string());
    }
    None
}

fn infer_domain_from_expr(input: &str) -> Option<String> {
    let lower = input.to_lowercase();
    if lower.contains("f = m") || lower.contains("v = ") || lower.contains("e = m") {
        return Some("physics".to_string());
    }
    if lower.contains("pv") || lower.contains("ph") || lower.contains("nrt") {
        return Some("chemistry".to_string());
    }
    if lower.contains("and") || lower.contains("not") || lower.contains("or") {
        return Some("logic".to_string());
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perceive_csv() {
        let mut p = MultimodalPerception::new();
        let g = p.perceive("name,age\nAlice,30\nBob,25");
        assert_eq!(g.source_type, "csv");
        assert!(!g.nodes.is_empty());
    }

    #[test]
    fn perceive_equation() {
        let mut p = MultimodalPerception::new();
        let g = p.perceive("F = m * a");
        assert_eq!(g.source_type, "equation");
        assert_eq!(g.domain_hint, Some("physics".to_string()));
    }

    #[test]
    fn perceive_text() {
        let mut p = MultimodalPerception::new();
        let g = p.perceive("The force equals mass times acceleration.");
        assert_eq!(g.source_type, "text");
        assert!(!g.nodes.is_empty());
    }
}
