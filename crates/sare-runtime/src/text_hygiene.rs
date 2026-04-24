pub(crate) fn normalize_learning_text(text: &str) -> String {
    text.replace("verified_explanation::", "")
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_string()
}

pub(crate) fn contains_worked_solution_scaffold(text: &str) -> bool {
    let lower = normalize_learning_text(text).to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if lower.starts_with("solution means ") || lower.starts_with("problem means ") {
        return true;
    }
    let markers = [
        "problem statement",
        "solution strategy",
        "step-by-step solution",
        "step by step solution",
        "final answer",
        "key variables and constraints",
        "highlight key variables and constraints",
        "rewrite the problem in clear terms",
        "show each mathematical step",
        "include intermediate calculations",
        "present result in",
        "verify the answer satisfies all conditions",
        "include units if applicable",
    ];
    markers
        .iter()
        .filter(|marker| lower.contains(**marker))
        .count()
        >= 1
}

pub(crate) fn is_meta_reasoning_fragment(text: &str) -> bool {
    let lower = normalize_learning_text(text).to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    if contains_worked_solution_scaffold(&lower) {
        return true;
    }
    [
        "we will ",
        "we need to ",
        "we observe ",
        "consider the expansion",
        "relevant formulas",
        "key variables",
        "solution strategy",
        "problem statement",
        "final answer",
        "to verify the answer",
        "verify that ",
        "rewrite the problem",
        "highlight key variables",
        "the problem asks us to",
    ]
    .iter()
    .any(|needle| lower.starts_with(needle) || lower.contains(needle))
}

pub(crate) fn is_noisy_learning_text(text: &str) -> bool {
    let normalized = normalize_learning_text(text);
    if normalized.is_empty() {
        return true;
    }
    let lower = normalized.to_ascii_lowercase();
    if normalized.len() > 480 {
        return true;
    }
    if contains_worked_solution_scaffold(&normalized) {
        return true;
    }
    if lower.matches("grounded relation check:").count()
        + lower.matches("grounded causal check:").count()
        + lower.matches("grounded procedure check:").count()
        + lower.matches("grounded concrete-case check:").count()
        >= 2
    {
        return true;
    }
    if lower.matches("apply this ").count() + lower.matches("apply the same idea ").count() >= 2 {
        return true;
    }
    false
}

pub(crate) fn compact_grounded_claim(text: &str) -> Option<String> {
    let normalized = normalize_learning_text(text);
    if normalized.is_empty() || is_noisy_learning_text(&normalized) {
        return None;
    }
    if is_meta_reasoning_fragment(&normalized) {
        return None;
    }
    if normalized.len() <= 220 {
        return Some(normalized);
    }
    for sentence in normalized
        .split_terminator(['.', '!', '?'])
        .map(str::trim)
        .filter(|sentence| sentence.len() >= 16)
    {
        if sentence.len() <= 220
            && !is_noisy_learning_text(sentence)
            && !is_meta_reasoning_fragment(sentence)
        {
            return Some(sentence.to_string());
        }
    }
    None
}

pub(crate) fn compact_causal_summary(
    cause: &str,
    effect: &str,
    mechanism: &str,
) -> Option<(String, String, String)> {
    let cause = compact_grounded_claim(cause)?;
    let effect = compact_grounded_claim(effect)?;
    let mechanism = normalize_learning_text(mechanism);
    if mechanism.is_empty() {
        return Some((cause, effect, String::new()));
    }
    if is_noisy_learning_text(&mechanism) {
        return None;
    }
    let mechanism = if mechanism.len() > 96 {
        mechanism
            .split_terminator(['.', '!', '?'])
            .map(str::trim)
            .find(|part| !part.is_empty() && part.len() <= 96)
            .unwrap_or("")
            .to_string()
    } else {
        mechanism
    };
    Some((cause, effect, mechanism))
}

pub(crate) fn compact_artifact_probe_text(
    title: &str,
    payload: &serde_json::Value,
) -> Option<String> {
    if let Some(expr) = payload
        .get("expression")
        .and_then(serde_json::Value::as_str)
    {
        if let Some(compact) = compact_grounded_claim(expr) {
            return Some(compact);
        }
    }
    if let Some(subject) = payload.get("subject").and_then(serde_json::Value::as_str) {
        if let Some(compact) = compact_grounded_claim(subject) {
            return Some(compact);
        }
    }
    if let Some(cause) = payload.get("cause").and_then(serde_json::Value::as_str) {
        if let Some(compact) = compact_grounded_claim(cause) {
            return Some(compact);
        }
    }
    compact_grounded_claim(title).filter(|compact| {
        let lower = compact.to_ascii_lowercase();
        !lower.starts_with("task from ")
            && !lower.starts_with("learned file ")
            && !lower.starts_with("relation ")
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_grounded_claim_rejects_worked_solution_scaffold() {
        assert!(compact_grounded_claim(
            "### 1. Problem Statement Solve x. Solution Strategy: We will factor. Final Answer: 4"
        )
        .is_none());
        assert!(compact_grounded_claim("We will solve for y and then convert back to x").is_none());
    }

    #[test]
    fn compact_grounded_claim_keeps_short_real_claims() {
        assert_eq!(
            compact_grounded_claim(
                "A retry policy must distinguish transient failures from deterministic validation failures"
            )
            .as_deref(),
            Some(
                "A retry policy must distinguish transient failures from deterministic validation failures"
            )
        );
    }
}
