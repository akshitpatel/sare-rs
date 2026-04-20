//! Importer for `data/memory/world_model_v2.json` → SARE SQLite.
//!
//! Schema verified against the live file 2026-04-17:
//!   {
//!     "facts": { "<domain>": [ {domain, fact, confidence, source,
//!                               timestamp, contradicts}, ... ] },
//!     "causal_links": { "<key>": {cause, effect, mechanism, confidence,
//!                                 domain, evidence_count, ...} },
//!     "beliefs": { "<key>": {subject, predicate, value, key, confidence,
//!                            evidence_for, evidence_against, domain,
//!                            strength, last_updated, valid_until} },
//!     "schemas": { "<name>": {name, slots, constraints, examples, ...} },
//!     ...
//!   }
//!
//! The Python form uses floats-since-epoch for timestamps; we convert
//! to RFC3339 UTC strings on insert.

use crate::import::{ImportReport, SectionReport};
use anyhow::{Context, Result};
use chrono::{DateTime, TimeZone, Utc};
use sare_memory::{Belief, CausalLink, Db, Fact, WorldModelRepo};
use serde_json::Value;
use std::fs;
use std::path::Path;

/// Import a `world_model_v2.json` file into the given DB.
///
/// Idempotent: reruns upsert, so duplicate calls leave row counts unchanged.
pub fn import_world_model(path: impl AsRef<Path>, db: &mut Db) -> Result<ImportReport> {
    let path = path.as_ref();
    tracing::info!(path = %path.display(), "importing world_model");

    let raw = fs::read_to_string(path).with_context(|| format!("read {}", path.display()))?;
    let root: Value = serde_json::from_str(&raw).context("parse world_model_v2.json")?;

    let mut report = ImportReport::default();
    report.add_section(import_facts(db, &root)?);
    report.add_section(import_causal_links(db, &root)?);
    report.add_section(import_beliefs(db, &root)?);
    report.add_section(import_schemas(db, &root)?);

    tracing::info!(
        imported = report.records_imported,
        seen = report.records_seen,
        skipped = report.records_skipped,
        "world_model import complete"
    );
    Ok(report)
}

// ── Facts ────────────────────────────────────────────────────────────────────

fn import_facts(db: &mut Db, root: &Value) -> Result<SectionReport> {
    let mut section = SectionReport {
        name: "facts".into(),
        ..Default::default()
    };
    let Some(facts) = root.get("facts").and_then(Value::as_object) else {
        return Ok(section);
    };

    let mut batch: Vec<Fact> = Vec::new();
    for (domain_name, fact_list) in facts.iter() {
        let Some(arr) = fact_list.as_array() else {
            continue;
        };
        for item in arr {
            section.seen += 1;
            let obj = match item.as_object() {
                Some(o) => o,
                None => {
                    section.skipped += 1;
                    continue;
                }
            };
            let subject = obj
                .get("fact")
                .and_then(Value::as_str)
                .or_else(|| obj.get("subject").and_then(Value::as_str))
                .unwrap_or("")
                .to_string();
            let predicate = obj
                .get("predicate")
                .and_then(Value::as_str)
                .unwrap_or("asserts")
                .to_string();
            let value = obj
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let confidence = obj.get("confidence").and_then(Value::as_f64).unwrap_or(0.5);
            let source = obj
                .get("source")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let trust = obj
                .get("trust")
                .and_then(Value::as_f64)
                .unwrap_or(confidence);
            let evidence_for = obj.get("evidence_for").and_then(Value::as_i64).unwrap_or(0);
            let evidence_against = obj
                .get("evidence_against")
                .and_then(Value::as_i64)
                .unwrap_or(0);
            let strength = obj
                .get("strength")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();

            if subject.is_empty() {
                section.skipped += 1;
                continue;
            }

            batch.push(Fact {
                domain: obj
                    .get("domain")
                    .and_then(Value::as_str)
                    .unwrap_or(domain_name)
                    .to_string(),
                subject,
                predicate,
                value,
                key: obj
                    .get("key")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string(),
                confidence,
                trust,
                evidence_for,
                evidence_against,
                strength,
                valid_until: parse_optional_ts(obj.get("valid_until")),
                source,
            });

            if batch.len() >= 5_000 {
                section.imported += WorldModelRepo::upsert_facts(db, &batch)?;
                batch.clear();
            }
        }
    }
    if !batch.is_empty() {
        section.imported += WorldModelRepo::upsert_facts(db, &batch)?;
    }
    Ok(section)
}

// ── Causal links ─────────────────────────────────────────────────────────────

fn import_causal_links(db: &mut Db, root: &Value) -> Result<SectionReport> {
    let mut section = SectionReport {
        name: "causal_links".into(),
        ..Default::default()
    };
    let Some(links) = root.get("causal_links").and_then(Value::as_object) else {
        return Ok(section);
    };
    let repo = WorldModelRepo::new(db);
    for (_key, val) in links.iter() {
        section.seen += 1;
        let Some(obj) = val.as_object() else {
            section.skipped += 1;
            continue;
        };
        let cause = obj
            .get("cause")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let effect = obj
            .get("effect")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if cause.is_empty() || effect.is_empty() {
            section.skipped += 1;
            continue;
        }
        let link = CausalLink {
            domain: obj
                .get("domain")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            cause,
            effect,
            mechanism: obj
                .get("mechanism")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            confidence: obj.get("confidence").and_then(Value::as_f64).unwrap_or(0.5),
            evidence_count: obj
                .get("evidence_count")
                .and_then(Value::as_i64)
                .unwrap_or(0),
            last_observed: parse_optional_ts(obj.get("last_observed")),
        };
        repo.upsert_causal(&link)?;
        section.imported += 1;
    }
    Ok(section)
}

// ── Beliefs ──────────────────────────────────────────────────────────────────

fn import_beliefs(db: &mut Db, root: &Value) -> Result<SectionReport> {
    let mut section = SectionReport {
        name: "beliefs".into(),
        ..Default::default()
    };
    let Some(beliefs) = root.get("beliefs").and_then(Value::as_object) else {
        return Ok(section);
    };
    let repo = WorldModelRepo::new(db);
    for (_key, val) in beliefs.iter() {
        section.seen += 1;
        let Some(obj) = val.as_object() else {
            section.skipped += 1;
            continue;
        };
        let subject = obj
            .get("subject")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        let predicate = obj
            .get("predicate")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string();
        if subject.is_empty() && predicate.is_empty() {
            section.skipped += 1;
            continue;
        }
        let b = Belief {
            domain: obj
                .get("domain")
                .and_then(Value::as_str)
                .unwrap_or("general")
                .to_string(),
            subject,
            predicate,
            value: obj
                .get("value")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            key: obj
                .get("key")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
            confidence: obj.get("confidence").and_then(Value::as_f64).unwrap_or(0.5),
            evidence_for: obj.get("evidence_for").and_then(Value::as_i64).unwrap_or(0),
            evidence_against: obj
                .get("evidence_against")
                .and_then(Value::as_i64)
                .unwrap_or(0),
            strength: obj
                .get("strength")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string(),
            valid_until: parse_optional_ts(obj.get("valid_until")),
            last_updated: parse_optional_ts(obj.get("last_updated")),
        };
        repo.upsert_belief(&b)?;
        section.imported += 1;
    }
    Ok(section)
}

// ── Schemas ──────────────────────────────────────────────────────────────────

fn import_schemas(db: &mut Db, root: &Value) -> Result<SectionReport> {
    let mut section = SectionReport {
        name: "schemas".into(),
        ..Default::default()
    };
    let Some(schemas) = root.get("schemas").and_then(Value::as_object) else {
        return Ok(section);
    };

    let mut stmt = db.conn().prepare(
        "INSERT INTO schemas (domain, name, body_json, confidence, match_count)
         VALUES (?1, ?2, ?3, ?4, ?5)
         ON CONFLICT (domain, name) DO UPDATE SET
            body_json = excluded.body_json,
            confidence = excluded.confidence,
            match_count = excluded.match_count",
    )?;

    for (name, val) in schemas.iter() {
        section.seen += 1;
        let body_json = val.to_string();
        let domain = val
            .get("domain")
            .and_then(Value::as_str)
            .unwrap_or("general")
            .to_string();
        let confidence = val.get("confidence").and_then(Value::as_f64).unwrap_or(0.5);
        let match_count = val.get("match_count").and_then(Value::as_i64).unwrap_or(0);
        stmt.execute(rusqlite::params![
            domain,
            name,
            body_json,
            confidence,
            match_count
        ])?;
        section.imported += 1;
    }
    Ok(section)
}

// ── Helpers ──────────────────────────────────────────────────────────────────

/// Python world-model stores timestamps as float seconds since epoch. Also
/// accepts ISO-8601 strings and nulls.
fn parse_optional_ts(v: Option<&Value>) -> Option<DateTime<Utc>> {
    match v {
        None | Some(Value::Null) => None,
        Some(Value::Number(n)) => {
            let secs = n.as_f64()?;
            let whole = secs.trunc() as i64;
            let frac_ns = ((secs.fract().abs()) * 1_000_000_000.0) as u32;
            Utc.timestamp_opt(whole, frac_ns).single()
        }
        Some(Value::String(s)) => DateTime::parse_from_rfc3339(s)
            .ok()
            .map(|d| d.with_timezone(&Utc)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;

    fn write_temp_json(payload: &Value) -> tempfile::NamedTempFile {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        f.write_all(payload.to_string().as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn imports_minimal_world_model_shape() {
        let payload = json!({
            "version": "v2",
            "facts": {
                "arithmetic": [
                    {
                        "domain": "arithmetic",
                        "fact": "x + 0 = x",
                        "confidence": 0.99,
                        "source": "axiom"
                    },
                    {
                        "domain": "arithmetic",
                        "fact": "x * 1 = x",
                        "confidence": 0.99,
                        "source": "axiom"
                    }
                ],
                "logic": [
                    {"fact": "not not x = x", "confidence": 1.0}
                ]
            },
            "causal_links": {
                "x+0->x": {
                    "cause": "x + 0",
                    "effect": "x",
                    "mechanism": "zero is additive identity",
                    "confidence": 0.99,
                    "domain": "arithmetic",
                    "evidence_count": 3,
                    "last_observed": 1774259109.5912168
                }
            },
            "beliefs": {
                "domain:logic:solvable": {
                    "subject": "logic",
                    "predicate": "solvable",
                    "confidence": 1.0,
                    "evidence_for": 100,
                    "domain": "logic",
                    "strength": "certain"
                }
            },
            "schemas": {
                "arithmetic_identity": {
                    "name": "arithmetic_identity",
                    "slots": {"op": "operator"},
                    "domain": "arithmetic",
                    "confidence": 0.8
                }
            }
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_world_model(f.path(), &mut db).unwrap();

        assert_eq!(report.records_seen, 3 + 1 + 1 + 1);
        assert_eq!(report.records_imported, 3 + 1 + 1 + 1);
        assert_eq!(report.records_skipped, 0);

        let wm = WorldModelRepo::new(&db);
        assert_eq!(wm.fact_count().unwrap(), 3);
        assert_eq!(wm.causal_link_count().unwrap(), 1);
        assert_eq!(wm.belief_count().unwrap(), 1);
        assert_eq!(wm.schema_count().unwrap(), 1);
    }

    #[test]
    fn rerunning_import_is_idempotent() {
        let payload = json!({
            "facts": {"arithmetic": [{"fact": "x + 0 = x", "confidence": 0.9}]},
            "causal_links": {},
            "beliefs": {},
            "schemas": {}
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        import_world_model(f.path(), &mut db).unwrap();
        import_world_model(f.path(), &mut db).unwrap();
        let wm = WorldModelRepo::new(&db);
        // Upsert means duplicate keys don't add rows.
        assert_eq!(wm.fact_count().unwrap(), 1);
    }

    #[test]
    fn skips_malformed_entries() {
        let payload = json!({
            "facts": {
                "arithmetic": [
                    "not an object",
                    {"fact": ""},
                    {"fact": "valid", "confidence": 0.5}
                ]
            }
        });
        let f = write_temp_json(&payload);
        let mut db = Db::open_in_memory().unwrap();
        let report = import_world_model(f.path(), &mut db).unwrap();
        assert_eq!(report.records_seen, 3);
        assert_eq!(report.records_imported, 1);
        assert_eq!(report.records_skipped, 2);
    }

    #[test]
    fn parses_unix_epoch_timestamp() {
        let ts = parse_optional_ts(Some(&json!(1774259109.5912168)));
        assert!(ts.is_some());
    }

    #[test]
    fn parses_null_and_missing_timestamp() {
        assert!(parse_optional_ts(Some(&Value::Null)).is_none());
        assert!(parse_optional_ts(None).is_none());
    }
}
