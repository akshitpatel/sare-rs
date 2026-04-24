use anyhow::Result;
use rusqlite::{params, OptionalExtension};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use serde_json::Value;

use crate::schema::Db;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub enum AbstractionKind {
    RewriteRule,
    ProcedureSchema,
    CausalSchema,
    RelationFrame,
    ConceptSchema,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AbstractionStatus {
    Candidate,
    EvalVerified,
    TransferQueued,
    TransferVerified,
    Active,
    Decayed,
    Rejected,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AbstractionOrigin {
    RuleInduction,
    Reflection,
    GroundedSolver,
    FactInference,
    AnalogyProjection,
    Synthesizer,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AbstractionRecord {
    pub id: String,
    pub kind: AbstractionKind,
    pub status: AbstractionStatus,
    pub origin: AbstractionOrigin,
    pub canonical_form: String,
    pub description: String,
    pub domain: String,
    pub source_domains: Vec<String>,
    pub representation_family: String,
    pub structural_role: Option<String>,
    pub prerequisites: Vec<String>,
    pub invariants: Vec<String>,
    pub support_count: usize,
    pub eval_pass_rate: f64,
    pub transfer_pass_rate: f64,
    pub retention_pass_rate: f64,
    pub confidence: f64,
    pub novelty: f64,
    pub reuse_count: u64,
    pub failure_count: u64,
    pub last_verified_at: Option<String>,
    pub last_transfer_at: Option<String>,
    pub last_used_at: Option<String>,
    pub payload: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct AbstractionEvidence {
    pub abstraction_id: String,
    pub evidence_kind: String,
    pub domain: String,
    pub episode_uuid: Option<String>,
    pub task_key: Option<String>,
    pub artifact_key: Option<String>,
    pub support_weight: f64,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum TransferDistance {
    Near,
    Mid,
    Far,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TransferOpportunity {
    pub id: String,
    pub abstraction_id: String,
    pub source_domain: String,
    pub target_domain: String,
    pub target_representation_family: String,
    pub mapping: Value,
    pub expected_invariants: Vec<String>,
    pub distance: TransferDistance,
    pub confidence: f64,
    pub status: String,
    pub generated_from: String,
    pub created_at: String,
    pub last_attempt_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PredictionLedgerEntry {
    pub id: String,
    pub domain: String,
    pub source_kind: String,
    pub expression: String,
    pub predicted_answer: Option<String>,
    pub predicted_transform: Option<String>,
    pub predicted_mechanism: Option<String>,
    pub expected_evidence: Vec<String>,
    pub actual_answer: Option<String>,
    pub actual_transform: Option<String>,
    pub actual_mechanism: Option<String>,
    pub observed_evidence: Vec<String>,
    pub solved: bool,
    pub surprise: f64,
    pub abstraction_id: Option<String>,
    pub transfer_opportunity_id: Option<String>,
    pub created_at: String,
}

pub struct AbstractionRepo<'a> {
    db: &'a Db,
}

impl<'a> AbstractionRepo<'a> {
    pub fn new(db: &'a Db) -> Self {
        Self { db }
    }

    pub fn upsert(&self, record: &AbstractionRecord) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO abstractions (
                id, kind, status, origin, canonical_form, description, domain,
                source_domains_json, representation_family, structural_role,
                prerequisites_json, invariants_json, support_count,
                eval_pass_rate, transfer_pass_rate, retention_pass_rate,
                confidence, novelty, reuse_count, failure_count,
                last_verified_at, last_transfer_at, last_used_at, payload_json
             ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7,
                ?8, ?9, ?10,
                ?11, ?12, ?13,
                ?14, ?15, ?16,
                ?17, ?18, ?19, ?20,
                ?21, ?22, ?23, ?24
             )
             ON CONFLICT(canonical_form, domain, kind) DO UPDATE SET
                status = excluded.status,
                origin = excluded.origin,
                description = excluded.description,
                source_domains_json = excluded.source_domains_json,
                representation_family = excluded.representation_family,
                structural_role = excluded.structural_role,
                prerequisites_json = excluded.prerequisites_json,
                invariants_json = excluded.invariants_json,
                support_count = excluded.support_count,
                eval_pass_rate = excluded.eval_pass_rate,
                transfer_pass_rate = excluded.transfer_pass_rate,
                retention_pass_rate = excluded.retention_pass_rate,
                confidence = excluded.confidence,
                novelty = excluded.novelty,
                reuse_count = excluded.reuse_count,
                failure_count = excluded.failure_count,
                last_verified_at = excluded.last_verified_at,
                last_transfer_at = excluded.last_transfer_at,
                last_used_at = excluded.last_used_at,
                payload_json = excluded.payload_json,
                updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')",
            params![
                record.id,
                enum_text(&record.kind)?,
                enum_text(&record.status)?,
                enum_text(&record.origin)?,
                record.canonical_form,
                record.description,
                record.domain,
                json_text(&record.source_domains)?,
                record.representation_family,
                record.structural_role,
                json_text(&record.prerequisites)?,
                json_text(&record.invariants)?,
                record.support_count as i64,
                record.eval_pass_rate,
                record.transfer_pass_rate,
                record.retention_pass_rate,
                record.confidence,
                record.novelty,
                record.reuse_count as i64,
                record.failure_count as i64,
                record.last_verified_at,
                record.last_transfer_at,
                record.last_used_at,
                json_text(&record.payload)?,
            ],
        )?;
        Ok(())
    }

    pub fn get(&self, id: &str) -> Result<Option<AbstractionRecord>> {
        self.db
            .conn()
            .query_row(
                "SELECT id, kind, status, origin, canonical_form, description, domain,
                        source_domains_json, representation_family, structural_role,
                        prerequisites_json, invariants_json, support_count,
                        eval_pass_rate, transfer_pass_rate, retention_pass_rate,
                        confidence, novelty, reuse_count, failure_count,
                        last_verified_at, last_transfer_at, last_used_at, payload_json
                 FROM abstractions WHERE id = ?1",
                params![id],
                row_to_abstraction,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn by_status(
        &self,
        status: AbstractionStatus,
        limit: usize,
    ) -> Result<Vec<AbstractionRecord>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, kind, status, origin, canonical_form, description, domain,
                    source_domains_json, representation_family, structural_role,
                    prerequisites_json, invariants_json, support_count,
                    eval_pass_rate, transfer_pass_rate, retention_pass_rate,
                    confidence, novelty, reuse_count, failure_count,
                    last_verified_at, last_transfer_at, last_used_at, payload_json
             FROM abstractions
             WHERE status = ?1
             ORDER BY confidence DESC, support_count DESC, canonical_form ASC
             LIMIT ?2",
        )?;
        let rows: Result<Vec<_>, _> = stmt
            .query_map(
                params![enum_text(&status)?, limit as i64],
                row_to_abstraction,
            )?
            .collect();
        Ok(rows?)
    }

    pub fn active(&self, limit: usize) -> Result<Vec<AbstractionRecord>> {
        self.by_status(AbstractionStatus::Active, limit)
    }

    pub fn increment_reuse(&self, id: &str, success: bool) -> Result<()> {
        let (reuse_delta, failure_delta) = if success { (1i64, 0i64) } else { (0, 1) };
        self.db.conn().execute(
            "UPDATE abstractions
             SET reuse_count = reuse_count + ?2,
                 failure_count = failure_count + ?3,
                 last_used_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now'),
                 updated_at = strftime('%Y-%m-%dT%H:%M:%fZ', 'now')
             WHERE id = ?1",
            params![id, reuse_delta, failure_delta],
        )?;
        Ok(())
    }

    pub fn record_evidence(&self, evidence: &AbstractionEvidence) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO abstraction_evidence (
                abstraction_id, evidence_kind, domain, episode_uuid,
                task_key, artifact_key, support_weight, metadata_json
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                evidence.abstraction_id,
                evidence.evidence_kind,
                evidence.domain,
                evidence.episode_uuid,
                evidence.task_key,
                evidence.artifact_key,
                evidence.support_weight,
                json_text(&evidence.metadata)?,
            ],
        )?;
        Ok(())
    }

    pub fn pending_transfer(&self, limit: usize) -> Result<Vec<TransferOpportunity>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, abstraction_id, source_domain, target_domain,
                    target_representation_family, mapping_json,
                    expected_invariants_json, distance, confidence,
                    status, generated_from, created_at, last_attempt_at
             FROM transfer_opportunities
             WHERE status = 'pending'
             ORDER BY confidence DESC, created_at ASC
             LIMIT ?1",
        )?;
        let rows: Result<Vec<_>, _> = stmt
            .query_map(params![limit as i64], row_to_transfer_opportunity)?
            .collect();
        Ok(rows?)
    }

    pub fn transfer_by_id(&self, id: &str) -> Result<Option<TransferOpportunity>> {
        self.db
            .conn()
            .query_row(
                "SELECT id, abstraction_id, source_domain, target_domain,
                        target_representation_family, mapping_json,
                        expected_invariants_json, distance, confidence,
                        status, generated_from, created_at, last_attempt_at
                 FROM transfer_opportunities
                 WHERE id = ?1",
                params![id],
                row_to_transfer_opportunity,
            )
            .optional()
            .map_err(Into::into)
    }

    pub fn transfer_for_abstraction(
        &self,
        abstraction_id: &str,
        limit: usize,
    ) -> Result<Vec<TransferOpportunity>> {
        let mut stmt = self.db.conn().prepare_cached(
            "SELECT id, abstraction_id, source_domain, target_domain,
                    target_representation_family, mapping_json,
                    expected_invariants_json, distance, confidence,
                    status, generated_from, created_at, last_attempt_at
             FROM transfer_opportunities
             WHERE abstraction_id = ?1
             ORDER BY created_at ASC, confidence DESC
             LIMIT ?2",
        )?;
        let rows: Result<Vec<_>, _> = stmt
            .query_map(
                params![abstraction_id, limit as i64],
                row_to_transfer_opportunity,
            )?
            .collect();
        Ok(rows?)
    }

    pub fn upsert_transfer(&self, opportunity: &TransferOpportunity) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO transfer_opportunities (
                id, abstraction_id, source_domain, target_domain,
                target_representation_family, mapping_json,
                expected_invariants_json, distance, confidence,
                status, generated_from, created_at, last_attempt_at
             ) VALUES (
                ?1, ?2, ?3, ?4,
                ?5, ?6,
                ?7, ?8, ?9,
                ?10, ?11, ?12, ?13
             )
             ON CONFLICT(id) DO UPDATE SET
                abstraction_id = excluded.abstraction_id,
                source_domain = excluded.source_domain,
                target_domain = excluded.target_domain,
                target_representation_family = excluded.target_representation_family,
                mapping_json = excluded.mapping_json,
                expected_invariants_json = excluded.expected_invariants_json,
                distance = excluded.distance,
                confidence = excluded.confidence,
                status = excluded.status,
                generated_from = excluded.generated_from,
                created_at = excluded.created_at,
                last_attempt_at = excluded.last_attempt_at",
            params![
                opportunity.id,
                opportunity.abstraction_id,
                opportunity.source_domain,
                opportunity.target_domain,
                opportunity.target_representation_family,
                json_text(&opportunity.mapping)?,
                json_text(&opportunity.expected_invariants)?,
                enum_text(&opportunity.distance)?,
                opportunity.confidence,
                opportunity.status,
                opportunity.generated_from,
                opportunity.created_at,
                opportunity.last_attempt_at,
            ],
        )?;
        Ok(())
    }

    pub fn record_prediction(&self, entry: &PredictionLedgerEntry) -> Result<()> {
        self.db.conn().execute(
            "INSERT INTO prediction_ledger (
                id, domain, source_kind, expression,
                predicted_answer, predicted_transform, predicted_mechanism,
                expected_evidence_json, actual_answer, actual_transform,
                actual_mechanism, observed_evidence_json, solved, surprise,
                abstraction_id, transfer_opportunity_id, created_at
            ) VALUES (
                ?1, ?2, ?3, ?4,
                ?5, ?6, ?7,
                ?8, ?9, ?10,
                ?11, ?12, ?13, ?14,
                ?15, ?16, ?17
            )
            ON CONFLICT(id) DO UPDATE SET
                domain = excluded.domain,
                source_kind = excluded.source_kind,
                expression = excluded.expression,
                predicted_answer = excluded.predicted_answer,
                predicted_transform = excluded.predicted_transform,
                predicted_mechanism = excluded.predicted_mechanism,
                expected_evidence_json = excluded.expected_evidence_json,
                actual_answer = excluded.actual_answer,
                actual_transform = excluded.actual_transform,
                actual_mechanism = excluded.actual_mechanism,
                observed_evidence_json = excluded.observed_evidence_json,
                solved = excluded.solved,
                surprise = excluded.surprise,
                abstraction_id = excluded.abstraction_id,
                transfer_opportunity_id = excluded.transfer_opportunity_id,
                created_at = excluded.created_at",
            params![
                entry.id,
                entry.domain,
                entry.source_kind,
                entry.expression,
                entry.predicted_answer,
                entry.predicted_transform,
                entry.predicted_mechanism,
                json_text(&entry.expected_evidence)?,
                entry.actual_answer,
                entry.actual_transform,
                entry.actual_mechanism,
                json_text(&entry.observed_evidence)?,
                entry.solved as i64,
                entry.surprise,
                entry.abstraction_id,
                entry.transfer_opportunity_id,
                entry.created_at,
            ],
        )?;
        Ok(())
    }
}

fn row_to_abstraction(row: &rusqlite::Row<'_>) -> rusqlite::Result<AbstractionRecord> {
    Ok(AbstractionRecord {
        id: row.get(0)?,
        kind: enum_from_text(row.get::<_, String>(1)?)?,
        status: enum_from_text(row.get::<_, String>(2)?)?,
        origin: enum_from_text(row.get::<_, String>(3)?)?,
        canonical_form: row.get(4)?,
        description: row.get(5)?,
        domain: row.get(6)?,
        source_domains: json_from_text(&row.get::<_, String>(7)?)?,
        representation_family: row.get(8)?,
        structural_role: row.get(9)?,
        prerequisites: json_from_text(&row.get::<_, String>(10)?)?,
        invariants: json_from_text(&row.get::<_, String>(11)?)?,
        support_count: row.get::<_, i64>(12)? as usize,
        eval_pass_rate: row.get(13)?,
        transfer_pass_rate: row.get(14)?,
        retention_pass_rate: row.get(15)?,
        confidence: row.get(16)?,
        novelty: row.get(17)?,
        reuse_count: row.get::<_, i64>(18)? as u64,
        failure_count: row.get::<_, i64>(19)? as u64,
        last_verified_at: row.get(20)?,
        last_transfer_at: row.get(21)?,
        last_used_at: row.get(22)?,
        payload: json_from_text(&row.get::<_, String>(23)?)?,
    })
}

fn row_to_transfer_opportunity(row: &rusqlite::Row<'_>) -> rusqlite::Result<TransferOpportunity> {
    Ok(TransferOpportunity {
        id: row.get(0)?,
        abstraction_id: row.get(1)?,
        source_domain: row.get(2)?,
        target_domain: row.get(3)?,
        target_representation_family: row.get(4)?,
        mapping: json_from_text(&row.get::<_, String>(5)?)?,
        expected_invariants: json_from_text(&row.get::<_, String>(6)?)?,
        distance: enum_from_text(row.get::<_, String>(7)?)?,
        confidence: row.get(8)?,
        status: row.get(9)?,
        generated_from: row.get(10)?,
        created_at: row.get(11)?,
        last_attempt_at: row.get(12)?,
    })
}

fn enum_text<T: Serialize>(value: &T) -> Result<String> {
    serde_json::to_value(value)?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| anyhow::anyhow!("enum did not serialize to string"))
}

fn enum_from_text<T: DeserializeOwned>(text: String) -> rusqlite::Result<T> {
    serde_json::from_value(Value::String(text)).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(err))
    })
}

fn json_text<T: Serialize>(value: &T) -> Result<String> {
    Ok(serde_json::to_string(value)?)
}

fn json_from_text<T: DeserializeOwned>(text: &str) -> rusqlite::Result<T> {
    serde_json::from_str(text).map_err(|err| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Text, Box::new(err))
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sample_abstraction() -> AbstractionRecord {
        AbstractionRecord {
            id: "abstraction::identity::algebra".into(),
            kind: AbstractionKind::RewriteRule,
            status: AbstractionStatus::Candidate,
            origin: AbstractionOrigin::RuleInduction,
            canonical_form: "x + 0 => x".into(),
            description: "additive identity".into(),
            domain: "algebra".into(),
            source_domains: vec!["algebra".into()],
            representation_family: "symbolic".into(),
            structural_role: Some("identity".into()),
            prerequisites: vec!["number".into()],
            invariants: vec!["value_preserved".into()],
            support_count: 2,
            eval_pass_rate: 0.0,
            transfer_pass_rate: 0.0,
            retention_pass_rate: 0.0,
            confidence: 0.4,
            novelty: 0.8,
            reuse_count: 0,
            failure_count: 0,
            last_verified_at: None,
            last_transfer_at: None,
            last_used_at: None,
            payload: json!({"lhs":"x+0","rhs":"x"}),
        }
    }

    fn sample_evidence() -> AbstractionEvidence {
        AbstractionEvidence {
            abstraction_id: "abstraction::identity::algebra".into(),
            evidence_kind: "episode".into(),
            domain: "algebra".into(),
            episode_uuid: Some("episode-1".into()),
            task_key: Some("identity".into()),
            artifact_key: None,
            support_weight: 1.0,
            metadata: json!({"source":"eval"}),
        }
    }

    fn sample_transfer() -> TransferOpportunity {
        TransferOpportunity {
            id: "transfer::identity::technology".into(),
            abstraction_id: "abstraction::identity::algebra".into(),
            source_domain: "algebra".into(),
            target_domain: "technology".into(),
            target_representation_family: "grounded".into(),
            mapping: json!({"identity":"no-op"}),
            expected_invariants: vec!["effect_preserved".into()],
            distance: TransferDistance::Mid,
            confidence: 0.63,
            status: "pending".into(),
            generated_from: "analogy".into(),
            created_at: "2026-04-21T00:00:00Z".into(),
            last_attempt_at: None,
        }
    }

    fn sample_prediction() -> PredictionLedgerEntry {
        PredictionLedgerEntry {
            id: "prediction::technology::queue_depth".into(),
            domain: "technology".into(),
            source_kind: "transfer_probe".into(),
            expression: "queue depth rises".into(),
            predicted_answer: Some("throughput drops".into()),
            predicted_transform: Some("identity".into()),
            predicted_mechanism: Some("saturation".into()),
            expected_evidence: vec!["queue".into(), "throughput".into()],
            actual_answer: Some("throughput drops".into()),
            actual_transform: Some("identity".into()),
            actual_mechanism: Some("saturation".into()),
            observed_evidence: vec!["queue".into(), "throughput".into()],
            solved: true,
            surprise: 0.1,
            abstraction_id: Some("abstraction::identity::algebra".into()),
            transfer_opportunity_id: Some("transfer::identity::technology".into()),
            created_at: "2026-04-21T00:00:00Z".into(),
        }
    }

    #[test]
    fn abstraction_round_trip() {
        let db = Db::open_in_memory().unwrap();
        let repo = AbstractionRepo::new(&db);
        let record = sample_abstraction();
        repo.upsert(&record).unwrap();
        let found = repo.get(&record.id).unwrap().unwrap();
        assert_eq!(found, record);
        assert_eq!(
            repo.by_status(AbstractionStatus::Candidate, 10).unwrap(),
            vec![record]
        );
    }

    #[test]
    fn abstraction_dedup_by_canonical_form() {
        let db = Db::open_in_memory().unwrap();
        let repo = AbstractionRepo::new(&db);
        let first = sample_abstraction();
        let mut second = sample_abstraction();
        second.id = "abstraction::duplicate".into();
        second.description = "updated identity".into();
        second.support_count = 7;
        second.status = AbstractionStatus::EvalVerified;
        repo.upsert(&first).unwrap();
        repo.upsert(&second).unwrap();

        let count: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM abstractions", [], |row| row.get(0))
            .unwrap();
        assert_eq!(count, 1);

        let row = repo
            .by_status(AbstractionStatus::EvalVerified, 10)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        assert_eq!(row.description, "updated identity");
        assert_eq!(row.support_count, 7);
        assert_eq!(row.canonical_form, first.canonical_form);
    }

    #[test]
    fn abstraction_evidence_fk_cascade() {
        let db = Db::open_in_memory().unwrap();
        let repo = AbstractionRepo::new(&db);
        repo.upsert(&sample_abstraction()).unwrap();
        repo.record_evidence(&sample_evidence()).unwrap();
        let before: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM abstraction_evidence", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(before, 1);
        db.conn()
            .execute(
                "DELETE FROM abstractions WHERE id = ?1",
                params!["abstraction::identity::algebra"],
            )
            .unwrap();
        let after: i64 = db
            .conn()
            .query_row("SELECT COUNT(*) FROM abstraction_evidence", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(after, 0);
    }

    #[test]
    fn transfer_opportunity_round_trip() {
        let db = Db::open_in_memory().unwrap();
        let repo = AbstractionRepo::new(&db);
        repo.upsert(&sample_abstraction()).unwrap();
        repo.upsert_transfer(&sample_transfer()).unwrap();
        let pending = repo.pending_transfer(10).unwrap();
        assert_eq!(pending, vec![sample_transfer()]);
    }

    #[test]
    fn prediction_ledger_round_trip() {
        let db = Db::open_in_memory().unwrap();
        let repo = AbstractionRepo::new(&db);
        repo.upsert(&sample_abstraction()).unwrap();
        repo.upsert_transfer(&sample_transfer()).unwrap();
        repo.record_prediction(&sample_prediction()).unwrap();
        let row: PredictionLedgerEntry = db
            .conn()
            .query_row(
                "SELECT id, domain, source_kind, expression, predicted_answer,
                        predicted_transform, predicted_mechanism,
                        expected_evidence_json, actual_answer, actual_transform,
                        actual_mechanism, observed_evidence_json, solved, surprise,
                        abstraction_id, transfer_opportunity_id, created_at
                 FROM prediction_ledger WHERE id = ?1",
                params!["prediction::technology::queue_depth"],
                |row| {
                    Ok(PredictionLedgerEntry {
                        id: row.get(0)?,
                        domain: row.get(1)?,
                        source_kind: row.get(2)?,
                        expression: row.get(3)?,
                        predicted_answer: row.get(4)?,
                        predicted_transform: row.get(5)?,
                        predicted_mechanism: row.get(6)?,
                        expected_evidence: json_from_text(&row.get::<_, String>(7)?)?,
                        actual_answer: row.get(8)?,
                        actual_transform: row.get(9)?,
                        actual_mechanism: row.get(10)?,
                        observed_evidence: json_from_text(&row.get::<_, String>(11)?)?,
                        solved: row.get::<_, i64>(12)? != 0,
                        surprise: row.get(13)?,
                        abstraction_id: row.get(14)?,
                        transfer_opportunity_id: row.get(15)?,
                        created_at: row.get(16)?,
                    })
                },
            )
            .unwrap();
        assert_eq!(row, sample_prediction());
    }
}
