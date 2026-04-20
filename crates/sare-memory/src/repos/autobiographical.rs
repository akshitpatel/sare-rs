use anyhow::Result;
use rusqlite::params;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LearningEpisode {
    pub id: String,
    pub timestamp: f64,
    pub event_type: String,
    pub domain: String,
    pub description: String,
    pub importance: f64,
    pub related_rules: Vec<String>,
    pub emotional_valence: f64,
}

pub struct AutobiographicalRepo<'a> {
    db: &'a mut crate::Db,
}

impl<'a> AutobiographicalRepo<'a> {
    pub fn new(db: &'a mut crate::Db) -> Self {
        Self { db }
    }

    pub fn insert_episode(&self, ep: &LearningEpisode) -> Result<()> {
        let rules_json = serde_json::to_string(&ep.related_rules)?;
        self.db.conn().execute(
            "INSERT OR REPLACE INTO autobiographical_episodes 
             (id, timestamp, event_type, domain, description, importance, related_rules, emotional_valence) 
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![
                ep.id,
                ep.timestamp,
                ep.event_type,
                ep.domain,
                ep.description,
                ep.importance,
                rules_json,
                ep.emotional_valence
            ],
        )?;
        Ok(())
    }

    pub fn insert_trajectory(
        &self,
        domain: &str,
        timestamp: f64,
        mastery_level: f64,
    ) -> Result<()> {
        self.db.conn().execute(
            "INSERT OR IGNORE INTO autobiographical_trajectories (domain, timestamp, mastery_level) VALUES (?1, ?2, ?3)",
            params![domain, timestamp, mastery_level],
        )?;
        Ok(())
    }

    pub fn get_recent_episodes(&self, limit: usize) -> Result<Vec<LearningEpisode>> {
        let mut stmt = self.db.conn().prepare(
            "SELECT id, timestamp, event_type, domain, description, importance, related_rules, emotional_valence
             FROM autobiographical_episodes ORDER BY timestamp DESC LIMIT ?1"
        )?;
        let eps = stmt.query_map([limit], |row| {
            let rules_json: String = row.get(6)?;
            let related_rules: Vec<String> = serde_json::from_str(&rules_json).unwrap_or_default();
            Ok(LearningEpisode {
                id: row.get(0)?,
                timestamp: row.get(1)?,
                event_type: row.get(2)?,
                domain: row.get(3)?,
                description: row.get(4)?,
                importance: row.get(5)?,
                related_rules,
                emotional_valence: row.get(7)?,
            })
        })?;
        let mut result = Vec::new();
        for ep in eps {
            result.push(ep?);
        }
        Ok(result)
    }

    /// Generate a coherent autobiographical narrative from recent episodes.
    ///
    /// Groups episodes by domain, builds a timeline, and returns a text
    /// description of the system's learning journey.  Used by `/api/identity`
    /// and the dashboard narrative panel.
    pub fn generate_narrative(&self, limit: usize) -> Result<String> {
        let episodes = self.get_recent_episodes(limit)?;
        if episodes.is_empty() {
            return Ok(
                "No learning history recorded yet. The mind is in its earliest stage.".to_string(),
            );
        }

        // Group by domain to build per-domain summaries.
        let mut by_domain: std::collections::BTreeMap<String, Vec<&LearningEpisode>> =
            std::collections::BTreeMap::new();
        for ep in &episodes {
            by_domain.entry(ep.domain.clone()).or_default().push(ep);
        }

        let mut parts: Vec<String> = Vec::new();

        // Opening: describe breadth.
        parts.push(format!(
            "Over {} recorded learning events spanning {} domain{}, this mind has built a growing understanding of the world.",
            episodes.len(),
            by_domain.len(),
            if by_domain.len() == 1 { "" } else { "s" }
        ));

        // Per-domain digest.
        for (domain, domain_eps) in &by_domain {
            let high_importance: Vec<_> =
                domain_eps.iter().filter(|e| e.importance >= 0.7).collect();
            let avg_valence: f64 = domain_eps.iter().map(|e| e.emotional_valence).sum::<f64>()
                / domain_eps.len() as f64;
            let mood = if avg_valence > 0.3 {
                "positive"
            } else if avg_valence < -0.3 {
                "challenging"
            } else {
                "neutral"
            };

            if high_importance.is_empty() {
                parts.push(format!(
                    "In {}: {} events recorded with {} emotional tone.",
                    domain,
                    domain_eps.len(),
                    mood
                ));
            } else {
                let highlight = &high_importance[0].description;
                parts.push(format!(
                    "In {}: {} significant events, most notably — {}",
                    domain,
                    high_importance.len(),
                    highlight
                ));
            }
        }

        // Most recent pivotal moment.
        if let Some(pivotal) = episodes.iter().max_by(|a, b| {
            a.importance
                .partial_cmp(&b.importance)
                .unwrap_or(std::cmp::Ordering::Equal)
        }) {
            parts.push(format!(
                "The highest-importance event: '{}' (domain: {}, importance: {:.2}).",
                pivotal.description, pivotal.domain, pivotal.importance
            ));
        }

        // Dominant emotion.
        let overall_valence: f64 =
            episodes.iter().map(|e| e.emotional_valence).sum::<f64>() / episodes.len() as f64;
        let overall_mood = if overall_valence > 0.4 {
            "This mind reports an overall positive learning experience."
        } else if overall_valence < -0.4 {
            "This mind has encountered significant challenges in its learning path."
        } else {
            "The learning experience has been measured and steady."
        };
        parts.push(overall_mood.to_string());

        Ok(parts.join(" "))
    }

    /// Episode count.
    pub fn count(&self) -> Result<usize> {
        let n: i64 = self.db.conn().query_row(
            "SELECT COUNT(*) FROM autobiographical_episodes",
            [],
            |r| r.get(0),
        )?;
        Ok(n as usize)
    }
}
