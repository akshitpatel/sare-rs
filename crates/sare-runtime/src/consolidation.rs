use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::forgetting_prevention::ForgettingPrevention;
use anyhow::Result;
use bzip2::read::BzDecoder;
use chrono::Utc;
use sare_core::abstraction::TraceMiner;
use sare_memory::{
    CausalLink, ConceptFormationRepo, ConceptRule, Db, EpisodesRepo, Fact, LearningRepo,
    WorldModelRepo,
};
use serde::{Deserialize, Serialize};
use serde_json::json;

const DEFAULT_WIKI_DUMP: &str = "data/external_datasets/simplewiki-latest.xml.bz2";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConsolidationReport {
    pub concepts_upserted: usize,
    pub world_facts_upserted: usize,
    pub wiki_articles_processed: usize,
    pub wiki_articles_total: usize,
    pub brittle_concepts_downgraded: usize,
    pub brittle_beliefs_decayed: usize,
    pub contradiction_cleanup_candidates: usize,
    pub belief_merges: usize,
    pub dream_events_replayed: usize,
    pub dream_causal_edges_found: usize,
    pub rules_reinforced: usize,
    pub rules_protected: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WikipediaArticle {
    title: String,
    text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
struct DreamEvent {
    domain: String,
    transform: String,
    surprise: f64,
}

#[derive(Debug, Default)]
pub struct Consolidator;

impl Consolidator {
    pub fn run(&self, db: &Db) -> Result<ConsolidationReport> {
        let (rules_reinforced, rules_protected) = self.reinforce_successful_transforms(db, 200)?;
        let concepts_upserted = self.mine_episode_concepts(db, 500)?;
        let brittle_concepts_downgraded = self.rewrite_brittle_concepts(db)?;
        let (brittle_beliefs_decayed, contradiction_cleanup_candidates) =
            self.rewrite_brittle_beliefs(db)?;
        let belief_merges = self.merge_compatible_beliefs(db)?;
        let (dream_events_replayed, dream_causal_edges_found) =
            self.dream_replay_recent_surprise(db, 48)?;
        let (world_facts_upserted, wiki_articles_processed, wiki_articles_total) =
            self.ingest_wikipedia_batch(db, Path::new(DEFAULT_WIKI_DUMP), 25)?;
        let report = ConsolidationReport {
            concepts_upserted,
            world_facts_upserted,
            wiki_articles_processed,
            wiki_articles_total,
            brittle_concepts_downgraded,
            brittle_beliefs_decayed,
            contradiction_cleanup_candidates,
            belief_merges,
            dream_events_replayed,
            dream_causal_edges_found,
            rules_reinforced,
            rules_protected,
        };
        LearningRepo::new(db)
            .save_snapshot("sleep_consolidation", &serde_json::to_value(&report)?)?;
        Ok(report)
    }

    fn reinforce_successful_transforms(&self, db: &Db, limit: i64) -> Result<(usize, usize)> {
        let episodes = EpisodesRepo::new(db).recent_successes(limit)?;
        let mut transform_counts = std::collections::HashMap::<String, usize>::new();
        for episode in &episodes {
            for transform in &episode.transforms {
                *transform_counts.entry(transform.clone()).or_default() += 1;
            }
        }

        let mut ranked = transform_counts.into_iter().collect::<Vec<_>>();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let total_successes = episodes.len().max(1) as f64;
        let mut forgetting = ForgettingPrevention::load(db)?;
        let mut reinforced = 0usize;

        for (transform, freq) in ranked.into_iter().take(16) {
            let confidence = (0.68 + (freq as f64 / total_successes).min(0.27)).clamp(0.68, 0.95);
            for _ in 0..freq.min(24) {
                forgetting.record_usage(&transform, confidence, freq);
            }
            reinforced += 1;
        }

        let protected = forgetting.consolidate();
        forgetting.save(db)?;
        Ok((reinforced, protected))
    }

    fn dream_replay_recent_surprise(&self, db: &Db, limit: i64) -> Result<(usize, usize)> {
        let episodes = EpisodesRepo::new(db).recent_episodes(limit)?;
        let events = dream_events_from_episodes(&episodes);
        if events.is_empty() {
            LearningRepo::new(db).save_snapshot(
                "dream_consolidation",
                &json!({
                    "events_replayed": 0,
                    "causal_edges_found": 0,
                    "recent_discoveries": [],
                }),
            )?;
            return Ok((0, 0));
        }

        let world_repo = WorldModelRepo::new(db);
        let mut seen = std::collections::HashSet::<(String, String, String)>::new();
        let mut touched_domains = std::collections::HashSet::<String>::new();
        let mut discoveries = Vec::new();

        for (idx, surprise_event) in events.iter().enumerate() {
            for (offset, antecedent) in events.iter().skip(idx + 1).take(3).enumerate() {
                if antecedent.domain != surprise_event.domain
                    || antecedent.transform == surprise_event.transform
                {
                    continue;
                }
                let confidence = (0.8
                    * 0.6_f64.powi(offset as i32)
                    * (0.65 + surprise_event.surprise.min(2.0) * 0.15))
                    .clamp(0.4, 0.92);
                let key = (
                    surprise_event.domain.clone(),
                    antecedent.transform.clone(),
                    surprise_event.transform.clone(),
                );
                if !seen.insert(key.clone()) {
                    continue;
                }

                world_repo.upsert_causal(&CausalLink {
                    domain: surprise_event.domain.clone(),
                    cause: antecedent.transform.clone(),
                    effect: surprise_event.transform.clone(),
                    mechanism: "dream_replay".into(),
                    confidence,
                    evidence_count: 1,
                    last_observed: Some(Utc::now()),
                })?;
                touched_domains.insert(surprise_event.domain.clone());
                discoveries.push(json!({
                    "domain": surprise_event.domain,
                    "antecedent": antecedent.transform,
                    "consequent": surprise_event.transform,
                    "confidence": confidence,
                    "surprise": surprise_event.surprise,
                }));
            }
        }

        for domain in touched_domains {
            let _ = world_repo.promote_schema_from_cluster(&domain)?;
        }

        LearningRepo::new(db).save_snapshot(
            "dream_consolidation",
            &json!({
                "events_replayed": events.len(),
                "causal_edges_found": discoveries.len(),
                "recent_discoveries": discoveries.into_iter().take(10).collect::<Vec<_>>(),
            }),
        )?;
        Ok((events.len(), seen.len()))
    }

    fn mine_episode_concepts(&self, db: &Db, limit: i64) -> Result<usize> {
        let episodes = EpisodesRepo::new(db).recent_successes(limit)?;
        let repo = ConceptFormationRepo::new(db);
        let mut miners = std::collections::HashMap::<String, TraceMiner>::new();

        for episode in episodes {
            if episode.transforms.is_empty() {
                continue;
            }
            let energy = episode
                .metadata
                .get("energy_trajectory")
                .and_then(serde_json::Value::as_array)
                .map(|items| {
                    items
                        .iter()
                        .filter_map(serde_json::Value::as_f64)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let miner = miners.entry(episode.domain.clone()).or_default();
            if energy.is_empty() {
                miner.add_trace(episode.transforms.clone());
            } else {
                miner.add_trace_with_energy(episode.transforms.clone(), energy);
            }
        }

        let mut upserted = 0;
        for (domain, miner) in miners {
            for pattern in miner.mine_with_compression(3, 1.0, 1, 3) {
                let concept_name = format!("macro_{}", pattern.sequence.join("_"));
                repo.upsert_concept(&ConceptRule {
                    domain: domain.clone(),
                    concept_name: concept_name.clone(),
                    transform_chain: pattern.sequence.clone(),
                    abstraction_level: pattern.sequence.len() as i64,
                    verified_count: pattern.frequency as i64,
                    state: "promoted".into(),
                    heldout_wins: 0,
                    heldout_tests: 0,
                    cross_context_wins: 0,
                    created_at: Utc::now(),
                    updated_at: Utc::now(),
                })?;

                let mut fact = Fact::simple(&domain, &concept_name, "transform_macro");
                fact.value = pattern.sequence.join(" -> ");
                fact.key = concept_name.clone();
                fact.confidence = (pattern.frequency as f64 / 10.0).clamp(0.5, 0.95);
                fact.trust = 0.7;
                fact.evidence_for = pattern.frequency as i64;
                fact.strength = "observed".into();
                fact.source = "sleep_consolidation".into();
                WorldModelRepo::new(db).upsert_fact(&fact)?;
                upserted += 1;
            }
        }
        Ok(upserted)
    }

    fn rewrite_brittle_concepts(&self, db: &Db) -> Result<usize> {
        let repo = ConceptFormationRepo::new(db);
        let concepts_by_domain = repo.concept_scores(200)?.into_iter().fold(
            std::collections::HashMap::<String, Vec<_>>::new(),
            |mut acc, score| {
                acc.entry(score.domain.clone()).or_default().push(score);
                acc
            },
        );
        let mut downgraded = 0usize;

        for (domain, scores) in concepts_by_domain {
            let concepts = repo.get_concepts_by_domain(&domain)?;
            for score in scores {
                let concept = concepts
                    .iter()
                    .find(|c| c.concept_name == score.concept_name);
                let Some(concept) = concept else {
                    continue;
                };
                let brittle = matches!(concept.state.as_str(), "generalizing" | "generalized")
                    && (score.strength < 0.35
                        || (concept.heldout_tests >= 3
                            && concept.heldout_wins >= 2
                            && concept.cross_context_wins == 0));
                if brittle {
                    repo.set_concept_state(&concept.domain, &concept.concept_name, "unstable")?;
                    downgraded += 1;
                }
            }
        }

        Ok(downgraded)
    }

    fn rewrite_brittle_beliefs(&self, db: &Db) -> Result<(usize, usize)> {
        let repo = LearningRepo::new(db);
        let world_repo = WorldModelRepo::new(db);
        let snapshots = repo.recent_snapshots("hypothesis_feedback", 8)?;
        let mut belief_failures = std::collections::HashMap::<(String, String), usize>::new();
        let mut contradiction_failures =
            std::collections::HashMap::<(String, String), usize>::new();

        for snapshot in snapshots {
            let events = snapshot
                .payload
                .get("events")
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            for event in events {
                if event
                    .get("solved")
                    .and_then(serde_json::Value::as_bool)
                    .unwrap_or(false)
                {
                    continue;
                }
                let Some(domain) = event.get("domain").and_then(serde_json::Value::as_str) else {
                    continue;
                };
                let Some(probe_kind) = event.get("probe_kind").and_then(serde_json::Value::as_str)
                else {
                    continue;
                };
                let Some(focus_key) = event.get("focus_key").and_then(serde_json::Value::as_str)
                else {
                    continue;
                };

                match probe_kind {
                    "belief_stress_test" => {
                        *belief_failures
                            .entry((domain.to_string(), focus_key.to_string()))
                            .or_default() += 1;
                    }
                    "contradiction_resolution" => {
                        *contradiction_failures
                            .entry((domain.to_string(), focus_key.to_string()))
                            .or_default() += 1;
                        if let Some(counterpart) =
                            event.get("counterpart").and_then(serde_json::Value::as_str)
                        {
                            *contradiction_failures
                                .entry((domain.to_string(), counterpart.to_string()))
                                .or_default() += 1;
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut decayed = 0usize;
        let mut marked = 0usize;

        for ((domain, key), fails) in belief_failures {
            if fails < 2 {
                continue;
            }
            let beliefs = world_repo.beliefs_by_domain(&domain)?;
            if let Some(mut belief) = beliefs.into_iter().find(|b| b.key == key) {
                belief.confidence = (belief.confidence * 0.85).max(0.0);
                belief.evidence_against += 1;
                belief.last_updated = Some(Utc::now());
                belief.strength = "sleep_decay:hypothesis_fail".into();
                world_repo.upsert_belief(&belief)?;
                decayed += 1;
            }
        }

        for ((domain, key), fails) in contradiction_failures {
            if fails < 2 {
                continue;
            }
            if world_repo.mark_belief_split_candidate(&domain, &key, "hypothesis_conflict")? {
                marked += 1;
            }
        }

        Ok((decayed, marked))
    }

    fn merge_compatible_beliefs(&self, db: &Db) -> Result<usize> {
        let repo = LearningRepo::new(db);
        let snapshots = repo.recent_snapshots("hypothesis_feedback", 8)?;
        let mut domains = std::collections::HashSet::new();
        for snapshot in snapshots {
            let events = snapshot
                .payload
                .get("events")
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();
            for event in events {
                if let Some(domain) = event.get("domain").and_then(serde_json::Value::as_str) {
                    domains.insert(domain.to_string());
                }
            }
        }
        let world_repo = WorldModelRepo::new(db);
        let mut merged = 0usize;
        for domain in domains {
            merged += world_repo.merge_compatible_beliefs(&domain)?;
        }
        Ok(merged)
    }

    fn ingest_wikipedia_batch(
        &self,
        db: &Db,
        dump_path: &Path,
        batch_articles: usize,
    ) -> Result<(usize, usize, usize)> {
        if !dump_path.exists() {
            return Ok((0, 0, 0));
        }
        let repo = LearningRepo::new(db);
        let already_processed = repo
            .latest_snapshot("wiki_consolidation")?
            .and_then(|snap| {
                snap.payload
                    .get("processed_articles")
                    .and_then(serde_json::Value::as_u64)
            })
            .unwrap_or(0) as usize;
        let articles = scan_wikipedia_articles(dump_path, already_processed, batch_articles)?;
        if articles.is_empty() {
            return Ok((0, 0, already_processed));
        }

        let mut inserted = 0;
        for article in &articles {
            for fact in facts_from_article(article) {
                WorldModelRepo::new(db).upsert_fact(&fact)?;
                inserted += 1;
            }
        }
        let processed_articles = already_processed + articles.len();
        repo.save_snapshot(
            "wiki_consolidation",
            &json!({
                "processed_articles": processed_articles,
                "facts_inserted": inserted,
                "dump_path": dump_path.display().to_string(),
            }),
        )?;
        Ok((inserted, articles.len(), processed_articles))
    }
}

fn scan_wikipedia_articles(
    dump_path: &Path,
    skip_articles: usize,
    take_articles: usize,
) -> Result<Vec<WikipediaArticle>> {
    let file = File::open(dump_path)?;
    let decoder = BzDecoder::new(file);
    let reader = BufReader::new(decoder);

    let mut articles = Vec::new();
    let mut current_title: Option<String> = None;
    let mut in_text = false;
    let mut text = String::new();
    let mut seen_articles = 0usize;

    for line in reader.lines() {
        let line = line?;
        if current_title.is_none() {
            if let Some(title) = extract_between(&line, "<title>", "</title>") {
                current_title = Some(title);
            }
        }

        if let Some(start_idx) = line.find("<text") {
            if let Some(open_end) = line[start_idx..].find('>') {
                in_text = true;
                let remainder = &line[start_idx + open_end + 1..];
                if let Some(end_idx) = remainder.find("</text>") {
                    text.push_str(&remainder[..end_idx]);
                    if seen_articles >= skip_articles {
                        if let Some(title) = current_title.take() {
                            articles.push(WikipediaArticle {
                                title,
                                text: text.trim().to_string(),
                            });
                        }
                    } else {
                        current_title.take();
                    }
                    text.clear();
                    in_text = false;
                    seen_articles += 1;
                    if articles.len() >= take_articles {
                        break;
                    }
                } else {
                    text.push_str(remainder);
                    text.push('\n');
                }
                continue;
            }
        }

        if in_text {
            if let Some(end_idx) = line.find("</text>") {
                text.push_str(&line[..end_idx]);
                if seen_articles >= skip_articles {
                    if let Some(title) = current_title.take() {
                        articles.push(WikipediaArticle {
                            title,
                            text: text.trim().to_string(),
                        });
                    }
                } else {
                    current_title.take();
                }
                text.clear();
                in_text = false;
                seen_articles += 1;
                if articles.len() >= take_articles {
                    break;
                }
            } else {
                text.push_str(&line);
                text.push('\n');
            }
        }
    }

    Ok(articles)
}

fn facts_from_article(article: &WikipediaArticle) -> Vec<Fact> {
    let title = clean_markup(&article.title);
    let summary = clean_markup(article.text.lines().next().unwrap_or_default());
    let mut facts = Vec::new();
    if title.is_empty() || summary.is_empty() {
        return facts;
    }

    if let Some(kind) = extract_definition(&title, &summary) {
        let mut fact = Fact::simple("encyclopedia", &title, "is_a");
        fact.value = kind;
        fact.key = "definition".into();
        fact.confidence = 0.72;
        fact.trust = 0.75;
        fact.evidence_for = 1;
        fact.strength = "textual".into();
        fact.source = "simplewiki".into();
        facts.push(fact);
    }

    for category in extract_categories(&article.text).into_iter().take(2) {
        let mut fact = Fact::simple("encyclopedia", &title, "has_category");
        fact.value = category.clone();
        fact.key = category;
        fact.confidence = 0.68;
        fact.trust = 0.7;
        fact.evidence_for = 1;
        fact.strength = "textual".into();
        fact.source = "simplewiki".into();
        facts.push(fact);
    }

    facts
}

fn extract_definition(title: &str, summary: &str) -> Option<String> {
    let normalized = summary.replace("'''", "");
    let lower = normalized.to_ascii_lowercase();
    let title_lower = title.to_ascii_lowercase();
    for needle in [" is a ", " is an ", " was a ", " was an "] {
        if let Some(idx) = lower.find(&format!("{title_lower}{needle}")) {
            let start = idx + title_lower.len() + needle.len();
            let rest = normalized.get(start..)?.trim();
            let value = rest
                .split(['.', ',', ';'])
                .next()
                .unwrap_or_default()
                .trim();
            if !value.is_empty() {
                return Some(value.to_string());
            }
        }
    }
    None
}

fn extract_categories(text: &str) -> Vec<String> {
    text.lines()
        .filter_map(|line| extract_between(line, "[[Category:", "]]"))
        .map(|value| clean_markup(&value))
        .filter(|value| !value.is_empty())
        .collect()
}

fn extract_between(line: &str, start: &str, end: &str) -> Option<String> {
    let start_idx = line.find(start)? + start.len();
    let end_idx = line[start_idx..].find(end)? + start_idx;
    Some(line[start_idx..end_idx].to_string())
}

fn clean_markup(text: &str) -> String {
    text.replace("'''", "")
        .replace("''", "")
        .replace("&quot;", "\"")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .trim()
        .to_string()
}

fn dream_events_from_episodes(episodes: &[sare_memory::Episode]) -> Vec<DreamEvent> {
    episodes
        .iter()
        .filter_map(|episode| {
            let transform = episode.transforms.last()?.clone();
            let mut surprise = episode
                .metadata
                .get("surprise")
                .and_then(serde_json::Value::as_f64)
                .or_else(|| {
                    episode
                        .metadata
                        .get("avg_surprise")
                        .and_then(serde_json::Value::as_f64)
                })
                .unwrap_or_else(|| if episode.solved { 0.0 } else { 1.0 });
            if !episode.solved {
                surprise = surprise.max(1.0);
            }
            if surprise < 0.35 {
                return None;
            }
            Some(DreamEvent {
                domain: episode.domain.clone(),
                transform,
                surprise,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use bzip2::write::BzEncoder;
    use bzip2::Compression;
    use tempfile::NamedTempFile;

    use super::*;
    use crate::forgetting_prevention::ForgettingPrevention;
    use sare_memory::WorldModelRepo;

    #[test]
    fn consolidator_mines_concepts_from_successful_episodes() {
        let db = Db::open_in_memory().unwrap();
        let ep_repo = EpisodesRepo::new(&db);
        for _ in 0..4 {
            let mut episode = sare_memory::Episode::new("logic", "not not a", true);
            episode.transforms = vec!["concept_not".into(), "concept_not".into()];
            episode.metadata = json!({"energy_trajectory": [4.0, 2.0, 0.5]});
            ep_repo.insert(&episode).unwrap();
        }

        let report = Consolidator.run(&db).unwrap();
        assert!(report.concepts_upserted > 0);
        assert!(!ConceptFormationRepo::new(&db)
            .get_concepts_by_domain("logic")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn wikipedia_batch_extracts_basic_facts() {
        let xml = r#"
        <mediawiki>
          <page>
            <title>OpenAI</title>
            <revision>
              <text xml:space="preserve">'''OpenAI''' is an artificial intelligence research organization.
[[Category:Artificial intelligence]]
</text>
            </revision>
          </page>
        </mediawiki>
        "#;
        let temp = NamedTempFile::new().unwrap();
        {
            let writer = temp.reopen().unwrap();
            let mut encoder = BzEncoder::new(writer, Compression::best());
            encoder.write_all(xml.as_bytes()).unwrap();
            encoder.finish().unwrap();
        }

        let db = Db::open_in_memory().unwrap();
        let (inserted, processed, _) = Consolidator
            .ingest_wikipedia_batch(&db, temp.path(), 5)
            .unwrap();
        assert!(inserted >= 1);
        assert_eq!(processed, 1);
        assert!(!WorldModelRepo::new(&db)
            .facts_by_domain("encyclopedia")
            .unwrap()
            .is_empty());
    }

    #[test]
    fn consolidation_decays_beliefs_from_repeated_failed_hypotheses() {
        let db = Db::open_in_memory().unwrap();
        let world = WorldModelRepo::new(&db);
        world
            .upsert_belief(&sare_memory::Belief {
                domain: "physics".into(),
                subject: "force".into(),
                predicate: "predicts".into(),
                value: "motion".into(),
                key: "force_predicts_motion".into(),
                confidence: 0.8,
                evidence_for: 2,
                evidence_against: 0,
                strength: "observed".into(),
                valid_until: None,
                last_updated: Some(Utc::now()),
            })
            .unwrap();
        let repo = LearningRepo::new(&db);
        repo.save_snapshot(
            "hypothesis_feedback",
            &json!({
                "events": [
                    {"domain":"physics","probe_kind":"belief_stress_test","focus_key":"force_predicts_motion","solved":false},
                    {"domain":"physics","probe_kind":"belief_stress_test","focus_key":"force_predicts_motion","solved":false}
                ]
            }),
        )
        .unwrap();

        let report = Consolidator.run(&db).unwrap();
        assert!(report.brittle_beliefs_decayed >= 1);
        let belief = WorldModelRepo::new(&db)
            .beliefs_by_domain("physics")
            .unwrap()
            .into_iter()
            .find(|b| b.key == "force_predicts_motion")
            .unwrap();
        assert!(belief.confidence < 0.8);
        assert_eq!(belief.strength, "sleep_decay:hypothesis_fail");
    }

    #[test]
    fn consolidation_replays_recent_surprises_into_causal_links() {
        let db = Db::open_in_memory().unwrap();
        let ep_repo = EpisodesRepo::new(&db);

        let mut older = sare_memory::Episode::new("chemistry", "older", true);
        older.transforms = vec!["heat_source".into()];
        older.metadata = json!({"surprise": 0.5});
        ep_repo.insert(&older).unwrap();

        let mut middle = sare_memory::Episode::new("chemistry", "middle", true);
        middle.transforms = vec!["molecule_collision".into()];
        middle.metadata = json!({"surprise": 0.8});
        ep_repo.insert(&middle).unwrap();

        let mut newer = sare_memory::Episode::new("chemistry", "newer", true);
        newer.transforms = vec!["reaction_rate_increase".into()];
        newer.metadata = json!({"surprise": 1.6});
        ep_repo.insert(&newer).unwrap();

        let report = Consolidator.run(&db).unwrap();
        assert!(report.dream_causal_edges_found >= 1);
        let links = WorldModelRepo::new(&db)
            .causal_links_for_domain("chemistry")
            .unwrap();
        assert!(links.iter().any(|link| {
            link.mechanism == "dream_replay"
                && link.cause == "molecule_collision"
                && link.effect == "reaction_rate_increase"
        }));
    }

    #[test]
    fn consolidation_reinforces_frequent_successful_transforms_for_retention() {
        let db = Db::open_in_memory().unwrap();
        let ep_repo = EpisodesRepo::new(&db);
        for _ in 0..20 {
            let mut episode = sare_memory::Episode::new("logic", "beta", true);
            episode.transforms = vec!["beta_reduce".into()];
            episode.metadata = json!({"surprise": 0.6});
            ep_repo.insert(&episode).unwrap();
        }

        let report = Consolidator.run(&db).unwrap();
        let forgetting = ForgettingPrevention::load(&db).unwrap();
        assert!(report.rules_reinforced >= 1);
        assert!(report.rules_protected >= 1);
        assert!(forgetting
            .top_rules(5)
            .iter()
            .any(|(name, _)| name == "beta_reduce"));
    }
}
