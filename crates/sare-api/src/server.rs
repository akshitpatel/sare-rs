//! Axum router + listener.

use crate::routes::{
    analogy_summary, arc_benchmark, autobiographical_narrative, brain_percept, brain_snapshot,
    causal_hierarchy, chat_ask, consciousness_metrics, curriculum_state, daemon_start,
    daemon_status, daemon_stop, db_info, domain_discovery, domain_rates, dopamine_state,
    episode_failures, episode_stats, evolution_report, evolver_run_cycle, evolver_status,
    grounding_report, health, homeostasis_state, identity_report, index, ingest, learning_audit,
    learning_autonomy_state, learning_curriculum, learning_dashboard, learning_live,
    learning_overnight_delta, learning_rescue, learning_source_reuse, learning_tasks,
    learning_transfer_suites, live_logs, meta_planner, mind_status, neural_perception,
    novelty_stats, parity_results, perceive, post_brain_percept, promoted_rules, runtime_heartbeat,
    runtime_intelligence, runtime_truth, selector_snapshot, solve, solve_batch, synthesizer_status,
    tom_battery, transfer_stats, transform_registry, trigger_rule_promotion, world, world_facts,
};
use crate::state::ApiState;
use anyhow::Result;
use axum::{
    routing::get_service,
    routing::{get, post},
    Router,
};
use sare_memory::Db;
use std::net::SocketAddr;
use std::path::PathBuf;
use tower_http::cors::CorsLayer;
use tower_http::services::ServeDir;
use tower_http::trace::TraceLayer;

#[derive(Debug, Clone)]
pub struct ServeConfig {
    pub addr: SocketAddr,
    pub db_path: PathBuf,
}

/// Build the axum router with the given state. Exposed so tests can invoke
/// routes directly without binding a socket.
pub fn router(state: ApiState) -> Router {
    let dashboard_dist = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dashboard/dist");
    Router::new()
        .route("/", get(index))
        .nest_service(
            "/assets",
            get_service(ServeDir::new(dashboard_dist.join("assets"))),
        )
        .route("/api/health", get(health))
        .route("/api/world", get(world))
        .route("/api/chat/ask", post(chat_ask))
        .route("/api/world/facts", get(world_facts))
        .route("/api/episodes/stats", get(episode_stats))
        .route("/api/episodes/failures", get(episode_failures))
        .route("/api/db/info", get(db_info))
        .route("/api/runtime/heartbeat", get(runtime_heartbeat))
        .route("/api/daemon/status", get(daemon_status))
        .route("/api/daemon/start", post(daemon_start))
        .route("/api/daemon/stop", post(daemon_stop))
        .route("/api/learning/live", get(learning_live))
        .route("/api/learning/audit", get(learning_audit))
        .route(
            "/api/intelligence/learning-dashboard",
            get(learning_dashboard),
        )
        .route("/api/learning/tasks", get(learning_tasks))
        .route(
            "/api/learning/transfer-suites",
            get(learning_transfer_suites),
        )
        .route("/api/learning/source-reuse", get(learning_source_reuse))
        .route("/api/learning/rescue", get(learning_rescue))
        .route(
            "/api/learning/overnight-delta",
            get(learning_overnight_delta),
        )
        .route("/api/learning/curriculum", get(learning_curriculum))
        .route("/api/learning/autonomy-state", get(learning_autonomy_state))
        .route("/api/runtime/intelligence", get(runtime_intelligence))
        .route("/api/runtime/truth", get(runtime_truth))
        .route("/api/brain/snapshot", get(brain_snapshot))
        .route("/api/perception/neural", get(neural_perception))
        .route(
            "/api/brain/percept",
            get(brain_percept).post(post_brain_percept),
        )
        .route("/api/solve", post(solve))
        .route("/api/ingest", post(ingest))
        .route("/api/homeostasis", get(homeostasis_state))
        .route("/api/intelligence/dopamine", get(dopamine_state))
        .route("/api/intelligence/analogy", get(analogy_summary))
        // New routes — Part C
        .route("/api/identity", get(identity_report))
        .route("/api/transfer", get(transfer_stats))
        .route("/api/novelty", get(novelty_stats))
        .route("/api/consciousness", get(consciousness_metrics))
        .route("/api/causal/hierarchy", get(causal_hierarchy))
        .route("/api/algorithm/selector", get(selector_snapshot))
        .route("/api/curriculum/stage", get(curriculum_state))
        .route("/api/agi/evolution", get(evolution_report))
        .route("/api/benchmark/parity", get(parity_results))
        // New routes — missing modules
        .route("/api/grounding", get(grounding_report))
        .route("/api/transforms", get(transform_registry))
        .route("/api/rules/promoted", get(promoted_rules))
        .route(
            "/api/rules/promote",
            axum::routing::post(trigger_rule_promotion),
        )
        .route("/api/domain/rates", get(domain_rates))
        .route("/api/tom", get(tom_battery))
        .route("/api/identity/narrative", get(autobiographical_narrative))
        .route("/api/solve/batch", axum::routing::post(solve_batch))
        .route("/api/mind/status", get(mind_status))
        // New modules — Sprint 2
        .route("/api/benchmark/arc", get(arc_benchmark))
        .route("/api/evolver/status", get(evolver_status))
        .route("/api/evolver/run", axum::routing::post(evolver_run_cycle))
        .route("/api/domain/discovery", get(domain_discovery))
        .route("/api/synthesizer/status", get(synthesizer_status))
        .route("/api/perceive", axum::routing::post(perceive))
        .route("/api/meta/planner", get(meta_planner))
        .route("/api/logs", get(live_logs))
        .layer(TraceLayer::new_for_http())
        .layer(CorsLayer::permissive())
        .with_state(state)
}

/// Open the DB and bind the HTTP listener. Blocks until the server stops.
pub async fn serve(config: ServeConfig) -> Result<()> {
    let db = Db::open(&config.db_path)?;
    let state = ApiState::new(db);
    let app = router(state);

    tracing::info!(
        addr = %config.addr,
        db = %config.db_path.display(),
        "sare-api listening"
    );

    let listener = tokio::net::TcpListener::bind(config.addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    //! Route-level tests that exercise the handler logic against an in-memory
    //! SQLite DB via `tower::ServiceExt::oneshot`. No sockets bound.

    use super::*;
    use axum::body::{to_bytes, Body};
    use axum::http::{Request, StatusCode};
    use sare_memory::{Db, Episode, EpisodesRepo, Fact, WorldModelRepo};
    use serde_json::Value;
    use tower::ServiceExt;

    async fn json_of(resp: axum::response::Response) -> Value {
        let bytes = to_bytes(resp.into_body(), 1024 * 1024).await.unwrap();
        serde_json::from_slice(&bytes).unwrap()
    }

    fn seeded_state() -> ApiState {
        let mut db = Db::open_in_memory().unwrap();
        // Seed one of each kind.
        EpisodesRepo::new(&db)
            .insert(&Episode::new("algebra", "x + 0", true))
            .unwrap();
        EpisodesRepo::new(&db)
            .insert(&Episode::new("algebra", "unsolvable", false))
            .unwrap();
        WorldModelRepo::new(&db)
            .upsert_fact(&Fact::simple("algebra", "x+0", "equals_x"))
            .unwrap();
        WorldModelRepo::upsert_facts(
            &mut db,
            &[
                Fact::simple("logic", "A∨¬A", "is_tautology"),
                Fact::simple("logic", "A∧¬A", "is_contradiction"),
            ],
        )
        .unwrap();
        ApiState::new(db)
    }

    #[tokio::test]
    async fn index_serves_dashboard() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(Request::builder().uri("/").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(resp.into_body(), 1024 * 1024)
            .await
            .unwrap();
        let html = std::str::from_utf8(&bytes).unwrap();
        assert!(html.contains("<!DOCTYPE html>") || html.contains("<html"));
        assert!(html.contains("SARE"));
    }

    #[tokio::test]
    async fn health_reports_ok_and_schema_version() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/health")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert_eq!(body["status"], "ok");
        assert_eq!(body["db_ok"], true);
        assert_eq!(
            body["schema_version"],
            sare_memory::CURRENT_SCHEMA_VERSION.0
        );
    }

    #[tokio::test]
    async fn world_returns_aggregate_counts() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/world")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_of(resp).await;
        assert_eq!(body["fact_count"], 3);
        assert_eq!(body["causal_link_count"], 0);
    }

    #[tokio::test]
    async fn world_facts_filters_by_domain() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/world/facts?domain=logic&limit=10")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_of(resp).await;
        assert_eq!(body["domain"], "logic");
        assert_eq!(body["returned"], 2);
        assert_eq!(body["facts"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn episode_stats_groups_by_domain() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/episodes/stats")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_of(resp).await;
        assert_eq!(body["total_episodes"], 2);
        let domains = body["domains"].as_array().unwrap();
        assert_eq!(domains.len(), 1);
        assert_eq!(domains[0]["domain"], "algebra");
        assert_eq!(domains[0]["total"], 2);
        assert_eq!(domains[0]["solved"], 1);
    }

    #[tokio::test]
    async fn episode_failures_returns_unsolved_only() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/episodes/failures?domain=algebra&limit=5")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_of(resp).await;
        assert_eq!(body["returned"], 1);
        assert_eq!(
            body["episodes"][0]["problem"].as_str().unwrap(),
            "unsolvable"
        );
    }

    #[tokio::test]
    async fn db_info_returns_counts_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/db/info")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = json_of(resp).await;
        assert_eq!(
            body["schema_version"],
            sare_memory::CURRENT_SCHEMA_VERSION.0
        );
        assert_eq!(body["episodes"], 2);
        assert_eq!(body["facts"], 3);
    }

    #[tokio::test]
    async fn learning_tasks_route_returns_queue_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/tasks")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["queue"].is_object());
        assert!(body["pending_items"].is_array());
    }

    #[tokio::test]
    async fn learning_transfer_suites_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/transfer-suites")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["transfer_suites"].is_array());
    }

    #[tokio::test]
    async fn learning_source_reuse_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/source-reuse")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["source_reuse"].is_array());
    }

    #[tokio::test]
    async fn learning_rescue_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/rescue")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["transform_rescue"].is_array());
    }

    #[tokio::test]
    async fn learning_overnight_delta_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/overnight-delta")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body.get("overnight_delta").is_some());
    }

    #[tokio::test]
    async fn learning_curriculum_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/learning/curriculum")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["curriculum"].is_object() || body["curriculum"].is_null());
    }

    #[tokio::test]
    async fn runtime_intelligence_route_returns_shape() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/runtime/intelligence")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["intelligence"].is_object() || body["intelligence"].is_null());
    }

    #[tokio::test]
    async fn solve_endpoint_runs_beam_search_and_persists() {
        let app = router(seeded_state());
        let body = serde_json::json!({
            "expression": "x + 0",
            "domain": "algebra",
            "record": true
        });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/solve")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let payload = json_of(resp).await;
        assert_eq!(payload["solved"], true);
        assert_eq!(payload["steps"], 1);
        assert_eq!(payload["domain"], "algebra");
        assert!(payload["recorded_uuid"].is_string());
    }

    #[tokio::test]
    async fn solve_endpoint_surfaces_parse_errors() {
        let app = router(seeded_state());
        let body = serde_json::json!({ "expression": "+++" });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/solve")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let payload = json_of(resp).await;
        assert!(payload["error"].as_str().unwrap().contains("parse"));
    }

    #[tokio::test]
    async fn solve_does_not_persist_when_record_false() {
        let app = router(seeded_state());
        let body = serde_json::json!({ "expression": "x + 0", "record": false });
        let resp = app
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/api/solve")
                    .header("content-type", "application/json")
                    .body(Body::from(body.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let payload = json_of(resp).await;
        assert!(payload["recorded_uuid"].is_null());
    }

    #[tokio::test]
    async fn homeostasis_route_returns_drives_and_recommendation() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/homeostasis")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["drives"].is_object(), "expected drives object");
        assert!(body["behavior_recommendation"].is_string());
        assert!(body["dominant_drive"].is_string());
        assert!(body["search_modulation"].is_object());
        assert!(body["dopamine"].is_object(), "expected dopamine sub-object");
        assert!(body["dopamine"]["tonic_level"].is_number());
    }

    #[tokio::test]
    async fn dopamine_route_returns_full_state() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(
                Request::builder()
                    .uri("/api/intelligence/dopamine")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body = json_of(resp).await;
        assert!(body["tonic_level"].is_number());
        assert!(body["effective_level"].is_number());
        assert!(body["mean_rpe"].is_number());
        assert!(body["beam_modulation"].is_number());
        let mode = body["mode"].as_str().unwrap();
        assert!(["exploit", "explore", "neutral"].contains(&mode));
    }

    #[tokio::test]
    async fn unknown_route_returns_404() {
        let app = router(seeded_state());
        let resp = app
            .oneshot(Request::builder().uri("/nope").body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::NOT_FOUND);
    }
}
