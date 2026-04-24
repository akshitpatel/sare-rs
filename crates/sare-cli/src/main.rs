use anyhow::{bail, Context, Result};
use sare_api::{serve, ServeConfig};
use sare_cli::parity::{load_suite, print_report, run_parity};
use sare_ingest::{
    build_candidate_graph_from_file, copy_python_learning_bundle, import_commonsense,
    import_episodes_jsonl, import_learning_file, import_learning_folder,
    import_python_learning_dir, import_world_model, WorldModelDelta,
};
use sare_memory::{
    default_db_path, ConceptFormationRepo, Db, EpisodesRepo, LearningRepo, RuntimeRole,
    WorldModelRepo,
};
use sare_runtime::{
    train_residual_mlp, train_value_head, AutonomyConfig, CandidateVerifier, ChatMessage,
    ChatRequest, EmbeddingsIndex, EvalRunner, EvolverEngine, InternalTaskGenerator, LatentMemory,
    LlmClient, LlmConfig, MetaPlanner, MlpTrainerConfig, Orchestrator, OrchestratorConfig,
    RuleInducer, SelfModelEngine, SolveItem, SolveLoop, ValueHeadTrainerConfig, SUITE_V1,
};
use std::env;
use std::fs;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use std::time::Duration;

const DEFAULT_SOURCE_INJECT_DIR: &str = "sources/inject";

const USAGE: &str = "\
sare — SARE-RS CLI

USAGE:
    sare <command> [args]

COMMANDS:
    status                       Show runtime/orchestrator status
    init-db [path]               Create / migrate the SQLite DB
                                 (default: data/sare.db)
    db-info [path]               Print schema version + row counts
    import world-model JSON [DB] Import a world_model_v2.json into the DB
    import episodes    JSONL [DB] Import an episodes.jsonl stream into the DB
    import commonsense JSON  [DB] Import a commonsense.json into the DB (FTS5)
    import python-learning DIR [DB]
                                 Bootstrap Rust learning state from Python
                                 `data/memory/` artifacts and policy snapshots
    import python-learning-copy DIR [DEST]
                                 Copy the Python learning corpus into Rust-local
                                 storage (default: data/python-learning)
    learn-file FILE [DB]
                                 Extract facts, tasks, and concepts from any
                                 text/json/csv-style file and feed them into
                                 durable Rust learning state
    learn-folder [DIR] [DB]
                                 Recursively ingest a folder of supported
                                 text/code/data files into Rust learning state
                                 (default dir: sources/inject, DB defaults to data/sare.db)
    run-batch EXPR...            Solve one or more expressions and persist episodes
                                 (--db PATH can precede expressions)
    daemon [--db PATH] [--cycles N] [--batch-size N]
                                 Run the Rust learning loop against the durable task queue
    eval [--db PATH] [--no-persist] [--no-promotion]
                                 Run the held-out evaluation suite. Held-out
                                 problems do NOT enter the training corpus.
                                 Persists one row per run into eval_runs.
    induce [--db PATH]
                                 Run one rule-induction cycle. Anti-unifies
                                 pairs of recent solved episodes, validates
                                 candidates against the eval suite, and
                                 promotes those that pass the gate.
    train-value-head [--db PATH] [--limit N] [--lambda L] [--with-mlp]
                                 [--epochs N] [--lr F] [--batch N]
                                 Fit a linear value head on recent solved
                                 episodes (closed-form ridge). Persisted
                                 into value_heads.default; the solver
                                 picks it up as an AttentionScorer on
                                 the next batch. With --with-mlp, also
                                 trains a 2-layer residual MLP on top
                                 (Phase 2b) and persists as
                                 value_heads.residual_mlp.
    llm-ping [--prompt TEXT]
                                 Verify the configured LLM endpoint via
                                 GET /v1/models and one round-trip /chat call.
                                 Reads OPENROUTER_API_KEY / SARE_LLM_* env vars.
    serve [--port N] [--db PATH] Run the HTTP API (default 127.0.0.1:8081)
    semantic-refresh [DB]        Incrementally refresh semantic + latent memory snapshots
    semantic-rebuild [DB]        Rebuild and persist semantic + latent memory snapshots
    parity FIXTURE [-v]          Run the parity harness against a JSON fixture;
                                 exit code 0 iff every case passes
    tasks prioritize             Manage task queue priorities
                                 (--source SOURCE --force)
    tasks clear                  Clear durable learning-task queue
                                 [--db PATH]
    tasks reseed-high-value      Seed only concept/uncertainty/transfer tasks
                                 [--db PATH] [--promotions N] [--uncertainty N]
    snapshots prune             Archive old learning_snapshots rows to JSONL
                                 and keep only recent rows in SQLite
                                 [--db PATH] [--keep N] [--vacuum]
    help                         Show this message
";

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "sare_cli=info,sare_memory=info,sare_ingest=info".into()),
        )
        .compact()
        .init();

    let args: Vec<String> = env::args().skip(1).collect();
    let cmd = args.first().map(String::as_str).unwrap_or("status");

    match cmd {
        "status" => cmd_status(),
        "init-db" => cmd_init_db(args.get(1).map(PathBuf::from)),
        "db-info" => cmd_db_info(args.get(1).map(PathBuf::from)),
        "import" => cmd_import(&args[1..]),
        "learn-file" => cmd_learn_file(&args[1..]),
        "learn-folder" => cmd_learn_folder(&args[1..]),
        "learn-book" => cmd_learn_book(&args[1..]),
        "learn-url" => cmd_learn_url(&args[1..]),
        "learn-wikipedia" => cmd_learn_wikipedia(&args[1..]),
        "run-batch" => cmd_run_batch(&args[1..]),
        "daemon" => cmd_daemon(&args[1..]),
        "evolver" => cmd_evolver(&args[1..]),
        "eval" => cmd_eval(&args[1..]),
        "induce" => cmd_induce(&args[1..]),
        "train-value-head" => cmd_train_value_head(&args[1..]),
        "llm-ping" => cmd_llm_ping(&args[1..]),
        "semantic-refresh" => cmd_semantic_refresh(&args[1..]),
        "semantic-rebuild" => cmd_semantic_rebuild(&args[1..]),
        "parity" => cmd_parity(&args[1..]),
        "serve" => cmd_serve(&args[1..]),
        "tasks" => cmd_tasks(&args[1..]),
        "snapshots" => cmd_snapshots(&args[1..]),
        "help" | "--help" | "-h" => {
            print!("{USAGE}");
            Ok(())
        }
        other => {
            eprintln!("unknown command: {other}\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

fn cmd_tasks(args: &[String]) -> Result<()> {
    if args.is_empty() {
        bail!("usage: sare tasks <prioritize|clear|reseed-high-value> [...]");
    }
    match args[0].as_str() {
        "prioritize" => {
            let mut source = None;
            let mut force = false;
            let mut db_path = default_db_path();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--source" => {
                        source = Some(
                            args.get(i + 1)
                                .context("--source requires a value")?
                                .to_string(),
                        );
                        i += 2;
                    }
                    "--force" => {
                        force = true;
                        i += 1;
                    }
                    "--db" => {
                        db_path = args.get(i + 1).context("--db requires a path")?.into();
                        i += 2;
                    }
                    other => bail!("unknown flag: {other}"),
                }
            }
            let db = Db::open(&db_path)?;
            let repo = sare_memory::LearningRepo::new(&db);

            if force {
                let src = source
                    .clone()
                    .context("--force requires --source to be specified")?;
                // 1. Resurrect any previously-failed tasks from the target source
                //    so they return to the pending queue.
                let revived = db.conn().execute(
                    "UPDATE learning_tasks
                       SET status = 'pending', attempts = 0, successes = 0
                     WHERE source_kind = ?1 AND status IN ('failed', 'done')",
                    [src.clone()],
                )?;
                // 2. Run the base reprioritization so the frontier multiplier
                //    and boredom penalty are applied to the fresh pending rows.
                repo.reprioritize_learning_tasks()?;
                // 3. Hard-override: amplify the target source and zero everything else.
                db.conn().execute(
                    "UPDATE learning_tasks
                       SET priority = MAX(priority, 1.0) * 1000.0
                     WHERE source_kind = ?1",
                    [src.clone()],
                )?;
                db.conn().execute(
                    "UPDATE learning_tasks
                       SET priority = 0.0
                     WHERE source_kind != ?1",
                    [src.clone()],
                )?;
                println!("Forced priority for source: {src} (revived {revived} failed/done tasks)");
            } else {
                repo.reprioritize_learning_tasks()?;
                println!("Tasks reprioritized based on standard heuristics.");
            }
            Ok(())
        }
        "clear" => {
            let mut db_path = default_db_path();
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--db" => {
                        db_path = args.get(i + 1).context("--db requires a path")?.into();
                        i += 2;
                    }
                    other => bail!("unknown flag: {other}"),
                }
            }
            let db = Db::open(&db_path)?;
            let removed = db.conn().execute("DELETE FROM learning_tasks", [])?;
            println!(
                "Cleared learning task queue at {} (removed {} rows)",
                db_path.display(),
                removed
            );
            Ok(())
        }
        "reseed-high-value" => {
            let mut db_path = default_db_path();
            let mut promotion_spawn: usize = 6;
            let mut uncertainty_spawn: usize = 4;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--db" => {
                        db_path = args.get(i + 1).context("--db requires a path")?.into();
                        i += 2;
                    }
                    "--promotions" => {
                        promotion_spawn = args
                            .get(i + 1)
                            .context("--promotions requires a value")?
                            .parse()
                            .context("invalid promotions value")?;
                        i += 2;
                    }
                    "--uncertainty" => {
                        uncertainty_spawn = args
                            .get(i + 1)
                            .context("--uncertainty requires a value")?
                            .parse()
                            .context("invalid uncertainty value")?;
                        i += 2;
                    }
                    other => bail!("unknown flag: {other}"),
                }
            }

            let db = Db::open(&db_path)?;
            let mut meta = MetaPlanner::new();
            let _ = meta.load_from_db(&db);
            let self_model = SelfModelEngine::build_snapshot(&db, &meta).unwrap_or_default();
            let concept_repo = ConceptFormationRepo::new(&db);
            let mut promoted_keys: Vec<String> = concept_repo
                .top_concepts(24)?
                .into_iter()
                .map(|concept| concept.concept_name)
                .collect();
            promoted_keys.sort();
            promoted_keys.dedup();

            let mut focus_domains: Vec<String> = self_model
                .top_weak_domains(3)
                .iter()
                .map(|score| score.domain.clone())
                .collect();
            if focus_domains.is_empty() {
                focus_domains = concept_repo
                    .top_concepts(12)?
                    .into_iter()
                    .map(|concept| concept.domain)
                    .collect();
                focus_domains.sort();
                focus_domains.dedup();
                focus_domains.truncate(3);
            }
            if focus_domains.is_empty() {
                focus_domains = vec!["technology".into(), "knowledge".into(), "code".into()];
            }

            let wm_delta = WorldModelDelta {
                domains_affected: focus_domains.clone(),
                beliefs_weakened: focus_domains
                    .iter()
                    .map(|domain| format!("focus::{domain}"))
                    .collect(),
                surprise_score: 1.5,
                ..Default::default()
            };

            let generated = InternalTaskGenerator.tick_generation(
                &db,
                &self_model,
                &wm_delta,
                &promoted_keys,
                promotion_spawn,
                uncertainty_spawn,
            )?;
            let repo = sare_memory::LearningRepo::new(&db);
            repo.reprioritize_learning_tasks()?;
            let queue = repo.source_task_counts(16)?;
            println!(
                "Reseeded high-value learning tasks in {} (generated {} tasks)",
                db_path.display(),
                generated
            );
            for row in queue.into_iter().filter(|row| {
                matches!(
                    row.source_kind.as_str(),
                    "concept_generalization"
                        | "uncertainty_reduction"
                        | "contradiction_probe"
                        | "transfer_probe"
                )
            }) {
                println!(
                    "  {} pending={} running={} done={} failed={}",
                    row.source_kind, row.pending, row.running, row.done, row.failed
                );
            }
            Ok(())
        }
        _ => bail!("usage: sare tasks <prioritize|clear|reseed-high-value> [...]"),
    }
}

fn cmd_snapshots(args: &[String]) -> Result<()> {
    if args.is_empty() {
        bail!("usage: sare snapshots prune [--db PATH] [--keep N] [--vacuum]");
    }
    match args[0].as_str() {
        "prune" => {
            let mut db_path = default_db_path();
            let mut keep_default: i64 = 0;
            let mut vacuum = false;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--db" => {
                        db_path = args.get(i + 1).context("--db requires a path")?.into();
                        i += 2;
                    }
                    "--keep" => {
                        keep_default = args
                            .get(i + 1)
                            .context("--keep requires a value")?
                            .parse()
                            .context("--keep must be an integer")?;
                        i += 2;
                    }
                    "--vacuum" => {
                        vacuum = true;
                        i += 1;
                    }
                    other => bail!("unknown flag: {other}"),
                }
            }
            let db = Db::open(&db_path)?;
            let report =
                LearningRepo::new(&db).archive_and_prune_snapshots(keep_default, vacuum)?;
            println!("Archived snapshot history at {}", db_path.display());
            if let Some(dir) = report.archive_dir.as_deref() {
                println!("Archive dir: {dir}");
            }
            println!("Scopes touched: {}", report.scopes_touched);
            println!("Rows archived: {}", report.archived_rows);
            println!("Rows deleted: {}", report.deleted_rows);
            println!("Vacuumed: {}", if report.vacuumed { "yes" } else { "no" });
            Ok(())
        }
        other => bail!("unknown snapshots subcommand: {other}"),
    }
}

fn cmd_parity(args: &[String]) -> Result<()> {
    let mut fixture: Option<PathBuf> = None;
    let mut verbose = false;
    for a in args {
        match a.as_str() {
            "-v" | "--verbose" => verbose = true,
            other => {
                if fixture.is_none() {
                    fixture = Some(PathBuf::from(other));
                } else {
                    bail!("unexpected argument: {other}");
                }
            }
        }
    }
    let path = fixture.context("usage: sare parity <fixture.json> [-v]")?;
    let suite = load_suite(&path)?;
    let report = run_parity(&suite);
    let code = print_report(&report, verbose);
    if code != 0 {
        std::process::exit(code);
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<()> {
    let mut port: u16 = 8081;
    let mut db_path = default_db_path();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" => {
                port = args
                    .get(i + 1)
                    .context("--port requires a value")?
                    .parse()
                    .context("invalid port")?;
                i += 2;
            }
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    let addr: SocketAddr = format!("127.0.0.1:{port}").parse()?;
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(serve(ServeConfig { addr, db_path }))
}

fn cmd_semantic_rebuild(args: &[String]) -> Result<()> {
    let db_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(default_db_path);
    let db = Db::open(&db_path)?;
    let mut embeddings = EmbeddingsIndex::load(&db)?;
    let rebuilt_docs = embeddings.rebuild_from_memory(&db, 5_000)?;
    embeddings.save(&db)?;
    let latent = LatentMemory::rebuild_from_memory(&db, 512)?;
    LearningRepo::new(&db).save_snapshot("latent_memory", &serde_json::to_value(&latent)?)?;
    println!(
        "ok  db={}  semantic_docs={}  total_docs={}  index_size={}  backend={}  latent_prototypes={}",
        db_path.display(),
        rebuilt_docs,
        embeddings.total_docs(),
        embeddings.stats()["index_size"].as_u64().unwrap_or_default(),
        embeddings.stats()["semantic_backend"].as_str().unwrap_or("unknown"),
        latent.prototypes.len(),
    );
    Ok(())
}

fn cmd_semantic_refresh(args: &[String]) -> Result<()> {
    let db_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(default_db_path);
    let db = Db::open(&db_path)?;
    let mut embeddings = EmbeddingsIndex::load(&db)?;
    let changed_docs = embeddings.refresh_from_memory(&db, 5_000)?;
    if embeddings.is_empty() || changed_docs > 0 || embeddings.total_docs() == 0 {
        embeddings.save(&db)?;
    }

    let latent = if changed_docs > 0 {
        let rebuilt = LatentMemory::rebuild_from_memory(&db, 512)?;
        LearningRepo::new(&db).save_snapshot("latent_memory", &serde_json::to_value(&rebuilt)?)?;
        rebuilt
    } else {
        let loaded = LatentMemory::load(&db)?;
        if loaded.prototypes.is_empty() {
            let rebuilt = LatentMemory::rebuild_from_memory(&db, 512)?;
            LearningRepo::new(&db)
                .save_snapshot("latent_memory", &serde_json::to_value(&rebuilt)?)?;
            rebuilt
        } else {
            loaded
        }
    };

    println!(
        "ok  db={}  changed_docs={}  total_docs={}  index_size={}  backend={}  latent_prototypes={}",
        db_path.display(),
        changed_docs,
        embeddings.total_docs(),
        embeddings.stats()["index_size"].as_u64().unwrap_or_default(),
        embeddings.stats()["semantic_backend"].as_str().unwrap_or("unknown"),
        latent.prototypes.len(),
    );
    Ok(())
}

fn cmd_status() -> Result<()> {
    let db = Db::open(default_db_path())?;
    let orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Cli,
        ..OrchestratorConfig::default()
    });
    let status = orchestrator.status(&db)?;
    println!(
        "sare-cli status: healthy={} role={:?} status={}",
        status.healthy, status.role, status.status
    );
    Ok(())
}

fn cmd_init_db(path: Option<PathBuf>) -> Result<()> {
    let path = path.unwrap_or_else(default_db_path);
    tracing::info!(path = %path.display(), "initializing SARE database");
    let db = Db::open(&path).with_context(|| format!("open db at {}", path.display()))?;
    let version = db.applied_version()?;
    let integrity = db.integrity_check()?;
    println!(
        "ok  path={}  schema_version={}  integrity={}",
        path.display(),
        version,
        integrity
    );
    Ok(())
}

fn cmd_db_info(path: Option<PathBuf>) -> Result<()> {
    let path = path.unwrap_or_else(default_db_path);
    let db = Db::open(&path)?;
    let version = db.applied_version()?;
    let wm = WorldModelRepo::new(&db).report()?;
    let ep = EpisodesRepo::new(&db).count()?;

    println!("path:             {}", path.display());
    println!("schema_version:   {version}");
    println!("episodes:         {ep}");
    println!("facts:            {}", wm.fact_count);
    println!("causal_links:     {}", wm.causal_link_count);
    println!("schemas:          {}", wm.schema_count);
    println!("beliefs:          {}", wm.belief_count);
    Ok(())
}

fn cmd_import(args: &[String]) -> Result<()> {
    let kind = args.first().map(String::as_str).unwrap_or("");
    match kind {
        "world-model" => {
            let json_path = args
                .get(1)
                .map(PathBuf::from)
                .context("usage: sare import world-model <path-to-world_model_v2.json> [DB]")?;
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(default_db_path);
            let mut db = Db::open(&db_path)?;
            let report = import_world_model(&json_path, &mut db)?;
            print_import_summary(&json_path, &db_path, &report);
            Ok(())
        }
        "episodes" => {
            let jsonl_path = args
                .get(1)
                .map(PathBuf::from)
                .context("usage: sare import episodes <path-to-episodes.jsonl> [DB]")?;
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(default_db_path);
            let mut db = Db::open(&db_path)?;
            let report = import_episodes_jsonl(&jsonl_path, &mut db)?;
            print_import_summary(&jsonl_path, &db_path, &report);
            Ok(())
        }
        "commonsense" => {
            let json_path = args
                .get(1)
                .map(PathBuf::from)
                .context("usage: sare import commonsense <path-to-commonsense.json> [DB]")?;
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(default_db_path);
            let mut db = Db::open(&db_path)?;
            let report = import_commonsense(&json_path, &mut db)?;
            print_import_summary(&json_path, &db_path, &report);
            Ok(())
        }
        "python-learning" => {
            let memory_dir = args.get(1).map(PathBuf::from).context(
                "usage: sare import python-learning <path-to-python-data-memory-dir> [DB]",
            )?;
            let db_path = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(default_db_path);
            let mut db = Db::open(&db_path)?;
            let report = import_python_learning_dir(&memory_dir, &mut db)?;
            print_import_summary(&memory_dir, &db_path, &report);
            Ok(())
        }
        "python-learning-copy" => {
            let memory_dir = args.get(1).map(PathBuf::from).context(
                "usage: sare import python-learning-copy <path-to-python-data-memory-dir> [DEST]",
            )?;
            let dest_dir = args
                .get(2)
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("data").join("python-learning"));
            let report = copy_python_learning_bundle(&memory_dir, &dest_dir)?;
            print_import_summary(&memory_dir, &dest_dir, &report);
            Ok(())
        }
        _ => bail!(
            "usage: sare import {{world-model|episodes|commonsense|python-learning|python-learning-copy}} <path> [DB]"
        ),
    }
}

fn cmd_run_batch(args: &[String]) -> Result<()> {
    // Parse optional leading `--db PATH`, then treat the rest as expressions.
    let mut db_path = default_db_path();
    let mut exprs: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            other => {
                exprs.push(other.to_string());
                i += 1;
            }
        }
    }
    if exprs.is_empty() {
        bail!("usage: sare run-batch [--db PATH] EXPR [EXPR...]");
    }
    let db = Db::open(&db_path)?;
    let items: Vec<SolveItem> = exprs.into_iter().map(SolveItem::new).collect();
    let mut loop_ = SolveLoop::new();
    let report = loop_.run_batch(&db, &items)?;
    println!("db: {}", db_path.display());
    println!(
        "attempted={} solved={} failed={} parse_errors={} expansions={} elapsed={:.3}s",
        report.stats.attempted,
        report.stats.solved,
        report.stats.failed,
        report.stats.parse_errors,
        report.stats.total_expansions,
        report.stats.total_elapsed_seconds,
    );
    for it in &report.per_item {
        let status = if it.solved {
            "✓"
        } else if it.error.is_some() {
            "?"
        } else {
            "✗"
        };
        println!(
            "  {} [{:9}] {:>3}s  {:>4}x  {:>40}",
            status,
            it.domain,
            it.steps,
            it.expansions,
            it.expression.chars().take(40).collect::<String>(),
        );
        if let Some(err) = &it.error {
            println!("      err: {err}");
        }
    }
    Ok(())
}

fn cmd_learn_file(args: &[String]) -> Result<()> {
    let file_path = args
        .first()
        .map(PathBuf::from)
        .context("usage: sare learn-file <path-to-file> [DB]")?;
    let db_path = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(default_db_path);
    let db = Db::open(&db_path)?;
    let report = import_learning_file(&file_path, &db)?;
    let graph = build_candidate_graph_from_file(&file_path)?;
    let verification = CandidateVerifier.verify_graph(&db, &graph)?;
    print_import_summary(&file_path, &db_path, &report);
    println!(
        "verification: relations {}/{}, causal {}/{}, procedures {}/{}, analogies {}/{}, inconsistencies {}/{}, concepts {}/{}",
        verification.summary.relations.verified,
        verification.summary.relations.seen,
        verification.summary.causal_claims.verified,
        verification.summary.causal_claims.seen,
        verification.summary.procedures.verified,
        verification.summary.procedures.seen,
        verification.summary.analogies.verified,
        verification.summary.analogies.seen,
        verification.summary.inconsistencies.verified,
        verification.summary.inconsistencies.seen,
        verification.summary.concepts.verified,
        verification.summary.concepts.seen,
    );
    Ok(())
}

fn cmd_learn_folder(args: &[String]) -> Result<()> {
    let (folder_path, db_path) = match args {
        [] => (ensure_default_source_inject_dir()?, default_db_path()),
        [one] if one.ends_with(".db") => (ensure_default_source_inject_dir()?, PathBuf::from(one)),
        [one] => (PathBuf::from(one), default_db_path()),
        [folder, db, ..] => (PathBuf::from(folder), PathBuf::from(db)),
    };
    let db = Db::open(&db_path)?;
    let report = import_learning_folder(&folder_path, &db)?;
    print_import_summary(&folder_path, &db_path, &report);
    Ok(())
}

fn cmd_learn_book(args: &[String]) -> Result<()> {
    let (file_path, db_path) = match args {
        [f] => (PathBuf::from(f), default_db_path()),
        [f, db, ..] => (PathBuf::from(f), PathBuf::from(db)),
        [] => bail!("usage: sare-cli learn-book FILE [DB]"),
    };
    let db = Db::open(&db_path)?;
    let report = sare_ingest::ingest_book(&file_path, &db)?;
    println!(
        "book-ingest: {} chunks, {} facts, {} tasks, {} skipped",
        report.chunks_processed, report.facts_added, report.tasks_added, report.skipped
    );
    Ok(())
}

fn cmd_learn_url(args: &[String]) -> Result<()> {
    let (url, db_path) = match args {
        [u] => (u.clone(), default_db_path()),
        [u, db, ..] => (u.clone(), PathBuf::from(db)),
        [] => bail!("usage: sare-cli learn-url URL [DB]"),
    };
    let db = Db::open(&db_path)?;
    let config = sare_ingest::WebLearnerConfig::default();
    let report = sare_ingest::fetch_and_ingest(&url, &db, &config)?;
    if report.skipped {
        println!("skipped (domain not allowed or non-text)");
    } else {
        println!(
            "web-ingest: {} bytes, {} facts, {} tasks",
            report.text_bytes, report.facts_added, report.tasks_added
        );
    }
    Ok(())
}

fn cmd_learn_wikipedia(args: &[String]) -> Result<()> {
    let mut path = PathBuf::new();
    let mut db_path = default_db_path();
    let mut max_articles: Option<usize> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db needs path")?.into();
                i += 2;
            }
            "--max" => {
                max_articles = Some(args.get(i + 1).context("--max needs N")?.parse()?);
                i += 2;
            }
            other => {
                path = PathBuf::from(other);
                i += 1;
            }
        }
    }
    if path.as_os_str().is_empty() {
        bail!("usage: sare-cli learn-wikipedia DUMP.xml[.bz2] [--db PATH] [--max N]");
    }
    let db = Db::open(&db_path)?;
    let report = sare_ingest::ingest_wikipedia_dump(&path, &db, max_articles)?;
    println!(
        "wikipedia-ingest: {} articles, {} facts, {} tasks, {} errors",
        report.articles_processed, report.facts_added, report.tasks_added, report.errors
    );
    Ok(())
}

fn cmd_daemon(args: &[String]) -> Result<()> {
    let mut db_path = default_db_path();
    let mut cycles: Option<usize> = None; // default: run forever
    let mut batch_size: usize = 24;
    let mut heartbeat_path: Option<std::path::PathBuf> =
        Some(std::path::PathBuf::from("data/daemon_heartbeat.json"));
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            "--cycles" => {
                cycles = Some(
                    args.get(i + 1)
                        .context("--cycles requires a value")?
                        .parse()
                        .context("invalid cycles")?,
                );
                i += 2;
            }
            "--batch-size" => {
                batch_size = args
                    .get(i + 1)
                    .context("--batch-size requires a value")?
                    .parse()
                    .context("invalid batch-size")?;
                i += 2;
            }
            "--forever" => {
                cycles = None;
                i += 1;
            }
            "--heartbeat" => {
                heartbeat_path = Some(
                    args.get(i + 1)
                        .context("--heartbeat requires a path")?
                        .into(),
                );
                i += 2;
            }
            "--no-heartbeat" => {
                heartbeat_path = None;
                i += 1;
            }
            other => bail!("unknown flag: {other}"),
        }
    }

    let db = Db::open(&db_path)?;
    let source_inject_dir = ensure_default_source_inject_dir()?;
    let _ = import_learning_folder(&source_inject_dir, &db);
    let pid = Some(std::process::id() as i64);
    let mut orchestrator = Orchestrator::new(OrchestratorConfig {
        role: RuntimeRole::Daemon,
        pid,
        code_version: env!("CARGO_PKG_VERSION").to_string(),
        snapshot_interval_seconds: 180,
        autonomy: AutonomyConfig {
            self_model_update_interval_secs: 900,
            ..AutonomyConfig::default()
        },
    });
    orchestrator.boot(&db)?;

    // Load hippocampus, forgetting prevention
    let mut hippocampus = sare_runtime::Hippocampus::new();
    let mut forgetting = sare_runtime::ForgettingPrevention::load(&db).unwrap_or_default();
    let mut dev_curriculum = sare_runtime::DevelopmentalCurriculum::load(&db).unwrap_or_default();

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    runtime.block_on(async move {
        let event_bus = sare_runtime::init_event_bus();
        let workspace = sare_runtime::init_global_workspace();
        workspace.clone().wire_to_event_bus().await;
        let _ = event_bus;

        let mut remaining = cycles.unwrap_or(usize::MAX);
        let mut cycle_count: u64 = 0;

        // Graceful shutdown via SIGTERM or Ctrl-C
        let shutdown = Arc::new(AtomicBool::new(false));
        {
            let sd = shutdown.clone();
            tokio::spawn(async move {
                #[cfg(unix)]
                {
                    use tokio::signal::unix::{signal, SignalKind};
                    let mut sig_term = signal(SignalKind::terminate())
                        .expect("SIGTERM handler failed");
                    tokio::select! {
                        _ = sig_term.recv() => {}
                        _ = tokio::signal::ctrl_c() => {}
                    }
                }
                #[cfg(not(unix))]
                { tokio::signal::ctrl_c().await.ok(); }
                tracing::info!("daemon: shutdown signal — finishing current cycle then saving");
                sd.store(true, Ordering::Relaxed);
            });
        }

        loop {
            if shutdown.load(Ordering::Relaxed) { break; }

            if let Some(goal) = orchestrator.goal_setter.active_goals().first() {
                workspace
                    .submit_bid(
                        "GoalSetter",
                        serde_json::json!({
                            "domain": goal.domain,
                            "goal_id": goal.id,
                            "source_kind": "goal_setter",
                        }),
                        goal.priority.clamp(0.0, 1.0),
                        goal.curriculum_weight.clamp(0.0, 1.0),
                    )
                    .await;
            }
            if let Ok(Some(snapshot)) =
                sare_memory::LearningRepo::new(&db).latest_snapshot("grounded_failure_breakdown")
            {
                let repair_pressure = snapshot
                    .payload
                    .get("no_candidate")
                    .and_then(serde_json::Value::as_u64)
                    .unwrap_or(0)
                    + snapshot
                        .payload
                        .get("verifier_mismatch")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0)
                    + snapshot
                        .payload
                        .get("route_rejected")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                if repair_pressure > 0 {
                    workspace
                        .submit_bid(
                            "GroundedRepair",
                            serde_json::json!({
                                "domain": snapshot.payload.get("domain"),
                                "source_kind": "grounded_review",
                            }),
                            ((repair_pressure as f64) / 8.0).clamp(0.2, 1.0),
                            0.9,
                        )
                        .await;
                }
            }
            if !orchestrator.last_wm_delta.domains_affected.is_empty() {
                workspace
                    .submit_bid(
                        "WorldModel",
                        serde_json::json!({
                            "domain": orchestrator.last_wm_delta.domains_affected.first(),
                            "source_kind": "uncertainty_reduction",
                        }),
                        orchestrator.last_wm_delta.surprise_score.clamp(0.0, 1.0),
                        0.85,
                    )
                    .await;
            }
            if let Ok((frontier_total, frontier_pending)) =
                sare_memory::LearningRepo::new(&db).frontier_counts()
            {
                if frontier_pending > 0 {
                    workspace
                        .submit_bid(
                            "Frontier",
                            serde_json::json!({
                                "pending": frontier_pending,
                                "total": frontier_total,
                                "source_kind": "failure_replay",
                            }),
                            ((frontier_pending as f64) / 12.0).clamp(0.2, 1.0),
                            0.7,
                        )
                        .await;
                }
            }
            for (domain, curiosity) in orchestrator.affective.curiosity_bias(2) {
                workspace
                    .submit_bid(
                        "Curiosity",
                        serde_json::json!({
                            "domain": domain,
                            "source_kind": "curiosity",
                        }),
                        curiosity.clamp(0.0, 1.0),
                        curiosity.clamp(0.0, 1.0),
                    )
                    .await;
            }
            workspace.select_once().await;
            let focus = workspace.last_winner().await.map(|winner| {
                let score = winner.score();
                let content = winner.content;
                sare_runtime::orchestrator::WorkspaceFocus {
                    module: winner.module,
                    domain: content
                        .get("domain")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string),
                    source_kind: content
                        .get("source_kind")
                        .and_then(serde_json::Value::as_str)
                        .map(str::to_string),
                    score,
                    content,
                }
            });
            let _ = orchestrator.set_workspace_focus(&db, focus);

            let cycle = orchestrator.run_daemon_cycle(&db, batch_size, cycle_count + 1)?;
            if let Ok(reloaded) = sare_runtime::ForgettingPrevention::load(&db) {
                forgetting = reloaded;
            }
            let report = &cycle.report;
            let solve_rate = report.stats.solved as f64 / report.stats.attempted.max(1) as f64;
            let transfer_stats = sare_memory::LearningRepo::new(&db).transfer_stats().unwrap_or_default();
            let grounded_summary = sare_memory::LearningRepo::new(&db)
                .latest_grounded_summary()
                .ok()
                .flatten()
                .or_else(|| {
                    sare_memory::LearningRepo::new(&db)
                        .grounded_learning_summary()
                        .ok()
                        .flatten()
                });
            let verified_transfer_rate = if transfer_stats.verified_transfer_runs > 0 {
                transfer_stats.verified_transfer_successes as f64
                    / transfer_stats.verified_transfer_runs as f64
            } else if transfer_stats.heldout_target_tests > 0 {
                transfer_stats.heldout_target_wins as f64
                    / transfer_stats.heldout_target_tests as f64
            } else {
                0.0
            };
            dev_curriculum.refresh_progress_signals(
                grounded_summary
                    .as_ref()
                    .map(|summary| summary.success_rate)
                    .unwrap_or(0.0),
                verified_transfer_rate,
            );
            let rpe = (solve_rate - 0.5) * 2.0;
            let modulation = orchestrator.homeostasis.search_modulation();
            let dopa_delta = orchestrator.dopamine.modulate_beam_width(1);
            let beam_delta = modulation.beam_delta + dopa_delta;

            // Ping hippocampus if we did real work
            if report.stats.attempted > 0 {
                hippocampus.ping_active();
            }

            // Tick hippocampus (may trigger sleep cycle)
            let _ = hippocampus.tick(&db);

            // Update developmental curriculum from domain rates
            for item in &report.per_item {
                dev_curriculum.record_outcome(&item.domain, item.solved);
            }

            // Every 50 cycles: consolidate forgetting prevention and save developmental state
            cycle_count += 1;
            if cycle_count % 50 == 0 {
                forgetting.consolidate();
                let _ = forgetting.save(&db);
                let _ = dev_curriculum.save(&db);
            }

            println!(
                "daemon-cycle={} attempted={} solved={} failed={} transfers={} rescues={} homeostasis={} beam_delta={} dopamine={:.2} rpe={:.2} surprise={:.2} truth={} stage={}",
                cycle_count,
                report.stats.attempted,
                report.stats.solved,
                report.stats.failed,
                report.stats.transfer_linked_solves,
                report.stats.rescue_successes,
                orchestrator.homeostasis.behavior_recommendation(),
                beam_delta,
                orchestrator.dopamine.effective_level(),
                rpe,
                report.per_item
                    .iter()
                    .filter_map(|item| item.avg_surprise)
                    .fold(0.0_f64, |acc, v| acc.max(v)),
                cycle.truth_gate_passed,
                dev_curriculum.stage.name(),
            );

            // Write heartbeat JSON (Python-compatible schema)
            if let Some(ref hb_path) = heartbeat_path {
                let hb = serde_json::json!({
                    "cycle": cycle_count,
                    "timestamp": chrono::Utc::now().to_rfc3339(),
                    "attempted": report.stats.attempted,
                    "solved": report.stats.solved,
                    "solve_rate": solve_rate,
                    "cycle_batch_size": cycle.cycle_batch_size,
                    "corpus_slices": cycle.corpus_slices,
                    "fast_path": true,
                    "homeostasis": orchestrator.homeostasis.behavior_recommendation(),
                    "dopamine": orchestrator.dopamine.effective_level(),
                    "truth_gate": cycle.truth_gate_passed,
                    "hippocampus": hippocampus.status_json(),
                    "curriculum_stage": dev_curriculum.stage.name(),
                    "active_goals": orchestrator.goal_setter.active_goals().len(),
                    "workspace_focus": orchestrator.workspace_focus,
                    "forgetting": forgetting.stats(),
                });
                // Atomic write
                if let Some(parent) = hb_path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let tmp = hb_path.with_extension("json.tmp");
                if fs::write(&tmp, hb.to_string()).is_ok() {
                    let _ = fs::rename(&tmp, hb_path);
                }
            }

            if remaining != usize::MAX {
                if remaining == 0 {
                    break;
                }
                remaining -= 1;
                if remaining == 0 {
                    break;
                }
            }
            let sleep_ms = if report.stats.attempted == 0 { 10 } else { 1 };
            tokio::time::sleep(Duration::from_millis(sleep_ms)).await;
        }

        // Final save on exit
        let _ = forgetting.save(&db);
        let _ = dev_curriculum.save(&db);
        let _ = orchestrator.goal_setter.save(&db);
        let _ = orchestrator.affective.save(&db);
        tracing::info!("daemon: clean shutdown after {} cycles", cycle_count);
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

fn ensure_default_source_inject_dir() -> Result<PathBuf> {
    let dir = PathBuf::from(DEFAULT_SOURCE_INJECT_DIR);
    fs::create_dir_all(&dir)
        .with_context(|| format!("create source inject dir {}", dir.display()))?;
    Ok(dir)
}

fn cmd_evolver(args: &[String]) -> Result<()> {
    let mut db_path = default_db_path();
    let mut cycles: usize = usize::MAX;
    let mut interval_secs: u64 = 30;
    let mut once = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            "--cycles" => {
                cycles = args
                    .get(i + 1)
                    .context("--cycles requires a value")?
                    .parse()
                    .context("invalid cycles")?;
                i += 2;
            }
            "--interval" => {
                interval_secs = args
                    .get(i + 1)
                    .context("--interval requires a value")?
                    .parse()
                    .context("invalid interval")?;
                i += 2;
            }
            "--once" => {
                once = true;
                i += 1;
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    if once {
        cycles = 1;
    }
    let db = Db::open(&db_path)?;
    let engine = EvolverEngine;
    engine.run_loop(
        &db,
        cycles,
        std::time::Duration::from_secs(interval_secs),
        None,
    )
}

fn cmd_eval(args: &[String]) -> Result<()> {
    let mut db_path = default_db_path();
    let mut persist = true;
    let mut credit_promotion = true;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            "--no-persist" => {
                persist = false;
                i += 1;
            }
            "--no-promotion" => {
                // Run against the raw default registry, ignoring any
                // ReflectionEngine-learned promotion order. Useful as a
                // regression floor / "did promotion actually help?" check.
                credit_promotion = false;
                i += 1;
            }
            other => bail!("unknown flag: {other}"),
        }
    }

    let db = Db::open(&db_path)?;
    let mut runner = EvalRunner::new();
    let report = runner.run(SUITE_V1, if credit_promotion { Some(&db) } else { None });

    println!(
        "eval suite={} code={} sha={}",
        report.suite,
        report.code_version,
        report.git_sha.as_deref().unwrap_or("?"),
    );
    println!(
        "  total={}  solved={}  rate={:.3}  parse_errors={}",
        report.total,
        report.solved,
        report.solve_rate(),
        report.parse_errors,
    );
    if let (Some(exp), Some(elapsed)) = (
        report.mean_expansions_solved,
        report.mean_elapsed_seconds_solved,
    ) {
        println!(
            "  mean_expansions_solved={:.1}  mean_elapsed_solved={:.4}s",
            exp, elapsed
        );
    }
    for d in &report.by_domain {
        println!(
            "  {:>10}  {}/{}  rate={:.3}",
            d.domain, d.solved, d.total, d.solve_rate
        );
    }
    for it in &report.per_item {
        let mark = if it.parse_error {
            "?"
        } else if it.solved {
            "✓"
        } else {
            "✗"
        };
        println!(
            "    {} [{:10}] exp={:>4} steps={:>3}  {}",
            mark, it.domain, it.expansions, it.steps, it.expression
        );
    }

    if persist {
        let id = runner.persist(&db, &report)?;
        println!("persisted eval_runs.id={id}");
    }
    Ok(())
}

fn cmd_induce(args: &[String]) -> Result<()> {
    let mut db_path = default_db_path();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    let db = Db::open(&db_path)?;
    let report = RuleInducer::default().run_cycle(&db)?;
    println!(
        "induce: episodes={} clusters={} proposed={} persisted={} promoted={}",
        report.episodes_considered,
        report.clusters_examined,
        report.candidates_proposed,
        report.candidates_persisted,
        report.candidates_promoted,
    );
    println!(
        "  rejected: trivial={} self_test={} eval_regression={}",
        report.candidates_rejected_trivial,
        report.candidates_rejected_self_test,
        report.candidates_rejected_eval_regression,
    );
    println!(
        "  eval baseline_solved={} after_promotion_solved={}",
        report.eval_baseline_solved, report.eval_after_promotion_solved
    );
    if !report.promoted_ids.is_empty() {
        println!("  promoted_ids:");
        for id in &report.promoted_ids {
            println!("    {id}");
        }
    }
    Ok(())
}

fn cmd_train_value_head(args: &[String]) -> Result<()> {
    let mut db_path = default_db_path();
    let mut config = ValueHeadTrainerConfig::default();
    let mut mlp_config = MlpTrainerConfig::default();
    let mut with_mlp = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--db" => {
                db_path = args.get(i + 1).context("--db requires a path")?.into();
                i += 2;
            }
            "--limit" => {
                let n: i64 = args
                    .get(i + 1)
                    .context("--limit requires a value")?
                    .parse()
                    .context("invalid --limit")?;
                config.episode_limit = n;
                mlp_config.episode_limit = n;
                i += 2;
            }
            "--lambda" => {
                config.lambda = args
                    .get(i + 1)
                    .context("--lambda requires a value")?
                    .parse()
                    .context("invalid --lambda")?;
                i += 2;
            }
            "--with-mlp" => {
                with_mlp = true;
                i += 1;
            }
            "--epochs" => {
                mlp_config.epochs = args
                    .get(i + 1)
                    .context("--epochs requires a value")?
                    .parse()
                    .context("invalid --epochs")?;
                i += 2;
            }
            "--lr" => {
                mlp_config.learning_rate = args
                    .get(i + 1)
                    .context("--lr requires a value")?
                    .parse()
                    .context("invalid --lr")?;
                i += 2;
            }
            "--batch" => {
                mlp_config.batch_size = args
                    .get(i + 1)
                    .context("--batch requires a value")?
                    .parse()
                    .context("invalid --batch")?;
                i += 2;
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    let db = Db::open(&db_path)?;
    let (head, report) = train_value_head(&db, &config)?;
    head.save(&db, "default")?;
    println!(
        "train-value-head: samples_used={} samples_seen={} mae={:.3} lambda={}",
        report.samples_used, report.samples_seen, report.training_mae, report.lambda,
    );
    println!(
        "  persisted as value_heads.default ({} features, model_v{})",
        head.feature_names.len(),
        head.model_version
    );
    let mut idx_w: Vec<(usize, f64)> = head
        .weights
        .iter()
        .copied()
        .enumerate()
        .take(head.feature_names.len())
        .collect();
    idx_w.sort_by(|a, b| b.1.abs().partial_cmp(&a.1.abs()).unwrap());
    println!("  top weights (lower = predicts fewer steps):");
    for (i, w) in idx_w.into_iter().take(5) {
        println!("    {:>16}  {:+.4}", head.feature_names[i], w);
    }

    if with_mlp {
        let (mlp, mreport) = train_residual_mlp(&db, &head, &mlp_config)?;
        mlp.save(&db, "residual_mlp")?;
        let improvement = mreport.linear_baseline_rmse - mreport.train_rmse;
        println!(
            "residual-mlp: samples_used={} val={} epochs={} train_rmse={:.4} val_rmse={:.4} (baseline {:.4}, Δ={:+.4})",
            mreport.samples_used,
            mreport.val_size,
            mreport.epochs_run,
            mreport.train_rmse,
            mreport.val_rmse,
            mreport.linear_baseline_rmse,
            improvement,
        );
        println!(
            "  composite MAE (steps)={:.3} — persisted as value_heads.residual_mlp",
            mreport.train_mae_steps
        );
    }
    Ok(())
}

fn cmd_llm_ping(args: &[String]) -> Result<()> {
    let mut prompt = "Reply with exactly the word PONG and nothing else.".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" => {
                prompt = args.get(i + 1).context("--prompt requires text")?.clone();
                i += 2;
            }
            other => bail!("unknown flag: {other}"),
        }
    }
    let cfg = LlmConfig::from_env().ok_or_else(|| {
        anyhow::anyhow!(
            "no OPENROUTER_API_KEY / SARE_LLM_API_KEY in env — \
             set one before calling llm-ping"
        )
    })?;
    println!(
        "config: provider={} base={} model={}",
        cfg.provider, cfg.base_url, cfg.model
    );

    // The bridge is async; spin up a small tokio runtime just for this
    // diagnostic call to avoid leaking runtime ownership concerns.
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("build tokio runtime")?;
    rt.block_on(async move {
        let client = LlmClient::new(cfg).context("build llm client")?;
        client.ping().await.context("LLM ping (/v1/models)")?;
        println!("ping: ok");
        let resp = client
            .chat(ChatRequest::new(vec![ChatMessage::user(prompt)]))
            .await
            .context("LLM chat round-trip")?;
        println!(
            "chat: model={} prompt_tokens={:?} completion_tokens={:?}",
            resp.model, resp.prompt_tokens, resp.completion_tokens
        );
        println!("reply: {}", resp.content.trim());
        Ok::<(), anyhow::Error>(())
    })?;
    Ok(())
}

fn print_import_summary(
    source: &std::path::Path,
    db: &std::path::Path,
    report: &sare_ingest::ImportReport,
) {
    println!("ok  source={}  db={}", source.display(), db.display());
    println!(
        "    seen={}  imported={}  skipped={}",
        report.records_seen, report.records_imported, report.records_skipped
    );
    for s in &report.sections {
        println!(
            "    {:<15} seen={:>7} imported={:>7} skipped={:>6}",
            s.name, s.seen, s.imported, s.skipped
        );
    }
}
