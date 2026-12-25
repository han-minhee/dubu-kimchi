mod render;
mod repl;
mod tui;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{ArgAction, Parser, Subcommand};
use dubu_kimchi_core::bench::{BenchSuite, run_benchmark_suite};
use dubu_kimchi_core::config::{Config, EndpointSpec, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::llm::client::LlmClient;
use dubu_kimchi_core::llm::limits::ApiLimitTracker;
use dubu_kimchi_core::llm::vision::load_image_attachment;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmSpec};
use dubu_kimchi_core::runtime::artifacts::{
    SessionSnapshot, delete_session, export_session_markdown, fork_session, list_sessions_filtered,
};
use dubu_kimchi_core::runtime::interaction::{
    HeadlessInteraction, InteractiveCliInteraction, SharedInteraction,
};
use dubu_kimchi_core::sandbox::policy::AutoPolicyApprover;
use dubu_kimchi_core::tools::git::git_repo_root;
use dubu_kimchi_core::types::{ImageAttachment, Phase};
use dubu_kimchi_web::api::serve;
use dubu_kimchi_web::hub::DaemonState;
use tokio::sync::{mpsc, watch};

use crate::render::{OutputFormat, spawn_ui_renderer};

#[derive(Parser)]
#[command(
    name = "dubu-kimchi",
    version,
    about = "Pure-Rust Antigravity-class local-LLM coding agent harness"
)]
struct Cli {
    /// Path to dubu-kimchi.toml configuration file
    #[arg(short = 'c', long, global = true)]
    config: Option<PathBuf>,

    /// Workspace directory (defaults to current directory)
    #[arg(short = 'w', long, global = true)]
    workdir: Option<PathBuf>,

    /// Repeatable config override (`key=value`, e.g. `planner.model=qwen3-0.6b`)
    #[arg(short = 's', long = "set", global = true, action = ArgAction::Append, value_name = "KEY=VALUE")]
    sets: Vec<String>,

    /// Permission mode override: safe, workspace, or headless
    #[arg(long, global = true)]
    mode: Option<String>,

    /// Emit machine-readable JSON output where supported
    #[arg(long, global = true, default_value_t = false)]
    json: bool,

    /// Remote Web UI daemon URL to attach the TUI to (default mode only)
    #[arg(long)]
    remote: Option<String>,

    /// Access token for `--remote` (or DUBU_KIMCHI_WEB_TOKEN)
    #[arg(long)]
    token: Option<String>,

    /// Launch interactive line-based streaming REPL instead of the full-screen TUI
    #[arg(long, default_value_t = false, conflicts_with = "remote")]
    plain: bool,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum SessionsAction {
    /// List persisted sessions in the active workspace
    List {
        /// Optional case-insensitive filter matching id, goal, or focus
        #[arg(short = 'q', long)]
        query: Option<String>,
    },
    /// Resume a persisted session by ID
    Resume {
        session_id: String,
        #[arg(default_value = "Continue from the saved session state.")]
        prompt: String,
        #[arg(long)]
        plan_only: bool,
        #[arg(long)]
        exec: bool,
        #[arg(long)]
        thinking: Option<String>,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
    },
    /// Inspect a session's JSONL audit trace
    Trace {
        target: String,
        #[arg(long, default_value_t = 30)]
        tail: usize,
    },
    /// Export a saved session as Markdown or JSON
    Export {
        session_id: String,
        /// Export format: md or json (defaults to json when --json is set)
        #[arg(long)]
        format: Option<String>,
    },
    /// Fork a saved session into a new session branch
    Fork {
        session_id: String,
        /// Exclusive turn index to fork before
        #[arg(long)]
        turn: Option<usize>,
    },
    /// Delete a saved session directory
    Delete { session_id: String },
}

#[derive(Subcommand)]
enum Commands {
    /// Execute a single autonomous task
    Run {
        prompt: String,
        #[arg(long)]
        plan_only: bool,
        #[arg(long)]
        exec: bool,
        #[arg(long)]
        thinking: Option<String>,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
    },
    /// Research a question using the configured SearXNG instance
    Research {
        question: String,
        #[arg(long)]
        review_plan: bool,
    },
    /// Start the remote Web UI and API server
    Serve {
        #[arg(long, default_value = "127.0.0.1:7842")]
        bind: String,
        #[arg(long)]
        token: Option<String>,
        #[arg(long)]
        no_auth: bool,
        #[arg(long)]
        open: bool,
    },
    /// List, resume, or inspect persisted sessions (default: list)
    Sessions {
        #[command(subcommand)]
        action: Option<SessionsAction>,
    },
    /// Verify endpoints (preflight) and inspect API/model limits and rolling usage
    Doctor {
        #[arg(long, default_value_t = false, conflicts_with = "limits_only")]
        preflight_only: bool,
        #[arg(long, default_value_t = false, conflicts_with = "preflight_only")]
        limits_only: bool,
    },
    /// Run parallel subtasks in isolated git worktrees from a TOML spec
    Swarm {
        /// Path to swarm TOML specification
        spec: PathBuf,
    },
    /// Run a controlled benchmark suite alternating profiles
    Bench {
        /// Path to benchmark suite TOML specification
        suite: PathBuf,
        #[arg(short = 'o', long)]
        out: Option<PathBuf>,
    },
}

pub(crate) fn policy_approver(
    mode: PermissionMode,
    interactive_prompt: bool,
) -> Arc<AutoPolicyApprover> {
    Arc::new(AutoPolicyApprover {
        mode,
        interactive_prompt,
    })
}

pub(crate) fn setup_cli_turn_ui(
    mode: PermissionMode,
    format: OutputFormat,
) -> (
    Arc<AutoPolicyApprover>,
    SharedInteraction,
    mpsc::UnboundedSender<UiEvent>,
    tokio::task::JoinHandle<()>,
) {
    let interactive = format == OutputFormat::Text && mode != PermissionMode::HeadlessDenyTier3;
    let approver = policy_approver(mode, interactive);
    let interaction: SharedInteraction = if interactive {
        Arc::new(InteractiveCliInteraction)
    } else {
        Arc::new(HeadlessInteraction)
    };
    let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
    let ui_handle = spawn_ui_renderer(format, rx);
    (approver, interaction, tx, ui_handle)
}

pub(crate) fn parse_compact_command(input: &str) -> Option<(Option<String>, bool)> {
    let rest = if input == "/compact" {
        ""
    } else {
        input.strip_prefix("/compact ")?.trim()
    };
    let mut deterministic = false;
    let mut note_parts = Vec::new();
    for tok in rest.split_whitespace() {
        if tok == "--deterministic" || tok == "--fast" {
            deterministic = true;
        } else {
            note_parts.push(tok);
        }
    }
    let note = note_parts.join(" ");
    Some(((!note.is_empty()).then_some(note), deterministic))
}

fn output_format(as_json: bool) -> OutputFormat {
    if as_json {
        OutputFormat::Json
    } else {
        OutputFormat::Text
    }
}

fn parse_thinking_override(raw: Option<&str>) -> Result<Option<ThinkingEffort>> {
    match raw {
        Some(s) => ThinkingEffort::parse(s).map(Some).with_context(|| {
            format!("invalid --thinking '{s}' (expected off|low|medium|high|xhigh)")
        }),
        None => Ok(None),
    }
}

fn load_images(workdir: &Path, paths: &[PathBuf], config: &Config) -> Result<Vec<ImageAttachment>> {
    let mut loaded = Vec::with_capacity(paths.len());
    for path in paths {
        loaded.push(load_image_attachment(
            workdir,
            &path.to_string_lossy(),
            config.vision.default_detail,
            config.vision.max_image_bytes.max(1024),
            false,
        )?);
    }
    Ok(loaded)
}

fn spawn_cancel_watcher() -> (watch::Receiver<bool>, tokio::task::JoinHandle<()>) {
    let (tx, rx) = watch::channel(false);
    let handle = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = tx.send(true);
        }
    });
    (rx, handle)
}

fn print_saved_research(
    id: &str,
    state: &dubu_kimchi_core::research::ResearchState,
    as_json: bool,
) {
    if as_json {
        println!(
            "{}",
            serde_json::json!({"kind":"research","session_id":id,"data":state})
        );
    } else {
        println!(
            "[{}] {} ({} pages)",
            state.status,
            state.activity,
            state.sources.len()
        );
        if let Some(report) = &state.report {
            println!("{report}");
        } else {
            for query in &state.plan {
                println!("- {query}");
            }
            for source in &state.sources {
                println!("[{}] {}", source.id, source.url);
            }
        }
    }
}

async fn run_research(
    cfg: &Config,
    workdir: &Path,
    question: &str,
    review: bool,
    as_json: bool,
) -> Result<()> {
    use std::io::IsTerminal;
    anyhow::ensure!(
        !review || std::io::stdin().is_terminal(),
        "--review-plan needs interactive input; omit it to start immediately"
    );
    let session = dubu_kimchi_core::research::ResearchSession::create(workdir, question, cfg)?;
    let id = session.id.clone();
    let (stop, rx) = tokio::sync::oneshot::channel();
    let signal = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            let _ = stop.send(());
        }
    });
    let result = session
        .run(
            cfg,
            review,
            Arc::new(InteractiveCliInteraction),
            rx,
            |state| {
                if as_json {
                    println!(
                        "{}",
                        serde_json::json!({"kind":"research","session_id":id,"data":state})
                    );
                } else {
                    eprintln!(
                        "[{}] {} ({} pages)",
                        state.status,
                        state.activity,
                        state.sources.len()
                    );
                    if state.activity == "Research plan ready" {
                        eprintln!("{}", state.plan.join("\n"));
                    }
                }
            },
        )
        .await;
    signal.abort();
    let report = result?;
    if !as_json {
        println!("{report}");
        eprintln!("Saved session {id}");
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let workdir = match cli.workdir {
        Some(p) => p,
        None => std::env::current_dir()?,
    };

    let mut config = Config::load_with_discovery(cli.config.as_deref(), &workdir)?;
    for expr in &cli.sets {
        config.apply_set(expr)?;
    }
    if let Some(m) = cli.mode.as_deref() {
        let mode = PermissionMode::parse(m)
            .with_context(|| format!("invalid --mode '{m}' (expected safe|workspace|headless)"))?;
        config.permission_mode = mode;
    }

    let as_json = cli.json;
    match cli.command {
        None => {
            if cli.plain {
                repl::run_repl(config, workdir).await?;
            } else {
                let resolved_tok = cli
                    .token
                    .or_else(|| std::env::var("DUBU_KIMCHI_WEB_TOKEN").ok());
                tui::runner::run_tui(config, workdir, cli.remote, resolved_tok).await?;
            }
        }
        Some(Commands::Serve {
            bind,
            token,
            no_auth,
            open,
        }) => {
            let auth_token = if no_auth {
                None
            } else {
                Some(
                    token
                        .or_else(|| std::env::var("DUBU_KIMCHI_WEB_TOKEN").ok())
                        .unwrap_or_else(|| {
                            format!(
                                "dk_{}",
                                &dubu_kimchi_core::llm::canonical::sha256_hex(&format!(
                                    "{:?}-{}",
                                    std::time::SystemTime::now(),
                                    std::process::id()
                                ))[..16]
                            )
                        }),
                )
            };
            let state = DaemonState::new(config, workdir, auth_token.clone());
            let display_url = format!("http://{bind}");
            println!("Dubu Kimchi Web UI listening on {display_url}");
            if let Some(ref tok) = auth_token {
                println!("Access token : {tok}");
                println!("Remote TUI   : dubu-kimchi --remote {display_url} --token {tok}");
            } else {
                println!("Auth disabled (--no-auth)");
                println!("Remote TUI   : dubu-kimchi --remote {display_url}");
            }
            if open {
                open_browser(&display_url);
            }
            serve(state, &bind).await?;
        }
        Some(Commands::Research {
            question,
            review_plan,
        }) => {
            run_research(&config, &workdir, &question, review_plan, as_json).await?;
        }
        Some(Commands::Run {
            prompt,
            plan_only,
            exec,
            thinking,
            images,
        }) => {
            let thinking_override = parse_thinking_override(thinking.as_deref())?;
            let loaded_images = load_images(&workdir, &images, &config)?;
            let out_fmt = output_format(as_json);
            let (approver, interaction, tx, ui_handle) =
                setup_cli_turn_ui(config.permission_mode, out_fmt);
            let (cancel_rx, cancel_handle) = spawn_cancel_watcher();

            let skip_initial_plan = config.orchestrator.skip_initial_plan;
            let mut orch = Orchestrator::create_with_runtime(
                config,
                &workdir,
                approver,
                interaction,
                OrchestratorOptions {
                    plan_only,
                    stream: out_fmt == OutputFormat::Text,
                    thinking_override,
                    start_phase: if (exec || skip_initial_plan) && !plan_only {
                        Phase::Exec
                    } else {
                        Phase::Plan
                    },
                    cancel_rx: Some(cancel_rx),
                    ..OrchestratorOptions::default()
                },
                None,
            )
            .await?;

            let result = orch
                .run_task_with_images(&prompt, loaded_images, Some(tx))
                .await;
            cancel_handle.abort();
            let _ = ui_handle.await;
            let outcome = result?;

            if outcome.final_phase == Phase::Failed {
                std::process::exit(1);
            }
        }
        Some(Commands::Sessions { action }) => {
            match action.unwrap_or(SessionsAction::List { query: None }) {
                SessionsAction::List { query } => {
                    let sessions = list_sessions_filtered(&workdir, query.as_deref())?;
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&sessions)?);
                    } else if sessions.is_empty() {
                        println!("No saved sessions under {}", workdir.display());
                    } else {
                        for s in sessions {
                            println!(
                                "{} [{}] steps={}/{} focus={} goal={}",
                                s.session_id,
                                s.phase.as_str(),
                                s.steps_done,
                                s.steps_total,
                                s.focus.as_deref().unwrap_or("-"),
                                s.goal
                            );
                        }
                    }
                }
                SessionsAction::Resume {
                    session_id,
                    prompt,
                    plan_only,
                    exec,
                    thinking,
                    images,
                } => {
                    let snapshot = SessionSnapshot::load(&workdir, &session_id)?;
                    if let Some(state) = snapshot.research {
                        print_saved_research(&session_id, &state, as_json);
                        return Ok(());
                    }
                    let thinking_override = parse_thinking_override(thinking.as_deref())?;
                    let loaded_images = load_images(&workdir, &images, &config)?;
                    let out_fmt = output_format(as_json);
                    let (approver, interaction, tx, ui_handle) =
                        setup_cli_turn_ui(config.permission_mode, out_fmt);
                    let (cancel_rx, cancel_handle) = spawn_cancel_watcher();

                    let mut orch = Orchestrator::resume(
                        config,
                        &workdir,
                        &session_id,
                        approver,
                        interaction,
                        OrchestratorOptions {
                            plan_only,
                            stream: out_fmt == OutputFormat::Text,
                            thinking_override,
                            start_phase: if exec && !plan_only {
                                Phase::Exec
                            } else {
                                Phase::Plan
                            },
                            cancel_rx: Some(cancel_rx),
                            ..OrchestratorOptions::default()
                        },
                    )
                    .await?;
                    if plan_only {
                        orch.phase = Phase::Plan;
                    }
                    let result = orch
                        .run_task_with_images(&prompt, loaded_images, Some(tx))
                        .await;
                    cancel_handle.abort();
                    let _ = ui_handle.await;
                    let outcome = result?;

                    if outcome.final_phase == Phase::Failed {
                        std::process::exit(1);
                    }
                }
                SessionsAction::Trace { target, tail } => {
                    let path = resolve_trace_path(&workdir, &target);
                    if as_json {
                        repl::print_trace_tail_json(&path, tail)?;
                    } else {
                        repl::print_trace_tail(&path, tail);
                    }
                }
                SessionsAction::Export { session_id, format } => {
                    let snap = SessionSnapshot::load(&workdir, &session_id)?;
                    let fmt = format
                        .as_deref()
                        .unwrap_or(if as_json { "json" } else { "md" })
                        .to_ascii_lowercase();
                    match fmt.as_str() {
                        "md" | "markdown" => print!("{}", export_session_markdown(&snap)),
                        "json" => println!("{}", serde_json::to_string_pretty(&snap)?),
                        other => anyhow::bail!("invalid --format '{other}' (expected md|json)"),
                    }
                }
                SessionsAction::Fork { session_id, turn } => {
                    let forked = fork_session(&workdir, &session_id, turn)?;
                    if as_json {
                        println!("{}", serde_json::to_string_pretty(&forked)?);
                    } else {
                        println!(
                            "Forked {} -> {} (turns={}, phase={})",
                            session_id,
                            forked.session_id,
                            forked.turns.len(),
                            forked.phase.as_str()
                        );
                    }
                }
                SessionsAction::Delete { session_id } => {
                    delete_session(&workdir, &session_id)?;
                    if as_json {
                        println!("{}", serde_json::json!({"deleted": session_id}));
                    } else {
                        println!("Deleted session {session_id}");
                    }
                }
            }
        }
        Some(Commands::Doctor {
            preflight_only,
            limits_only,
        }) => {
            let run_preflight = !limits_only;
            let run_limits = !preflight_only;
            let client = LlmClient::new();

            let preflight_json = if run_preflight {
                let p_rep = client
                    .preflight(&config.planner, &config.context_budget)
                    .await?;
                let e_rep = client
                    .preflight(&config.executor, &config.context_budget)
                    .await?;
                let s_rep = if let Some(ref sep) = config.swarm.endpoint {
                    Some(client.preflight(sep, &config.context_budget).await?)
                } else {
                    None
                };
                let v_rep = if let Some(ref vep) = config.vision.endpoint {
                    Some(client.preflight(vep, &config.context_budget).await?)
                } else {
                    None
                };
                if !as_json {
                    println!("Preflight");
                    print_preflight_line("  planner ", &config.planner, &p_rep);
                    print_preflight_line("  executor", &config.executor, &e_rep);
                    if let (Some(sep), Some(rep)) = (&config.swarm.endpoint, &s_rep) {
                        print_preflight_line("  swarm   ", sep, rep);
                    }
                    if let (Some(vep), Some(rep)) = (&config.vision.endpoint, &v_rep) {
                        print_preflight_line("  vision  ", vep, rep);
                    }
                }
                Some(serde_json::json!({
                    "planner": p_rep,
                    "executor": e_rep,
                    "swarm": s_rep,
                    "vision": v_rep,
                }))
            } else {
                None
            };

            let limits_json = if run_limits {
                let tracker = ApiLimitTracker::new(config.api_limits.clone(), &workdir);
                let snap = tracker.snapshot();
                let mut remote_usage: Option<serde_json::Value> = None;
                let mut remote_usage_error: Option<String> = None;
                if let Some(ref usage_url) = config.api_limits.usage_url {
                    let api_key = config
                        .planner
                        .resolved_api_key()
                        .or_else(|| config.executor.resolved_api_key());
                    if let Some(ref key) = api_key {
                        match client
                            .fetch_remote_usage(usage_url, Some(key), &config.planner.extra_headers)
                            .await
                        {
                            Ok(val) => remote_usage = Some(val),
                            Err(err) => remote_usage_error = Some(err.to_string()),
                        }
                    }
                }
                if !as_json {
                    if run_preflight {
                        println!();
                    }
                    println!(
                        "API Pool: {} (action={:?}, warn_at={:.0}%)",
                        if config.api_limits.pool_name.is_empty() {
                            "-"
                        } else {
                            &config.api_limits.pool_name
                        },
                        config.api_limits.on_limit_reached,
                        config.api_limits.warn_at_fraction * 100.0
                    );
                    println!(
                        "  shared concurrency={:?} rpm={:?} | limits: 5h=${:?} (req={:?}) weekly=${:?} monthly=${:?} session=${:?}",
                        config.api_limits.shared_max_concurrency,
                        config.api_limits.shared_max_rpm,
                        config.api_limits.rolling_5h_usd_limit,
                        config.api_limits.rolling_5h_requests_limit,
                        config.api_limits.weekly_usd_limit,
                        config.api_limits.monthly_usd_limit,
                        config.api_limits.session_usd_limit,
                    );
                    println!(
                        "  usage: 5h=${:.4} ({} reqs) | weekly=${:.4} | monthly=${:.4} | ledger={}",
                        snap.rolling_5h_usd,
                        snap.rolling_5h_requests,
                        snap.weekly_usd,
                        snap.monthly_usd,
                        snap.ledger_path
                            .as_ref()
                            .map_or_else(|| "(disabled)".to_owned(), |p| p.display().to_string())
                    );
                    if let Some(ref val) = remote_usage {
                        if let Some(u) = val.get("usage") {
                            println!(
                                "  remote usage: {} | {} | {}",
                                format_remote_window("5h", u.get("rolling")),
                                format_remote_window("weekly", u.get("weekly")),
                                format_remote_window("monthly", u.get("monthly")),
                            );
                        } else {
                            println!("  remote usage: {val}");
                        }
                    } else if let Some(ref err) = remote_usage_error {
                        println!("  remote usage: unavailable ({err})");
                    } else if let Some(ref usage_url) = config.api_limits.usage_url {
                        println!(
                            "  remote usage: configured ({usage_url}) — set API key env var to query live Go meter"
                        );
                    }
                    println!(
                        "Vision routing: {:?} (max_images_in_context={}, max_image_bytes={}, default_detail={})",
                        config.vision.routing,
                        config.vision.max_images_in_context,
                        config.vision.max_image_bytes,
                        config.vision.default_detail.as_str()
                    );
                    print_role_limits("planner ", &config.planner, &config.context_budget);
                    print_role_limits("executor", &config.executor, &config.context_budget);
                    if let Some(ref sep) = config.swarm.endpoint {
                        print_role_limits("swarm   ", sep, &config.context_budget);
                    }
                    if let Some(ref vep) = config.vision.endpoint {
                        print_role_limits("vision  ", vep, &config.context_budget);
                    }
                }
                Some(serde_json::json!({
                    "api_limits": config.api_limits,
                    "vision_policy": config.vision,
                    "roles": {
                        "planner": endpoint_limit_summary(&config.planner, &config.context_budget),
                        "executor": endpoint_limit_summary(&config.executor, &config.context_budget),
                        "swarm": config.swarm.endpoint.as_ref().map(|e| endpoint_limit_summary(e, &config.context_budget)),
                        "vision": config.vision.endpoint.as_ref().map(|e| endpoint_limit_summary(e, &config.context_budget)),
                    },
                    "usage_snapshot": snap,
                    "remote_usage": remote_usage,
                    "remote_usage_error": remote_usage_error,
                }))
            } else {
                None
            };

            if as_json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "preflight": preflight_json,
                        "limits": limits_json,
                    }))?
                );
            }
        }
        Some(Commands::Swarm { spec }) => {
            let raw = std::fs::read_to_string(&spec)
                .with_context(|| format!("failed to read swarm spec {}", spec.display()))?;
            let parsed: SwarmSpec = toml::from_str(&raw)
                .with_context(|| format!("failed to parse swarm spec {}", spec.display()))?;
            let repo_root = git_repo_root(&workdir).await;
            let approver = policy_approver(config.permission_mode, false);
            let coord = SwarmCoordinator::new(config, repo_root, approver);
            let report = if as_json {
                coord.run_spec(parsed, None).await?
            } else {
                let (tx, rx) = mpsc::unbounded_channel::<UiEvent>();
                let ui_handle = spawn_ui_renderer(OutputFormat::Text, rx);
                let res = coord.run_spec(parsed, Some(tx)).await;
                let _ = ui_handle.await;
                res?
            };
            let failed = report.has_failures();
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!(
                    "Swarm {} complete (prefix_sha={})",
                    report.swarm_id, report.prefix_sha256
                );
                for w in report.workers {
                    println!(
                        "  - {} [{}] branch={} summary={}",
                        w.task_id,
                        w.final_phase.as_str(),
                        w.branch,
                        w.summary
                    );
                    if w.worktree_path.is_dir() {
                        println!("    worktree={}", w.worktree_path.display());
                    }
                }
            }
            if failed {
                std::process::exit(1);
            }
        }
        Some(Commands::Bench { suite, out }) => {
            let raw = std::fs::read_to_string(&suite)
                .with_context(|| format!("failed to read bench suite {}", suite.display()))?;
            let parsed: BenchSuite = toml::from_str(&raw)
                .with_context(|| format!("failed to parse bench suite {}", suite.display()))?;
            let approver = policy_approver(PermissionMode::HeadlessDenyTier3, false);
            let report = run_benchmark_suite(&parsed, approver).await?;
            if let Some(out_path) = out {
                std::fs::write(&out_path, serde_json::to_string_pretty(&report)?)?;
            }
            if as_json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                println!("{}", report.to_markdown());
            }
        }
    }

    Ok(())
}

fn print_preflight_line(
    label: &str,
    ep: &EndpointSpec,
    rep: &dubu_kimchi_core::llm::client::PreflightReport,
) {
    let eff = ep.effective_thinking_effort(ep.thinking_effort);
    println!(
        "{label}: backend={} model={} ctx={:?} target_ctx={} reasoning={} vision={}({}) max_out={:?}",
        rep.backend.as_str(),
        rep.model,
        rep.reported_context_len,
        rep.target_context_tokens,
        eff.openai_wire_str(),
        if ep.vision.enabled { "on" } else { "off" },
        ep.vision.detail.as_str(),
        ep.limits.max_output_tokens,
    );
    for w in &rep.warnings {
        println!("  warn: {w}");
    }
}

fn endpoint_limit_summary(
    ep: &EndpointSpec,
    base_budget: &dubu_kimchi_core::config::ContextBudget,
) -> serde_json::Value {
    let eff_budget = ep.effective_budget(base_budget);
    let eff_thinking = ep.effective_thinking_effort(ep.thinking_effort);
    serde_json::json!({
        "backend": ep.backend.as_str(),
        "base_url": ep.base_url,
        "model": ep.model,
        "api_key_env": ep.api_key_env,
        "api_key_configured": ep.resolved_api_key().is_some(),
        "effective_thinking_effort": eff_thinking.openai_wire_str(),
        "send_reasoning_effort": ep.send_reasoning_effort,
        "effective_target_context_tokens": eff_budget.target_context_tokens,
        "effective_compaction_threshold": eff_budget.epoch_compaction_threshold,
        "limits": ep.limits,
        "vision": ep.vision,
    })
}

fn format_remote_window(label: &str, window: Option<&serde_json::Value>) -> String {
    let Some(w) = window else {
        return format!("{label}=n/a");
    };
    let status = w.get("status").and_then(|v| v.as_str()).unwrap_or("?");
    let pct = w
        .get("percent")
        .and_then(|v| v.as_f64())
        .map_or_else(|| "?".to_owned(), |p| format!("{p:.1}%"));
    let resets = w.get("resetsAt").and_then(|v| v.as_str()).unwrap_or("-");
    format!("{label}={pct} ({status}, resets={resets})")
}

fn print_role_limits(
    label: &str,
    ep: &EndpointSpec,
    base_budget: &dubu_kimchi_core::config::ContextBudget,
) {
    let eff_budget = ep.effective_budget(base_budget);
    let eff_thinking = ep.effective_thinking_effort(ep.thinking_effort);
    let key_status = if ep.resolved_api_key().is_some() {
        "set"
    } else if ep.api_key_env.is_some() {
        "missing"
    } else {
        "none"
    };
    println!(
        "  {label}: model={} key={key_status} effort={} ctx={} compact={} max_out={:?} req_cap={:?} rpm={:?} conc={:?} vision={}({}) rates=${:.2}/${:.2}/1M",
        ep.model,
        eff_thinking.openai_wire_str(),
        eff_budget.target_context_tokens,
        eff_budget.epoch_compaction_threshold,
        ep.limits.max_output_tokens,
        ep.limits.max_requests_per_session,
        ep.limits.max_rpm,
        ep.limits.max_concurrency,
        if ep.vision.enabled { "on" } else { "off" },
        ep.vision.detail.as_str(),
        ep.limits.input_usd_per_1m,
        ep.limits.output_usd_per_1m,
    );
}

fn resolve_trace_path(workdir: &Path, target: &str) -> PathBuf {
    let p = Path::new(target);
    if p.exists() {
        return p.to_path_buf();
    }
    workdir
        .join(".dubu-kimchi")
        .join("sessions")
        .join(target)
        .join("trace.jsonl")
}

fn open_browser(url: &str) {
    #[cfg(windows)]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", url])
            .spawn();
    }
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open").arg(url).spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(url).spawn();
    }
}

#[cfg(test)]
mod tests {
    use super::Cli;
    use clap::{CommandFactory, Parser};
    use std::path::Path;

    #[test]
    fn simplified_cli_surface_and_retired_commands() {
        assert!(Cli::try_parse_from(["dubu-kimchi"]).is_ok());
        assert!(Cli::try_parse_from(["dubu-kimchi", "--plain"]).is_ok());
        assert!(
            Cli::try_parse_from(["dubu-kimchi", "-s", "planner.model=qwen3-0.6b", "doctor"])
                .is_ok()
        );
        assert!(Cli::try_parse_from(["dubu-kimchi", "sessions", "list", "-q", "auth"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "dubu-kimchi",
                "sessions",
                "resume",
                "s1",
                "--plan-only",
                "--thinking",
                "high",
                "--image",
                "ui.png",
            ])
            .is_ok()
        );
        assert!(Cli::try_parse_from(["dubu-kimchi", "sessions", "resume", "s1", "--exec"]).is_ok());
        assert!(Cli::try_parse_from(["dubu-kimchi", "sessions", "trace", "s1"]).is_ok());
        assert!(
            Cli::try_parse_from([
                "dubu-kimchi",
                "sessions",
                "export",
                "s1",
                "--format",
                "json"
            ])
            .is_ok()
        );
        assert!(
            Cli::try_parse_from(["dubu-kimchi", "sessions", "fork", "s1", "--turn", "3"]).is_ok()
        );
        assert!(Cli::try_parse_from(["dubu-kimchi", "sessions", "delete", "s1"]).is_ok());
        assert!(Cli::try_parse_from(["dubu-kimchi", "swarm", "swarm.toml"]).is_ok());
        assert!(Cli::try_parse_from(["dubu-kimchi", "bench", "suite.toml"]).is_ok());

        assert!(super::parse_thinking_override(None).unwrap().is_none());
        assert!(
            super::parse_thinking_override(Some("high"))
                .unwrap()
                .is_some()
        );
        assert!(super::parse_thinking_override(Some("bogus")).is_err());

        for retired in [
            "tui",
            "web",
            "repl",
            "resume",
            "preflight",
            "limits",
            "trace",
        ] {
            assert!(
                Cli::try_parse_from(["dubu-kimchi", retired]).is_err(),
                "retired command `{retired}` should not parse"
            );
        }
        assert_eq!(Cli::command().get_subcommands().count(), 7);
    }

    #[test]
    fn llms_txt_links_and_cli_subcommands_stay_in_sync() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("workspace root");
        let llms_text = std::fs::read_to_string(root.join("llms.txt")).unwrap();
        for sub in Cli::command().get_subcommands() {
            let name = sub.get_name();
            if name == "help" {
                continue;
            }
            assert!(
                llms_text.contains(name),
                "dubu-kimchi subcommand `{name}` missing from llms.txt"
            );
        }
        for doc_name in ["llms.txt", "AGENTS.md"] {
            let doc_text = std::fs::read_to_string(root.join(doc_name)).unwrap();
            let mut rest = doc_text.as_str();
            while let Some(open) = rest.find("](") {
                let after = &rest[open + 2..];
                let Some(close) = after.find(')') else {
                    break;
                };
                let target = after[..close].split_whitespace().next().unwrap_or("");
                if !target.is_empty()
                    && !target.starts_with("http://")
                    && !target.starts_with("https://")
                    && !target.starts_with("mailto:")
                    && !target.starts_with('#')
                {
                    let rel = target.split('#').next().unwrap_or(target);
                    assert!(
                        root.join(rel).exists(),
                        "{doc_name} has broken relative link: {target}"
                    );
                }
                rest = &after[close + 1..];
            }
        }
    }
}
