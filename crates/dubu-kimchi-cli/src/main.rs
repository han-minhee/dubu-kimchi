mod render;
mod repl;
mod tui;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dubu_kimchi_core::bench::{BenchSuite, run_benchmark_suite};
use dubu_kimchi_core::config::{Config, EndpointSpec, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::llm::client::LlmClient;
use dubu_kimchi_core::llm::limits::ApiLimitTracker;
use dubu_kimchi_core::llm::vision::load_image_attachment;
use dubu_kimchi_core::orchestrator::state::{Orchestrator, OrchestratorOptions, UiEvent};
use dubu_kimchi_core::orchestrator::swarm::{SwarmCoordinator, SwarmSpec};
use dubu_kimchi_core::runtime::artifacts::list_sessions;
use dubu_kimchi_core::runtime::interaction::{
    HeadlessInteraction, InteractiveCliInteraction, SharedInteraction,
};
use dubu_kimchi_core::sandbox::policy::AutoPolicyApprover;
use dubu_kimchi_core::tools::git::git_repo_root;
use dubu_kimchi_web::api::serve;
use dubu_kimchi_web::hub::DaemonState;
use tokio::sync::mpsc;

use crate::render::{OutputFormat, spawn_ui_renderer};

#[derive(Parser)]
#[command(
    name = "dubu-kimchi",
    version,
    about = "Pure-Rust Antigravity-class local-LLM coding agent harness"
)]
struct Cli {
    #[arg(long, global = true)]
    config: Option<PathBuf>,

    #[arg(long, global = true)]
    workdir: Option<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Launch full 3-pane Antigravity-style TUI (default when no subcommand is provided)
    Tui {
        #[arg(long)]
        remote: Option<String>,
        #[arg(long)]
        token: Option<String>,
        #[arg(long)]
        mode: Option<String>,
    },
    /// Start the remote Web UI & API server (alias: serve)
    #[command(visible_alias = "serve")]
    Web {
        #[arg(long, default_value = "127.0.0.1:7842")]
        bind: String,
        #[arg(long)]
        token: Option<String>,
        #[arg(long)]
        no_auth: bool,
        #[arg(long)]
        open: bool,
    },
    /// Launch interactive line-based streaming REPL
    Repl {
        #[arg(long)]
        mode: Option<String>,
    },
    /// Research a question using the configured SearXNG instance
    Research {
        question: String,
        #[arg(long)]
        review_plan: bool,
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
    },
    /// Execute a single autonomous task
    Run {
        prompt: String,
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
        #[arg(long)]
        plan_only: bool,
        #[arg(long)]
        exec: bool,
        #[arg(long)]
        thinking: Option<String>,
        #[arg(long)]
        mode: Option<String>,
        #[arg(long = "image")]
        images: Vec<PathBuf>,
    },
    /// List persisted sessions in the active workspace
    Sessions {
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
    },
    /// Resume a persisted session by ID
    Resume {
        session_id: String,
        #[arg(default_value = "Continue from the saved session state.")]
        prompt: String,
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
        #[arg(long)]
        mode: Option<String>,
    },
    /// Preflight-verify planner, executor, swarm, and vision endpoints
    Preflight {
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
    },
    /// Show configured API/model limits and current rolling usage ledger
    Limits {
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
    },
    /// Run parallel subtasks in isolated git worktrees from a TOML spec
    Swarm {
        #[arg(long)]
        spec: PathBuf,
        #[arg(long, value_enum, default_value = "text")]
        format: CliFormat,
    },
    /// Run a Stage 6 controlled benchmark suite alternating profiles
    Bench {
        #[arg(long)]
        suite: PathBuf,
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Inspect a session's JSONL audit trace
    Trace {
        target: String,
        #[arg(long, default_value_t = 30)]
        tail: usize,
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

fn apply_mode(config: &mut Config, mode: Option<&str>) {
    if let Some(m) = mode.and_then(PermissionMode::parse) {
        config.permission_mode = m;
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliFormat {
    Text,
    Json,
}

impl From<CliFormat> for OutputFormat {
    fn from(value: CliFormat) -> Self {
        match value {
            CliFormat::Text => Self::Text,
            CliFormat::Json => Self::Json,
        }
    }
}

fn print_saved_research(
    id: &str,
    state: &dubu_kimchi_core::research::ResearchState,
    format: CliFormat,
) {
    match format {
        CliFormat::Json => println!(
            "{}",
            serde_json::json!({"kind":"research","session_id":id,"data":state})
        ),
        CliFormat::Text => {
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
}

async fn run_research(
    cfg: &Config,
    workdir: &Path,
    question: &str,
    review: bool,
    format: CliFormat,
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
            |state| match format {
                CliFormat::Json => println!(
                    "{}",
                    serde_json::json!({"kind":"research","session_id":id,"data":state})
                ),
                CliFormat::Text => {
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
    if matches!(format, CliFormat::Text) {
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

    let default_cfg_path = workdir.join("dubu-kimchi.toml");
    let cfg_path = cli.config.as_deref().or_else(|| {
        default_cfg_path
            .exists()
            .then_some(default_cfg_path.as_path())
    });
    let mut config = Config::load(cfg_path)?;

    match cli.command {
        None => {
            tui::runner::run_tui(config, workdir, None, None).await?;
        }
        Some(Commands::Tui {
            remote,
            token,
            mode,
        }) => {
            apply_mode(&mut config, mode.as_deref());
            let resolved_tok = token.or_else(|| std::env::var("DUBU_KIMCHI_WEB_TOKEN").ok());
            tui::runner::run_tui(config, workdir, remote, resolved_tok).await?;
        }
        Some(Commands::Web {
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
                println!("Remote TUI   : dubu-kimchi tui --remote {display_url} --token {tok}");
            } else {
                println!("Auth disabled (--no-auth)");
                println!("Remote TUI   : dubu-kimchi tui --remote {display_url}");
            }
            if open {
                open_browser(&display_url);
            }
            serve(state, &bind).await?;
        }
        Some(Commands::Repl { mode }) => {
            apply_mode(&mut config, mode.as_deref());
            repl::run_repl(config, workdir).await?;
        }
        Some(Commands::Research {
            question,
            review_plan,
            format,
        }) => {
            run_research(&config, &workdir, &question, review_plan, format).await?;
        }
        Some(Commands::Run {
            prompt,
            format,
            plan_only,
            exec,
            thinking,
            mode,
            images,
        }) => {
            apply_mode(&mut config, mode.as_deref());
            let thinking_override = thinking.as_deref().and_then(ThinkingEffort::parse);
            let mut loaded_images = Vec::with_capacity(images.len());
            for path in &images {
                loaded_images.push(load_image_attachment(
                    &workdir,
                    &path.to_string_lossy(),
                    config.vision.default_detail,
                    config.vision.max_image_bytes.max(1024),
                    false,
                )?);
            }
            let out_fmt: OutputFormat = format.into();
            let (approver, interaction, tx, ui_handle) =
                setup_cli_turn_ui(config.permission_mode, out_fmt);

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
                        dubu_kimchi_core::types::Phase::Exec
                    } else {
                        dubu_kimchi_core::types::Phase::Plan
                    },
                    ..OrchestratorOptions::default()
                },
                None,
            )
            .await?;

            let outcome = orch
                .run_task_with_images(&prompt, loaded_images, Some(tx))
                .await?;
            let _ = ui_handle.await;

            if outcome.final_phase == dubu_kimchi_core::types::Phase::Failed {
                std::process::exit(1);
            }
        }
        Some(Commands::Sessions { format }) => {
            let sessions = list_sessions(&workdir)?;
            match format {
                CliFormat::Json => println!("{}", serde_json::to_string_pretty(&sessions)?),
                CliFormat::Text => {
                    if sessions.is_empty() {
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
            }
        }
        Some(Commands::Resume {
            session_id,
            prompt,
            format,
            mode,
        }) => {
            let snapshot =
                dubu_kimchi_core::runtime::artifacts::SessionSnapshot::load(&workdir, &session_id)?;
            if let Some(state) = snapshot.research {
                print_saved_research(&session_id, &state, format);
                return Ok(());
            }
            apply_mode(&mut config, mode.as_deref());
            let out_fmt: OutputFormat = format.into();
            let (approver, interaction, tx, ui_handle) =
                setup_cli_turn_ui(config.permission_mode, out_fmt);

            let mut orch = Orchestrator::resume(
                config,
                &workdir,
                &session_id,
                approver,
                interaction,
                OrchestratorOptions {
                    stream: out_fmt == OutputFormat::Text,
                    ..OrchestratorOptions::default()
                },
            )
            .await?;
            let outcome = orch.run_task(&prompt, Some(tx)).await?;
            let _ = ui_handle.await;

            if outcome.final_phase == dubu_kimchi_core::types::Phase::Failed {
                std::process::exit(1);
            }
        }
        Some(Commands::Preflight { format }) => {
            let client = LlmClient::new();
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
            match format {
                CliFormat::Json => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "planner": p_rep,
                            "executor": e_rep,
                            "swarm": s_rep,
                            "vision": v_rep,
                        }))?
                    );
                }
                CliFormat::Text => {
                    print_preflight_line("planner ", &config.planner, &p_rep);
                    print_preflight_line("executor", &config.executor, &e_rep);
                    if let (Some(sep), Some(rep)) = (&config.swarm.endpoint, &s_rep) {
                        print_preflight_line("swarm   ", sep, rep);
                    }
                    if let (Some(vep), Some(rep)) = (&config.vision.endpoint, &v_rep) {
                        print_preflight_line("vision  ", vep, rep);
                    }
                }
            }
        }
        Some(Commands::Limits { format }) => {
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
                    match LlmClient::new()
                        .fetch_remote_usage(usage_url, Some(key), &config.planner.extra_headers)
                        .await
                    {
                        Ok(val) => remote_usage = Some(val),
                        Err(err) => remote_usage_error = Some(err.to_string()),
                    }
                }
            }
            match format {
                CliFormat::Json => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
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
                        }))?
                    );
                }
                CliFormat::Text => {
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
            }
        }
        Some(Commands::Swarm { spec, format }) => {
            let raw = std::fs::read_to_string(&spec)
                .with_context(|| format!("failed to read swarm spec {}", spec.display()))?;
            let parsed: SwarmSpec = toml::from_str(&raw)
                .with_context(|| format!("failed to parse swarm spec {}", spec.display()))?;
            let repo_root = git_repo_root(&workdir).await;
            let approver = policy_approver(config.permission_mode, false);
            let coord = SwarmCoordinator::new(config, repo_root, approver);
            let report = coord.run_spec(parsed, None).await?;
            let failed = report.has_failures();
            match format {
                CliFormat::Json => println!("{}", serde_json::to_string_pretty(&report)?),
                CliFormat::Text => {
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
            println!("{}", report.to_markdown());
        }
        Some(Commands::Trace { target, tail }) => {
            let path = resolve_trace_path(&workdir, &target);
            repl::print_trace_tail(&path, tail);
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
    use clap::CommandFactory;
    use std::path::Path;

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
