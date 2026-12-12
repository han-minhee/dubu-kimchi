mod render;
mod repl;
mod tui;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use dubu_kimchi_core::bench::{BenchSuite, run_benchmark_suite};
use dubu_kimchi_core::config::{Config, PermissionMode, ThinkingEffort};
use dubu_kimchi_core::llm::client::LlmClient;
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
    /// Preflight-verify planner and executor endpoints (health & active n_ctx/max_model_len)
    Preflight {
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
        }) => {
            apply_mode(&mut config, mode.as_deref());
            let thinking_override = thinking.as_deref().and_then(ThinkingEffort::parse);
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

            let outcome = orch.run_task(&prompt, Some(tx)).await?;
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
            match format {
                CliFormat::Json => {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "planner": p_rep,
                            "executor": e_rep,
                        }))?
                    );
                }
                CliFormat::Text => {
                    println!(
                        "planner : backend={} model={} ctx={:?}",
                        p_rep.backend.as_str(),
                        p_rep.model,
                        p_rep.reported_context_len
                    );
                    println!(
                        "executor: backend={} model={} ctx={:?}",
                        e_rep.backend.as_str(),
                        e_rep.model,
                        e_rep.reported_context_len
                    );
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
