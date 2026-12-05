use std::io::{self, Write};

use dubu_kimchi_core::llm::client::StreamDelta;
use dubu_kimchi_core::orchestrator::state::UiEvent;
use serde_json::json;
use tokio::sync::mpsc;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    Text,
    Json,
}

pub fn spawn_ui_renderer(
    format: OutputFormat,
    mut rx: mpsc::UnboundedReceiver<UiEvent>,
) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut in_thinking = false;
        while let Some(ev) = rx.recv().await {
            match format {
                OutputFormat::Json => {
                    let line = event_to_json(&ev);
                    println!("{line}");
                }
                OutputFormat::Text => match ev {
                    UiEvent::Preflight(rep) => {
                        eprintln!(
                            "[preflight] backend={} model={} ctx={:?} warnings={}",
                            rep.backend.as_str(),
                            rep.model,
                            rep.reported_context_len,
                            rep.warnings.len()
                        );
                        for w in rep.warnings {
                            eprintln!("  warn: {w}");
                        }
                    }
                    UiEvent::PhaseTransition {
                        from,
                        to,
                        model,
                        thinking,
                        swap_ms,
                        reason,
                    } => {
                        if in_thinking {
                            println!();
                            in_thinking = false;
                        }
                        eprintln!(
                            "\n[{} -> {} | model={} | thinking={} | swap={}ms | {}]",
                            from.as_str(),
                            to.as_str(),
                            model,
                            thinking,
                            swap_ms,
                            reason
                        );
                    }
                    UiEvent::StreamDelta { delta, .. } => match delta {
                        StreamDelta::Thinking(t) => {
                            if !in_thinking {
                                print!("\x1b[2m[think] ");
                                in_thinking = true;
                            }
                            print!("{t}");
                            let _ = io::stdout().flush();
                        }
                        StreamDelta::Content(c) => {
                            if in_thinking {
                                println!("\x1b[0m");
                                in_thinking = false;
                            }
                            print!("{c}");
                            let _ = io::stdout().flush();
                        }
                    },
                    UiEvent::ToolCall {
                        phase,
                        name,
                        arguments,
                    } => {
                        if in_thinking {
                            print!("\x1b[0m");
                            in_thinking = false;
                        }
                        println!("\n[tool:call {}] {} {}", phase.as_str(), name, arguments);
                    }
                    UiEvent::ToolResult {
                        phase,
                        name,
                        is_error,
                        summary,
                    } => {
                        let tag = if is_error { "ERR" } else { "OK" };
                        println!("[tool:{tag} {}] {} -> {}", phase.as_str(), name, summary);
                    }
                    UiEvent::Compaction(c) => {
                        eprintln!(
                            "[epoch {}] masked {} observations (trailing M={}), tokens {} -> {}",
                            c.epoch,
                            c.masked_turns,
                            c.preserved_trailing_window,
                            c.estimated_tokens_before,
                            c.estimated_tokens_after
                        );
                    }
                    UiEvent::Warning(w) => {
                        eprintln!("[warn] {w}");
                    }
                    UiEvent::Done(out) => {
                        if in_thinking {
                            print!("\x1b[0m");
                            in_thinking = false;
                        }
                        println!(
                            "\n[done phase={}] {}\ntrace: {}",
                            out.final_phase.as_str(),
                            out.summary,
                            out.trace_path.display()
                        );
                    }
                },
            }
        }
    })
}

fn event_to_json(ev: &UiEvent) -> serde_json::Value {
    match ev {
        UiEvent::Preflight(r) => json!({"event": "preflight", "data": r}),
        UiEvent::PhaseTransition {
            from,
            to,
            model,
            thinking,
            swap_ms,
            reason,
        } => json!({
            "event": "phase_transition",
            "from": from.as_str(),
            "to": to.as_str(),
            "model": model,
            "thinking": thinking,
            "swap_ms": swap_ms,
            "reason": reason,
        }),
        UiEvent::StreamDelta { phase, delta } => match delta {
            StreamDelta::Thinking(t) => {
                json!({"event": "thinking_delta", "phase": phase.as_str(), "text": t})
            }
            StreamDelta::Content(c) => {
                json!({"event": "content_delta", "phase": phase.as_str(), "text": c})
            }
        },
        UiEvent::ToolCall {
            phase,
            name,
            arguments,
        } => json!({
            "event": "tool_call",
            "phase": phase.as_str(),
            "name": name,
            "arguments": arguments,
        }),
        UiEvent::ToolResult {
            phase,
            name,
            is_error,
            summary,
        } => json!({
            "event": "tool_result",
            "phase": phase.as_str(),
            "name": name,
            "is_error": is_error,
            "summary": summary,
        }),
        UiEvent::Compaction(c) => json!({"event": "compaction", "data": c}),
        UiEvent::Warning(w) => json!({"event": "warning", "message": w}),
        UiEvent::Done(o) => json!({"event": "done", "outcome": &**o}),
    }
}
