use dubu_kimchi_core::runtime::interaction::InteractionKind;
use dubu_kimchi_core::types::Phase;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, Paragraph, Tabs, Wrap};

use crate::tui::app::{ActiveModal, AuxTab, ChatItemKind, PaneFocus, TuiApp};

pub fn draw(frame: &mut Frame, app: &TuiApp) {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(frame.area());

    draw_header(frame, root[0], app);

    let show_sidebar = app.effective_show_sidebar(root[1].width);
    let show_aux = app.effective_show_aux(root[1].width);
    match (show_sidebar, show_aux) {
        (true, true) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Percentage(22),
                    Constraint::Percentage(48),
                    Constraint::Percentage(30),
                ])
                .split(root[1]);
            draw_sidebar(frame, cols[0], app);
            draw_center(frame, cols[1], app);
            draw_aux(frame, cols[2], app);
        }
        (true, false) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(24), Constraint::Percentage(76)])
                .split(root[1]);
            draw_sidebar(frame, cols[0], app);
            draw_center(frame, cols[1], app);
        }
        (false, true) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
                .split(root[1]);
            draw_center(frame, cols[0], app);
            draw_aux(frame, cols[1], app);
        }
        (false, false) => {
            draw_center(frame, root[1], app);
        }
    }
    draw_footer(frame, root[2], app);

    draw_modal(frame, app);
}

fn draw_header(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let phase_color = match app.phase {
        Phase::Plan => Color::Cyan,
        Phase::Exec => Color::Green,
        Phase::Recover => Color::Yellow,
        Phase::Done => Color::Blue,
        Phase::Failed => Color::Red,
    };
    let kv_pct = app.stats.kv_cache_hit_ratio * 100.0;
    let prefix_lbl = if app.stats.prefix_invariance_violations == 0 {
        "Prefix:OK"
    } else {
        "Prefix:VIOL"
    };
    let focus_str = app.live_focus.as_deref().unwrap_or("Idle");

    let line = Line::from(vec![
        Span::styled(
            " DUBU KIMCHI ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(" [{}] ", app.mode_label)),
        Span::styled(
            format!(" {} ", app.phase.as_str()),
            Style::default()
                .fg(Color::Black)
                .bg(phase_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(
            " model={} think={} | Focus: {} | KV:{:.0}% | {} ",
            app.active_model,
            app.thinking_effort.as_str(),
            focus_str,
            kv_pct,
            prefix_lbl
        )),
    ]);

    let hdr =
        Paragraph::new(line).block(Block::default().borders(Borders::ALL).title("Orchestrator"));
    frame.render_widget(hdr, area);
}

fn draw_sidebar(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let border_style = pane_border(app.focus_pane == PaneFocus::Sidebar);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(7)])
        .split(area);

    let items: Vec<ListItem> = app
        .sessions
        .iter()
        .enumerate()
        .map(|(idx, s)| {
            let marker = if Some(&s.session_id) == app.active_session_id.as_ref() {
                "*"
            } else if idx == app.selected_session_idx {
                ">"
            } else {
                " "
            };
            let style = if idx == app.selected_session_idx {
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD)
            } else {
                Style::default()
            };
            ListItem::new(format!(
                "{} {} [{}] {}/{} {}",
                marker,
                s.session_id,
                s.phase.as_str(),
                s.steps_done,
                s.steps_total,
                s.goal.chars().take(18).collect::<String>()
            ))
            .style(style)
        })
        .collect();

    let list = List::new(items).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(border_style)
            .title("Sessions (Ctrl+N New)"),
    );
    frame.render_widget(list, chunks[0]);

    let branch = app.status.as_ref().map_or("-", |s| s.git_branch.as_str());
    let info_text = vec![
        Line::from(format!("Branch : {branch}")),
        Line::from(format!(
            "Think  : {} (Ctrl+E)",
            app.thinking_effort.as_str()
        )),
        Line::from(format!("Mode   : {:?} (Ctrl+P)", app.permission_mode)),
        Line::from(format!(
            "ThinkUI: {} (Ctrl+T)",
            if app.show_thinking { "shown" } else { "hidden" }
        )),
        Line::from(format!("Pending: {}", app.pending_interactions.len())),
    ];
    let info =
        Paragraph::new(info_text).block(Block::default().borders(Borders::ALL).title("Workspace"));
    frame.render_widget(info, chunks[1]);
}

fn draw_center(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(4)])
        .split(area);

    let mut lines: Vec<Line> = Vec::new();
    for item in &app.chat {
        if matches!(item.kind, ChatItemKind::Thinking) && !app.show_thinking {
            continue;
        }
        let (hdr_style, body_style) = match item.kind {
            ChatItemKind::User => (
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
                Style::default(),
            ),
            ChatItemKind::Thinking => (
                Style::default()
                    .fg(Color::DarkGray)
                    .add_modifier(Modifier::ITALIC),
                Style::default().fg(Color::DarkGray),
            ),
            ChatItemKind::Assistant => (
                Style::default()
                    .fg(Color::Green)
                    .add_modifier(Modifier::BOLD),
                Style::default(),
            ),
            ChatItemKind::ToolCall => (
                Style::default().fg(Color::Yellow),
                Style::default().fg(Color::Gray),
            ),
            ChatItemKind::ToolResult { is_error } => (
                Style::default().fg(if is_error { Color::Red } else { Color::Green }),
                Style::default(),
            ),
            ChatItemKind::PhaseDivider => (
                Style::default()
                    .fg(Color::Magenta)
                    .add_modifier(Modifier::BOLD),
                Style::default().fg(Color::Magenta),
            ),
            ChatItemKind::System => (
                Style::default()
                    .fg(Color::LightYellow)
                    .add_modifier(Modifier::BOLD),
                Style::default().fg(Color::LightYellow),
            ),
        };
        lines.push(Line::from(Span::styled(
            format!("[{}]", item.header),
            hdr_style,
        )));
        for bl in item.body.lines() {
            lines.push(Line::from(Span::styled(format!("  {bl}"), body_style)));
        }
        lines.push(Line::from(""));
    }

    let chat_height = chunks[0].height.saturating_sub(2) as usize;
    let total_lines = lines.len();
    let scroll = if app.auto_scroll {
        total_lines.saturating_sub(chat_height) as u16
    } else {
        app.chat_scroll
    };

    let chat = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(pane_border(app.focus_pane == PaneFocus::Chat))
                .title("Chat Canvas (PgUp/PgDn)"),
        );
    frame.render_widget(chat, chunks[0]);

    let comp_text = if app.focus_pane == PaneFocus::Composer {
        let byte_idx = app.composer_cursor_byte();
        format!(
            "{}▏{}",
            &app.composer[..byte_idx],
            &app.composer[byte_idx..]
        )
    } else {
        app.composer.clone()
    };
    let comp = Paragraph::new(comp_text).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(pane_border(app.focus_pane == PaneFocus::Composer))
            .title("Prompt (Enter send | Tab pane | Ctrl+B sessions | Ctrl+I inspector)"),
    );
    frame.render_widget(comp, chunks[1]);
}

fn draw_aux(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let tab_titles = [
        AuxTab::Plan.label(),
        AuxTab::Activity.label(),
        AuxTab::Stats.label(),
    ];
    let selected_idx = app.aux_tab.index();
    let tabs = Tabs::new(tab_titles)
        .select(selected_idx)
        .highlight_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(pane_border(app.focus_pane == PaneFocus::Aux))
                .title("Inspector (Alt+1..3 / [ ])"),
        );
    frame.render_widget(tabs, chunks[0]);

    let mut content: Vec<Line> = Vec::new();
    match app.aux_tab {
        AuxTab::Plan => {
            content.push(Line::from(Span::styled(
                "Steps",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            if app.steps.is_empty() {
                content.push(Line::from("  No steps yet."));
            } else {
                for (i, s) in app.steps.iter().enumerate() {
                    content.push(Line::from(format!(
                        "  [{}] {}. {}",
                        s.checkbox(),
                        i + 1,
                        s.title
                    )));
                }
            }
            content.push(Line::from(""));
            content.push(Line::from(Span::styled(
                "Artifacts",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            if app.artifacts.is_empty() {
                content.push(Line::from("  No artifacts yet."));
            } else {
                for (i, a) in app.artifacts.iter().enumerate() {
                    let mark = if i == app.selected_artifact_idx {
                        ">"
                    } else {
                        " "
                    };
                    content.push(Line::from(format!(
                        " {mark} {} ({})",
                        a.name, a.metadata.summary
                    )));
                }
            }
            if !app.artifact_preview.is_empty() {
                content.push(Line::from("---"));
                for l in app.artifact_preview.lines().take(20) {
                    content.push(Line::from(l.to_owned()));
                }
            }
        }
        AuxTab::Activity => {
            content.push(Line::from(Span::styled(
                "Tasks (k to kill)",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            if app.tasks.is_empty() {
                content.push(Line::from("  No background tasks."));
            } else {
                for (i, t) in app.tasks.iter().enumerate() {
                    let mark = if i == app.selected_task_idx { ">" } else { " " };
                    content.push(Line::from(format!(
                        " {mark} {} [{:?}] {}",
                        t.task_id, t.state, t.summary
                    )));
                }
            }
            content.push(Line::from(""));
            content.push(Line::from(Span::styled(
                "Subagents & Swarm",
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            for s in &app.subagents {
                content.push(Line::from(format!(
                    "  {} | {} ({}) [{:?}]",
                    s.conversation_id, s.role, s.type_name, s.state
                )));
            }
            for b in app.board.iter().rev().take(10).rev() {
                content.push(Line::from(format!("  [{}] {}", b.sender, b.text)));
            }
            if app.subagents.is_empty() && app.board.is_empty() {
                content.push(Line::from("  No subagents or /swarm messages."));
            }
        }
        AuxTab::Stats => {
            content.push(Line::from(format!("Turns           : {}", app.stats.turns)));
            content.push(Line::from(format!(
                "Phase Switches  : {}",
                app.stats.phase_transitions
            )));
            content.push(Line::from(format!(
                "Recoveries      : {}",
                app.stats.recoveries
            )));
            content.push(Line::from(format!(
                "Prompt Tokens   : {}",
                app.stats.total_prompt_tokens
            )));
            content.push(Line::from(format!(
                "Cached Tokens   : {}",
                app.stats.total_cached_tokens
            )));
            content.push(Line::from(format!(
                "KV Hit Ratio    : {:.1}%",
                app.stats.kv_cache_hit_ratio * 100.0
            )));
            content.push(Line::from(format!(
                "Prefix Viols    : {}",
                app.stats.prefix_invariance_violations
            )));
            content.push(Line::from(format!(
                "Edit Rejections : {}/{}",
                app.stats.edit_rejections, app.stats.edit_attempts
            )));
            content.push(Line::from(format!(
                "Egress Blocked  : {}",
                app.stats.egress_blocked
            )));
        }
    }

    let body = Paragraph::new(content)
        .wrap(Wrap { trim: false })
        .block(Block::default().borders(Borders::ALL));
    frame.render_widget(body, chunks[1]);
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let text = format!(
        "Ctrl+H:Help | Tab:Pane | Ctrl+B:Sessions | Ctrl+I:Inspector | Alt+1..3:Tab | Ctrl+N:New | Ctrl+T:Think | Ctrl+E:Effort | Ctrl+Q:Quit | Pending:{}",
        app.pending_interactions.len()
    );
    let p = Paragraph::new(text).style(Style::default().fg(Color::DarkGray));
    frame.render_widget(p, area);
}

fn draw_modal(frame: &mut Frame, app: &TuiApp) {
    match &app.active_modal {
        ActiveModal::None => {}
        ActiveModal::Help => {
            let area = centered_rect(65, 58, frame.area());
            frame.render_widget(Clear, area);
            let text = "Keybindings:\n\
                        Tab          : Cycle focus across visible panes\n\
                        Ctrl+B / I   : Toggle Sessions sidebar / Inspector pane\n\
                        Alt+1..3     : Switch Inspector tab (Plan, Activity, Stats)\n\
                        [ / ]        : Cycle Inspector tab (outside Prompt)\n\
                        Ctrl+N       : Start a fresh session\n\
                        Ctrl+T       : Toggle <think> reasoning display\n\
                        Ctrl+E / P   : Cycle thinking effort / permission mode\n\
                        PgUp/PgDn    : Scroll chat (or mouse wheel)\n\
                        /new /status /mode /thinking /compact /research /stop\n\
                        Ctrl+H / ?   : Help  |  Ctrl+Q/C : Quit\n\n\
                        Press Esc or Enter to close.";
            let p = Paragraph::new(text)
                .block(Block::default().borders(Borders::ALL).title("Help"))
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
        ActiveModal::Approval(info) => {
            let area = centered_rect(65, 45, frame.area());
            frame.render_widget(Clear, area);
            let msg = if let InteractionKind::Approval(req) = &info.request {
                format!(
                    "Tool   : {}\nTier   : {:?}\nCommand: {}\nReasons: {}\n\nPress [Y] to Allow or [N]/Esc to Deny.",
                    req.tool_name,
                    req.tier,
                    req.summary,
                    req.reasons.join("; ")
                )
            } else {
                String::new()
            };
            let p = Paragraph::new(msg)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Red))
                        .title("Approval Required"),
                )
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
        ActiveModal::Question {
            info,
            question_idx,
            option_idx,
            custom_input,
            ..
        } => {
            let area = centered_rect(65, 55, frame.area());
            frame.render_widget(Clear, area);
            let mut lines = Vec::new();
            if let InteractionKind::Questions { questions } = &info.request
                && let Some(q) = questions.get(*question_idx)
            {
                lines.push(Line::from(format!(
                    "Question {}/{}: {}",
                    question_idx + 1,
                    questions.len(),
                    q.question
                )));
                lines.push(Line::from(""));
                for (i, opt) in q.options.iter().enumerate() {
                    let mark = if i == *option_idx { ">" } else { " " };
                    lines.push(Line::from(format!(" {mark} {}. {opt}", i + 1)));
                }
                lines.push(Line::from(""));
                lines.push(Line::from(format!("Custom text: {custom_input}")));
                lines.push(Line::from(
                    "Up/Down to select, type for custom, Enter to submit.",
                ));
            }
            let p = Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Cyan))
                        .title("Agent Question"),
                )
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
        ActiveModal::ArtifactReview {
            info,
            feedback_input,
        } => {
            let area = centered_rect(65, 45, frame.area());
            frame.render_widget(Clear, area);
            let msg = if let InteractionKind::ArtifactReview { path, metadata } = &info.request {
                format!(
                    "Artifact: {}\nSummary : {}\n\nFeedback (empty to Proceed): {}\nPress Enter to submit or Esc to Proceed.",
                    path.display(),
                    metadata.summary,
                    feedback_input
                )
            } else {
                String::new()
            };
            let p = Paragraph::new(msg)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Yellow))
                        .title("Artifact Feedback"),
                )
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
    }
}

fn pane_border(focused: bool) -> Style {
    if focused {
        Style::default().fg(Color::Cyan)
    } else {
        Style::default().fg(Color::DarkGray)
    }
}

fn centered_rect(percent_x: u16, percent_y: u16, r: Rect) -> Rect {
    let vert = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Percentage((100 - percent_y) / 2),
            Constraint::Percentage(percent_y),
            Constraint::Percentage((100 - percent_y) / 2),
        ])
        .split(r);
    Layout::default()
        .direction(Direction::Horizontal)
        .constraints([
            Constraint::Percentage((100 - percent_x) / 2),
            Constraint::Percentage(percent_x),
            Constraint::Percentage((100 - percent_x) / 2),
        ])
        .split(vert[1])[1]
}
