use dubu_kimchi_core::runtime::interaction::InteractionKind;
use dubu_kimchi_core::types::{Phase, RiskTier};
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Tabs, Wrap};

use crate::tui::app::{ActiveModal, AuxTab, ChatItemKind, CompletionKind, PaneFocus, TuiApp};

pub struct TuiLayout {
    pub header: Rect,
    pub sidebar: Option<Rect>,
    pub chat: Rect,
    pub composer: Rect,
    pub aux: Option<Rect>,
    pub footer: Rect,
}

#[must_use]
pub fn compute_layout(area: Rect, app: &TuiApp) -> TuiLayout {
    let root = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(3),
            Constraint::Min(10),
            Constraint::Length(2),
        ])
        .split(area);

    let show_sidebar = app.effective_show_sidebar(root[1].width);
    let show_aux = app.effective_show_aux(root[1].width);

    let (sidebar, center, aux) = match (show_sidebar, show_aux) {
        (true, true) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([
                    Constraint::Percentage(22),
                    Constraint::Percentage(48),
                    Constraint::Percentage(30),
                ])
                .split(root[1]);
            (Some(cols[0]), cols[1], Some(cols[2]))
        }
        (true, false) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(24), Constraint::Percentage(76)])
                .split(root[1]);
            (Some(cols[0]), cols[1], None)
        }
        (false, true) => {
            let cols = Layout::default()
                .direction(Direction::Horizontal)
                .constraints([Constraint::Percentage(68), Constraint::Percentage(32)])
                .split(root[1]);
            (None, cols[0], Some(cols[1]))
        }
        (false, false) => (None, root[1], None),
    };

    let desired_comp = app.composer_box_height(center.width);
    let max_comp = center.height.saturating_sub(4).max(3);
    let comp_h = desired_comp.min(max_comp);
    let center_rows = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(4), Constraint::Length(comp_h)])
        .split(center);

    TuiLayout {
        header: root[0],
        sidebar,
        chat: center_rows[0],
        composer: center_rows[1],
        aux,
        footer: root[2],
    }
}

#[must_use]
pub fn chat_inner_size(app: &TuiApp) -> (u16, u16) {
    let layout = compute_layout(Rect::new(0, 0, app.last_width, app.last_height), app);
    (
        layout.chat.width.saturating_sub(2),
        layout.chat.height.saturating_sub(2),
    )
}

#[must_use]
pub fn estimate_wrapped_lines(lines: &[Line<'_>], width: u16) -> usize {
    if width == 0 {
        return lines.len();
    }
    let w = width as usize;
    let mut total = 0usize;
    for line in lines {
        let len: usize = line.spans.iter().map(|s| s.content.chars().count()).sum();
        if len == 0 {
            total += 1;
            continue;
        }
        total += len.div_ceil(w);
    }
    total
}

#[must_use]
pub fn build_chat_lines(app: &TuiApp) -> Vec<Line<'static>> {
    let mut lines: Vec<Line<'static>> = Vec::new();
    for (idx, item) in app.chat.iter().enumerate() {
        if matches!(item.kind, ChatItemKind::Thinking) && !app.show_thinking {
            continue;
        }
        let is_selected =
            app.focus_pane == PaneFocus::Chat && app.selected_chat_idx == Some(idx);
        let (mut hdr_style, body_style) = match item.kind {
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
            ChatItemKind::Diff => (
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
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
        if is_selected {
            hdr_style = hdr_style.add_modifier(Modifier::REVERSED);
        }

        if item.is_collapsible() {
            let arrow = if item.collapsed { "▸" } else { "▾" };
            if item.collapsed {
                let summary = match &item.kind {
                    ChatItemKind::Diff => {
                        let (added, removed) = count_diff_stats(&item.body);
                        format!("+{added} -{removed}")
                    }
                    _ => {
                        let line_count = item.body.lines().count();
                        let first = item.body.lines().next().unwrap_or("").trim();
                        let preview = truncate_chars(first, 64);
                        if line_count > 1 {
                            format!("{preview} ({line_count} lines)")
                        } else {
                            preview
                        }
                    }
                };
                lines.push(Line::from(vec![
                    Span::styled(format!("[{arrow} {}]", item.header), hdr_style),
                    Span::styled(format!(" {summary}"), Style::default().fg(Color::DarkGray)),
                ]));
            } else {
                lines.push(Line::from(Span::styled(
                    format!("[{arrow} {}]", item.header),
                    hdr_style,
                )));
                match &item.kind {
                    ChatItemKind::ToolCall => {
                        let formatted = pretty_json_or_raw(&item.body);
                        for bl in formatted.lines() {
                            lines.push(Line::from(Span::styled(format!("  {bl}"), body_style)));
                        }
                    }
                    ChatItemKind::Diff => {
                        for bl in item.body.lines() {
                            lines.push(Line::from(Span::styled(
                                format!("  {bl}"),
                                diff_line_style(bl),
                            )));
                        }
                    }
                    _ => {
                        for bl in item.body.lines() {
                            lines.push(Line::from(Span::styled(format!("  {bl}"), body_style)));
                        }
                    }
                }
            }
        } else {
            lines.push(Line::from(Span::styled(
                format!("[{}]", item.header),
                hdr_style,
            )));
            for bl in item.body.lines() {
                lines.push(Line::from(Span::styled(format!("  {bl}"), body_style)));
            }
        }
        lines.push(Line::from(""));
    }
    lines
}

pub fn draw(frame: &mut Frame, app: &TuiApp) {
    let layout = compute_layout(frame.area(), app);
    draw_header(frame, layout.header, app);
    if let Some(sb) = layout.sidebar {
        draw_sidebar(frame, sb, app);
    }
    draw_chat(frame, layout.chat, app);
    draw_composer(frame, layout.composer, app);
    if let Some(ax) = layout.aux {
        draw_aux(frame, ax, app);
    }
    draw_footer(frame, layout.footer, app);
    draw_completion_popup(frame, layout.composer, app);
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
    let ctx_str = app
        .context_fill_percent()
        .map_or_else(|| "-".to_owned(), |p| format!("{p:.0}%"));
    let total_tok = app.stats.total_prompt_tokens + app.stats.total_completion_tokens;
    let prefix_lbl = if app.stats.prefix_invariance_violations == 0 {
        "Prefix:OK"
    } else {
        "Prefix:VIOL"
    };
    let focus_str = app.live_focus.as_deref().unwrap_or("Idle");

    let mut spans = vec![
        Span::styled(
            " DUBU KIMCHI ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(format!(" [{}] ", app.mode_label)),
    ];
    if app.mode_label.starts_with("REMOTE") {
        let (lbl, color) = if app.connected {
            (" Connected ", Color::Green)
        } else {
            (" Reconnecting ", Color::Red)
        };
        spans.push(Span::styled(
            lbl,
            Style::default()
                .fg(Color::Black)
                .bg(color)
                .add_modifier(Modifier::BOLD),
        ));
        spans.push(Span::raw(" "));
    }
    spans.push(Span::styled(
        format!(" {} ", app.phase.as_str()),
        Style::default()
            .fg(Color::Black)
            .bg(phase_color)
            .add_modifier(Modifier::BOLD),
    ));
    if app.plan_only {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            " PLAN-ONLY ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::LightCyan)
                .add_modifier(Modifier::BOLD),
        ));
    }
    if app.is_running {
        spans.push(Span::raw(" "));
        spans.push(Span::styled(
            " RUN ",
            Style::default()
                .fg(Color::Black)
                .bg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }
    spans.push(Span::raw(format!(
        " model={} think={} | Focus: {} | KV:{:.0}% Ctx:{} Tok:{} ${:.4} | {} ",
        app.active_model,
        app.thinking_effort.as_str(),
        focus_str,
        kv_pct,
        ctx_str,
        format_tokens(total_tok),
        app.stats.total_estimated_usd,
        prefix_lbl
    )));

    let hdr = Paragraph::new(Line::from(spans))
        .block(Block::default().borders(Borders::ALL).title("Orchestrator"));
    frame.render_widget(hdr, area);
}

fn draw_sidebar(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let border_style = pane_border(app.focus_pane == PaneFocus::Sidebar);
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Min(6), Constraint::Length(8)])
        .split(area);

    let items: Vec<ListItem> = app
        .sessions
        .iter()
        .map(|s| {
            let marker = if Some(&s.session_id) == app.active_session_id.as_ref() {
                "*"
            } else {
                " "
            };
            let run_tag = if app.active_sessions.iter().any(|id| id == &s.session_id) {
                " RUN"
            } else {
                ""
            };
            let line1 = Line::from(Span::styled(
                format!(
                    "{marker} {} [{}] {}/{}{run_tag}",
                    s.session_id,
                    s.phase.as_str(),
                    s.steps_done,
                    s.steps_total
                ),
                Style::default().add_modifier(Modifier::BOLD),
            ));
            let line2 = Line::from(Span::styled(
                format!("  {}", s.goal),
                Style::default().fg(Color::Gray),
            ));
            ListItem::new(vec![line1, line2])
        })
        .collect();

    let list = List::new(items)
        .highlight_style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .highlight_symbol("> ")
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(border_style)
                .title("Sessions (Ctrl+N New)"),
        );
    let mut state = ListState::default();
    if !app.sessions.is_empty() {
        state.select(Some(app.selected_session_idx.min(app.sessions.len() - 1)));
    }
    frame.render_stateful_widget(list, chunks[0], &mut state);

    let branch = app.status.as_ref().map_or("-", |s| s.git_branch.as_str());
    let ctx = app
        .context_fill_percent()
        .map_or_else(|| "-".to_owned(), |p| format!("{p:.0}%"));
    let info_text = vec![
        Line::from(format!("Branch : {branch}")),
        Line::from(format!(
            "Think  : {} (Alt+E)",
            app.thinking_effort.as_str()
        )),
        Line::from(format!("Mode   : {:?} (Ctrl+P)", app.permission_mode)),
        Line::from(format!(
            "Plan   : {}",
            if app.plan_only { "plan-only" } else { "full" }
        )),
        Line::from(format!("CtxFill: {ctx}")),
        Line::from(format!("Pending: {}", app.pending_interactions.len())),
    ];
    let info =
        Paragraph::new(info_text).block(Block::default().borders(Borders::ALL).title("Workspace"));
    frame.render_widget(info, chunks[1]);
}

fn draw_chat(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let lines = build_chat_lines(app);
    let inner_w = area.width.saturating_sub(2);
    let inner_h = area.height.saturating_sub(2) as usize;
    let total_wrapped = estimate_wrapped_lines(&lines, inner_w);
    let max_scroll = total_wrapped.saturating_sub(inner_h).min(u16::MAX as usize) as u16;
    let scroll = if app.auto_scroll {
        max_scroll
    } else {
        app.chat_scroll.min(max_scroll)
    };
    let title = if app.focus_pane == PaneFocus::Chat {
        "Chat Canvas (j/k:select Enter/Space:toggle Up/Down:scroll)"
    } else {
        "Chat Canvas (PgUp/PgDn | Tab:focus)"
    };

    let chat = Paragraph::new(lines)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(pane_border(app.focus_pane == PaneFocus::Chat))
                .title(title),
        );
    frame.render_widget(chat, area);
}

fn draw_composer(frame: &mut Frame, area: Rect, app: &TuiApp) {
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
    let title = if app.is_running {
        "Prompt (Enter:send | Alt+Enter:newline | Esc:stop | Ctrl+K:palette)"
    } else {
        "Prompt (Enter:send | Alt+Enter:newline | / cmd | @ file | Ctrl+K:palette)"
    };
    let comp = Paragraph::new(comp_text).wrap(Wrap { trim: false }).block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(pane_border(app.focus_pane == PaneFocus::Composer))
            .title(title),
    );
    frame.render_widget(comp, area);
}

fn draw_completion_popup(frame: &mut Frame, composer_area: Rect, app: &TuiApp) {
    let items = app.completion_items();
    if items.is_empty() {
        return;
    }
    let height = (items.len() as u16 + 2).min(composer_area.y.max(3));
    if height < 3 {
        return;
    }
    let popup_area = Rect {
        x: composer_area.x,
        y: composer_area.y.saturating_sub(height),
        width: composer_area.width.min(frame.area().width.saturating_sub(composer_area.x)),
        height,
    };
    frame.render_widget(Clear, popup_area);
    let title = match items[0].kind {
        CompletionKind::Command => "Commands (Tab:accept Esc:hide)",
        CompletionKind::File => "Files (Tab:accept Esc:hide)",
    };
    let list_items: Vec<ListItem> = items
        .iter()
        .map(|c| {
            let line = if c.description.is_empty() {
                Line::from(c.display.clone())
            } else {
                Line::from(vec![
                    Span::styled(
                        format!("{:<24} ", c.display),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(c.description.clone(), Style::default().fg(Color::Gray)),
                ])
            };
            ListItem::new(line)
        })
        .collect();
    let list = List::new(list_items)
        .highlight_style(
            Style::default()
                .fg(Color::Black)
                .bg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title(title),
        );
    let mut state = ListState::default();
    state.select(Some(app.completion_idx.min(items.len() - 1)));
    frame.render_stateful_widget(list, popup_area, &mut state);
}

fn draw_aux(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(6)])
        .split(area);

    let tab_titles: Vec<&str> = AuxTab::ALL.iter().map(|t| t.label()).collect();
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
                .title("Inspector (Alt+1..4 / [ ])"),
        );
    frame.render_widget(tabs, chunks[0]);

    let mut content: Vec<Line<'static>> = Vec::new();
    let mut scroll = 0u16;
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
                "Artifacts (Enter:load J/K:scroll)",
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
                for l in app
                    .artifact_preview
                    .lines()
                    .skip(app.artifact_preview_scroll as usize)
                {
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
            let ctx = app
                .context_fill_percent()
                .map_or_else(|| "-".to_owned(), |p| format!("{p:.1}%"));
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
                "Model Swaps     : {} ({} ms)",
                app.stats.model_swaps, app.stats.total_swap_ms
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
                "Output Tokens   : {}",
                app.stats.total_completion_tokens
            )));
            content.push(Line::from(format!(
                "KV Hit Ratio    : {:.1}%",
                app.stats.kv_cache_hit_ratio * 100.0
            )));
            content.push(Line::from(format!(
                "Context Fill    : {}/{} ({ctx})",
                app.estimated_context_tokens, app.target_context_tokens
            )));
            content.push(Line::from(format!(
                "Estimated USD   : ${:.4}",
                app.stats.total_estimated_usd
            )));
            content.push(Line::from(format!(
                "Compactions     : {}",
                app.stats.compactions
            )));
            content.push(Line::from(format!(
                "Prefix Viols    : {}/{}",
                app.stats.prefix_invariance_violations, app.stats.prefix_invariance_checks
            )));
            content.push(Line::from(format!(
                "Edit Rejections : {}/{}",
                app.stats.edit_rejections, app.stats.edit_attempts
            )));
            content.push(Line::from(format!(
                "Shell Failures  : {}/{}",
                app.stats.shell_failures, app.stats.shell_runs
            )));
            content.push(Line::from(format!(
                "Images Sent     : {}",
                app.stats.images_sent
            )));
            content.push(Line::from(format!(
                "Egress Blocked  : {}",
                app.stats.egress_blocked
            )));
        }
        AuxTab::Diff => {
            scroll = app.diff_scroll;
            let mode = if app.diff_staged { "staged" } else { "unstaged" };
            content.push(Line::from(Span::styled(
                format!("Diff ({mode}) — s:toggle r:refresh Up/Down:scroll"),
                Style::default()
                    .fg(Color::Cyan)
                    .add_modifier(Modifier::BOLD),
            )));
            let files = if app.diff_files.is_empty() {
                &app.dirty_files
            } else {
                &app.diff_files
            };
            if !files.is_empty() {
                for f in files.iter().take(12) {
                    content.push(Line::from(Span::styled(
                        format!("  {f}"),
                        Style::default().fg(Color::Yellow),
                    )));
                }
                content.push(Line::from("---"));
            }
            if !app.diff_text.trim().is_empty() {
                for l in app.diff_text.lines() {
                    content.push(Line::from(Span::styled(l.to_owned(), diff_line_style(l))));
                }
            } else if !app.diffs.is_empty() {
                for entry in &app.diffs {
                    content.push(Line::from(Span::styled(
                        format!("=== {} ({}) ===", entry.path, entry.strategy),
                        Style::default()
                            .fg(Color::Yellow)
                            .add_modifier(Modifier::BOLD),
                    )));
                    for l in entry.diff.lines() {
                        content.push(Line::from(Span::styled(l.to_owned(), diff_line_style(l))));
                    }
                }
            } else {
                content.push(Line::from("  No diffs yet. Run /diff or press r."));
            }
        }
    }

    let body = Paragraph::new(content)
        .wrap(Wrap { trim: false })
        .scroll((scroll, 0))
        .block(Block::default().borders(Borders::ALL));
    frame.render_widget(body, chunks[1]);
}

fn draw_footer(frame: &mut Frame, area: Rect, app: &TuiApp) {
    let text = format!(
        "F1:Help | Ctrl+K:Palette | Tab:Pane | Ctrl+B:Sessions | Ctrl+I:Inspector | Alt+1..4:Tab | Ctrl+N:New | Ctrl+T:Think | Alt+E:Effort | Esc:Stop | Ctrl+Q:Quit | Pending:{}",
        app.pending_interactions.len()
    );
    let p = Paragraph::new(text).style(Style::default().fg(Color::DarkGray));
    frame.render_widget(p, area);
}

fn draw_modal(frame: &mut Frame, app: &TuiApp) {
    match &app.active_modal {
        ActiveModal::None => {}
        ActiveModal::Help => {
            let area = centered_rect(72, 66, frame.area());
            frame.render_widget(Clear, area);
            let text = "Keybindings:\n\
                        Tab / Shift+Tab : Cycle focus across visible panes (Tab accepts / & @ popup)\n\
                        Ctrl+K          : Fuzzy command palette\n\
                        Ctrl+B / I      : Toggle Sessions sidebar / Inspector pane\n\
                        Alt+1..4        : Switch Inspector tab (Plan, Activity, Stats, Diff)\n\
                        [ / ]           : Cycle Inspector tab (outside Prompt)\n\
                        Ctrl+N          : Start a fresh session\n\
                        Ctrl+T          : Toggle <think> reasoning display\n\
                        Alt+E / Ctrl+P  : Cycle thinking effort / permission mode\n\
                        Ctrl+A/E/W/U    : Composer line start/end, delete word, kill line\n\
                        Alt/Shift+Enter : Insert newline in Prompt  |  Up/Down: History\n\
                        j/k Enter/Space : Select & toggle tool/diff blocks in Chat\n\
                        PgUp/PgDn       : Scroll chat (or mouse wheel)\n\
                        Esc             : Dismiss popup or cancel active run\n\
                        Commands        : /plan /exec /stop /undo /redo /fork /diff /export\n\
                                          /sessions /resume /steps /artifacts /tasks /subagents\n\
                                          /trace /commands /compact /thinking /mode /research\n\
                        F1 / ?          : Help  |  Ctrl+Q/C : Quit\n\n\
                        Press Esc, Enter, or F1 to close.";
            let p = Paragraph::new(text)
                .block(Block::default().borders(Borders::ALL).title("Help"))
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
        ActiveModal::CommandPalette {
            query,
            selected_idx,
        } => {
            let area = centered_rect(68, 60, frame.area());
            frame.render_widget(Clear, area);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([Constraint::Length(3), Constraint::Min(4)])
                .split(area);
            let input = Paragraph::new(format!("> {query}▏")).block(
                Block::default()
                    .borders(Borders::ALL)
                    .border_style(Style::default().fg(Color::Cyan))
                    .title("Command Palette (Enter:run Esc:close)"),
            );
            frame.render_widget(input, chunks[0]);
            let items = app.palette_items(query);
            let list_items: Vec<ListItem> = items
                .iter()
                .map(|it| {
                    ListItem::new(Line::from(vec![
                        Span::styled(
                            format!("{:<26} ", it.label),
                            Style::default().add_modifier(Modifier::BOLD),
                        ),
                        Span::styled(it.description.clone(), Style::default().fg(Color::Gray)),
                    ]))
                })
                .collect();
            let list = List::new(list_items)
                .highlight_style(
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                )
                .block(Block::default().borders(Borders::ALL));
            let mut state = ListState::default();
            if !items.is_empty() {
                state.select(Some((*selected_idx).min(items.len() - 1)));
            }
            frame.render_stateful_widget(list, chunks[1], &mut state);
        }
        ActiveModal::Approval {
            info,
            pattern_input,
            editing_pattern,
        } => {
            let area = centered_rect(70, 50, frame.area());
            frame.render_widget(Clear, area);
            let mut lines = Vec::new();
            let border_color = if let InteractionKind::Approval(req) = &info.request {
                let tier_color = match req.tier {
                    RiskTier::Tier3Privileged => Color::Red,
                    RiskTier::Tier2ScopedWrite => Color::Yellow,
                    RiskTier::Tier1ReadOnly => Color::Green,
                };
                lines.push(Line::from(vec![
                    Span::raw("Tool    : "),
                    Span::styled(
                        req.tool_name.clone(),
                        Style::default().add_modifier(Modifier::BOLD),
                    ),
                ]));
                lines.push(Line::from(vec![
                    Span::raw("Tier    : "),
                    Span::styled(
                        format!("{:?}", req.tier),
                        Style::default()
                            .fg(tier_color)
                            .add_modifier(Modifier::BOLD),
                    ),
                ]));
                lines.push(Line::from(format!("Command : {}", req.summary)));
                lines.push(Line::from(format!("Reasons : {}", req.reasons.join("; "))));
                lines.push(Line::from(""));
                let pat_prefix = if *editing_pattern {
                    "Pattern*: "
                } else {
                    "Pattern : "
                };
                let pat_cursor = if *editing_pattern { "▏" } else { "" };
                lines.push(Line::from(Span::styled(
                    format!("{pat_prefix}{pattern_input}{pat_cursor}"),
                    Style::default().fg(if *editing_pattern {
                        Color::Cyan
                    } else {
                        Color::Gray
                    }),
                )));
                lines.push(Line::from(""));
                if *editing_pattern {
                    lines.push(Line::from(
                        "Type pattern, [Enter] Always allow, [Tab/Esc] Finish editing.",
                    ));
                } else {
                    lines.push(Line::from(
                        "[Y] Once  |  [S] Session  |  [A] Always  |  [E/Tab] Edit pattern  |  [N/Esc] Deny",
                    ));
                }
                tier_color
            } else {
                Color::Red
            };
            let p = Paragraph::new(lines)
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(border_color))
                        .title("Approval Required"),
                )
                .wrap(Wrap { trim: false });
            frame.render_widget(p, area);
        }
        ActiveModal::Question {
            info,
            question_idx,
            option_idx,
            selected_multi,
            custom_mode,
            custom_input,
            ..
        } => {
            let area = centered_rect(68, 58, frame.area());
            frame.render_widget(Clear, area);
            let mut lines = Vec::new();
            if let InteractionKind::Questions { questions } = &info.request
                && let Some(q) = questions.get(*question_idx)
            {
                let mode_tag = if q.is_multi_select {
                    " (multi-select)"
                } else {
                    ""
                };
                lines.push(Line::from(format!(
                    "Question {}/{}{mode_tag}: {}",
                    question_idx + 1,
                    questions.len(),
                    q.question
                )));
                lines.push(Line::from(""));
                for (i, opt) in q.options.iter().enumerate() {
                    let cursor = if !*custom_mode && i == *option_idx {
                        ">"
                    } else {
                        " "
                    };
                    let check = if q.is_multi_select {
                        if selected_multi.contains(&i) {
                            "[x] "
                        } else {
                            "[ ] "
                        }
                    } else {
                        ""
                    };
                    lines.push(Line::from(format!(" {cursor} {check}{}. {opt}", i + 1)));
                }
                lines.push(Line::from(""));
                let custom_lbl = if *custom_mode {
                    format!("Custom (active): {custom_input}▏")
                } else {
                    format!("Custom ([o]/[Tab]): {custom_input}")
                };
                lines.push(Line::from(Span::styled(
                    custom_lbl,
                    Style::default().fg(if *custom_mode {
                        Color::Cyan
                    } else {
                        Color::Gray
                    }),
                )));
                lines.push(Line::from(""));
                if *custom_mode {
                    lines.push(Line::from(
                        "Type custom answer, Enter submit, Tab/Esc return to options.",
                    ));
                } else if q.is_multi_select {
                    lines.push(Line::from(
                        "Up/Down move, Space toggle, o/Tab custom, Enter submit, Esc cancel.",
                    ));
                } else {
                    lines.push(Line::from(
                        "Up/Down move, o/Tab custom, Enter submit, Esc cancel.",
                    ));
                }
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
            preview_scroll,
        } => {
            let area = centered_rect(78, 72, frame.area());
            frame.render_widget(Clear, area);
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(4),
                    Constraint::Min(6),
                    Constraint::Length(4),
                ])
                .split(area);
            if let InteractionKind::ArtifactReview {
                path,
                metadata,
                content_preview,
            } = &info.request
            {
                let header = Paragraph::new(vec![
                    Line::from(format!("Artifact: {}", path.display())),
                    Line::from(format!("Summary : {}", metadata.summary)),
                ])
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Yellow))
                        .title("Artifact Review (Up/Down/PgUp/PgDn to scroll)"),
                );
                frame.render_widget(header, chunks[0]);

                let preview_text = if content_preview.is_empty() {
                    "(No preview available)".to_owned()
                } else {
                    content_preview.clone()
                };
                let preview = Paragraph::new(preview_text)
                    .wrap(Wrap { trim: false })
                    .scroll((*preview_scroll, 0))
                    .block(Block::default().borders(Borders::ALL).title("Preview"));
                frame.render_widget(preview, chunks[1]);

                let fb = Paragraph::new(format!(
                    "Feedback (empty=Proceed): {feedback_input}▏\nEnter submit | Esc cancel review"
                ))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .border_style(Style::default().fg(Color::Yellow)),
                )
                .wrap(Wrap { trim: false });
                frame.render_widget(fb, chunks[2]);
            }
        }
    }
}

fn diff_line_style(line: &str) -> Style {
    if line.starts_with("+++") || line.starts_with("---") || line.starts_with("diff --git") {
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD)
    } else if line.starts_with("@@") {
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD)
    } else if line.starts_with('+') {
        Style::default().fg(Color::Green)
    } else if line.starts_with('-') {
        Style::default().fg(Color::Red)
    } else {
        Style::default().fg(Color::Gray)
    }
}

fn count_diff_stats(diff: &str) -> (usize, usize) {
    let mut added = 0usize;
    let mut removed = 0usize;
    for line in diff.lines() {
        if line.starts_with("+++") || line.starts_with("---") {
            continue;
        }
        if line.starts_with('+') {
            added += 1;
        } else if line.starts_with('-') {
            removed += 1;
        }
    }
    (added, removed)
}

fn pretty_json_or_raw(raw: &str) -> String {
    serde_json::from_str::<serde_json::Value>(raw)
        .and_then(|v| serde_json::to_string_pretty(&v))
        .unwrap_or_else(|_| raw.to_owned())
}

fn truncate_chars(s: &str, max: usize) -> String {
    let mut chars = s.chars();
    let head: String = chars.by_ref().take(max).collect();
    if chars.next().is_some() {
        format!("{head}…")
    } else {
        head
    }
}

fn format_tokens(n: usize) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 1_000 {
        format!("{:.1}k", n as f64 / 1_000.0)
    } else {
        n.to_string()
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
