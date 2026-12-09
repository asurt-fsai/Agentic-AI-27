use ratatui::layout::{Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Paragraph, Wrap};
use ratatui::Frame;

use crate::app::{App, ChatEntry, RoleTier};

const ACCENT_CYAN: Color = Color::Rgb(56, 189, 248);
const ACCENT_RED: Color = Color::Rgb(239, 68, 68);
const ACCENT_AMBER: Color = Color::Rgb(245, 158, 11);
const ACCENT_GREEN: Color = Color::Rgb(34, 197, 94);
const MUTED: Color = Color::Rgb(148, 163, 184);

pub fn draw(frame: &mut Frame, app: &App) {
    let has_warning = app.edition_warning.is_some();
    let mut constraints = vec![Constraint::Length(3)];
    if has_warning {
        constraints.push(Constraint::Length(1));
    }
    constraints.push(Constraint::Min(10));
    constraints.push(Constraint::Length(3));
    constraints.push(Constraint::Length(1));

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(frame.area());

    let mut idx = 0;
    render_header(frame, chunks[idx], app);
    idx += 1;

    if let Some(warning) = &app.edition_warning {
        let banner = Paragraph::new(Line::from(vec![
            Span::styled(
                " EDITION NOTICE ",
                Style::default()
                    .fg(Color::Black)
                    .bg(ACCENT_AMBER)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::raw(" "),
            Span::styled(warning.as_str(), Style::default().fg(ACCENT_AMBER)),
        ]));
        frame.render_widget(banner, chunks[idx]);
        idx += 1;
    }

    render_workspace(frame, chunks[idx], app);
    idx += 1;

    render_input(frame, chunks[idx], app);
    idx += 1;

    render_footer(frame, chunks[idx], app);
}

fn render_header(frame: &mut Frame, area: Rect, app: &App) {
    let role_color = match app.role {
        RoleTier::Public => ACCENT_GREEN,
        RoleTier::TeamInternal => ACCENT_AMBER,
        RoleTier::MaintainerOnly => ACCENT_RED,
    };
    let mode_label = if app.offline { "OFFLINE" } else { "ONLINE" };
    let mode_color = if app.offline { ACCENT_AMBER } else { ACCENT_CYAN };
    let ns_label = app
        .routing
        .as_ref()
        .map(|r| {
            if r.cross_module {
                format!("CROSS-MODULE ({})", r.candidate_namespaces.len())
            } else {
                r.primary_namespace.clone()
            }
        })
        .unwrap_or_else(|| "ns_rules_ops".to_string());

    let line = Line::from(vec![
        Span::styled(
            " ASURT // FS-AI RAG ",
            Style::default()
                .fg(Color::Black)
                .bg(ACCENT_CYAN)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  ROLE: "),
        Span::styled(
            format!(" {} ", app.role.label()),
            Style::default()
                .fg(Color::Black)
                .bg(role_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  MODE: "),
        Span::styled(
            format!(" {mode_label} "),
            Style::default()
                .fg(Color::Black)
                .bg(mode_color)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw("  EGRESS: "),
        Span::styled(app.egress_route.as_str(), Style::default().fg(Color::White)),
        Span::raw("  NS: "),
        Span::styled(ns_label, Style::default().fg(ACCENT_CYAN)),
        Span::raw(format!("  {:.1}ms", app.latency_ms)),
    ]);

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(ACCENT_CYAN))
        .title(" PIT-WALL TELEMETRY ");
    frame.render_widget(Paragraph::new(line).block(block), area);
}

fn render_workspace(frame: &mut Frame, area: Rect, app: &App) {
    let cols = Layout::default()
        .direction(Direction::Horizontal)
        .constraints([Constraint::Percentage(64), Constraint::Percentage(36)])
        .split(area);

    render_chat(frame, cols[0], app);

    let right = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Percentage(62), Constraint::Percentage(38)])
        .split(cols[1]);

    render_citations(frame, right[0], app);
    render_telemetry(frame, right[1], app);
}

fn render_chat(frame: &mut Frame, area: Rect, app: &App) {
    let mut lines: Vec<Line> = Vec::new();
    for entry in &app.history {
        match entry {
            ChatEntry::User { role, text } => {
                lines.push(Line::from(vec![
                    Span::styled(
                        format!("YOU [{}]> ", role.label()),
                        Style::default()
                            .fg(ACCENT_CYAN)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(text.as_str(), Style::default().fg(Color::White)),
                ]));
                lines.push(Line::raw(""));
            }
            ChatEntry::Assistant {
                text,
                refused,
                namespace,
                egress_route,
                latency_ms,
                escalation_target,
            } => {
                let badge = if *refused {
                    Span::styled(
                        " REFUSED ",
                        Style::default()
                            .fg(Color::Black)
                            .bg(ACCENT_RED)
                            .add_modifier(Modifier::BOLD),
                    )
                } else {
                    Span::styled(
                        " CITED ",
                        Style::default()
                            .fg(Color::Black)
                            .bg(ACCENT_GREEN)
                            .add_modifier(Modifier::BOLD),
                    )
                };
                lines.push(Line::from(vec![
                    badge,
                    Span::styled(
                        format!(" [{namespace} | egress={egress_route} | {latency_ms:.1}ms]"),
                        Style::default().fg(MUTED),
                    ),
                ]));
                for body_line in text.lines() {
                    let style = if *refused {
                        Style::default().fg(ACCENT_AMBER)
                    } else {
                        Style::default().fg(Color::White)
                    };
                    lines.push(Line::styled(body_line.to_string(), style));
                }
                if *refused && !escalation_target.is_empty() {
                    lines.push(Line::styled(
                        format!("Escalate to: {escalation_target}"),
                        Style::default().fg(ACCENT_CYAN),
                    ));
                }
                lines.push(Line::raw(""));
            }
            ChatEntry::System(msg) => {
                lines.push(Line::styled(msg.as_str(), Style::default().fg(MUTED)));
                lines.push(Line::raw(""));
            }
        }
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(MUTED))
        .title(" CONVERSATION & GROUNDED ANSWERS ");
    let paragraph = Paragraph::new(lines)
        .block(block)
        .wrap(Wrap { trim: false })
        .scroll((app.scroll, 0));
    frame.render_widget(paragraph, area);
}

fn render_citations(frame: &mut Frame, area: Rect, app: &App) {
    let mut lines: Vec<Line> = Vec::new();
    if app.citations.is_empty() {
        lines.push(Line::styled(
            "No active citations yet.",
            Style::default().fg(MUTED),
        ));
    } else {
        for (idx, cit) in app.citations.iter().enumerate() {
            let clause = if cit.clause_id.is_empty() {
                String::new()
            } else {
                format!(" ({})", cit.clause_id)
            };
            lines.push(Line::from(vec![
                Span::styled(
                    format!("[{}] ", idx + 1),
                    Style::default()
                        .fg(ACCENT_GREEN)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!("{}{}", cit.source_id, clause),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ),
            ]));
            lines.push(Line::styled(
                format!("    {} | {} | {}", cit.file_path, cit.edition, cit.updated_at),
                Style::default().fg(MUTED),
            ));
            let preview: String = cit.quoted_span.chars().take(96).collect();
            lines.push(Line::styled(
                format!("    \"{preview}\""),
                Style::default().fg(ACCENT_CYAN),
            ));
            lines.push(Line::raw(""));
        }
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(ACCENT_GREEN))
        .title(" CITATIONS & VERIFIED SPANS ");
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_telemetry(frame: &mut Frame, area: Rect, app: &App) {
    let mut lines: Vec<Line> = Vec::new();
    if let Some(routing) = &app.routing {
        lines.push(Line::from(vec![
            Span::styled("Primary: ", Style::default().fg(MUTED)),
            Span::styled(
                routing.primary_namespace.as_str(),
                Style::default().fg(ACCENT_CYAN),
            ),
        ]));
        lines.push(Line::from(vec![
            Span::styled("Candidates: ", Style::default().fg(MUTED)),
            Span::raw(routing.candidate_namespaces.join(", ")),
        ]));
        lines.push(Line::from(vec![
            Span::styled("Cross-Module: ", Style::default().fg(MUTED)),
            Span::raw(if routing.cross_module { "YES" } else { "NO" }),
            Span::styled("  Conf: ", Style::default().fg(MUTED)),
            Span::raw(format!("{:.2}", routing.confidence)),
        ]));
        lines.push(Line::from(vec![
            Span::styled("Allowed ACLs: ", Style::default().fg(MUTED)),
            Span::raw(routing.allowed_acls.join(", ")),
        ]));
    } else {
        lines.push(Line::styled(
            "Awaiting first query...",
            Style::default().fg(MUTED),
        ));
    }
    if let Some(refusal) = &app.refusal {
        lines.push(Line::from(vec![
            Span::styled("Guard: ", Style::default().fg(MUTED)),
            Span::styled(
                refusal.reason.as_str(),
                Style::default().fg(if refusal.should_refuse {
                    ACCENT_AMBER
                } else {
                    ACCENT_GREEN
                }),
            ),
        ]));
    }

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(MUTED))
        .title(" ROUTING & ACCESS GUARD ");
    frame.render_widget(
        Paragraph::new(lines)
            .block(block)
            .wrap(Wrap { trim: false }),
        area,
    );
}

fn render_input(frame: &mut Frame, area: Rect, app: &App) {
    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(ACCENT_CYAN))
        .title(" ASK FS-AI ASSISTANT (Enter to send) ");
    let input = Paragraph::new(format!("> {}", app.input)).block(block);
    frame.render_widget(input, area);
}

fn render_footer(frame: &mut Frame, area: Rect, app: &App) {
    let line = Line::from(vec![
        Span::styled(
            " F2:Role | F3:Offline | Ctrl+U/D:Feedback | Up/Down:Scroll | Esc:Quit ",
            Style::default().fg(Color::Black).bg(MUTED),
        ),
        Span::raw("  "),
        Span::styled(app.status_line.as_str(), Style::default().fg(ACCENT_CYAN)),
    ]);
    frame.render_widget(Paragraph::new(line), area);
}
