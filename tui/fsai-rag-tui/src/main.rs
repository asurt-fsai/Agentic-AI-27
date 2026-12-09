mod app;
mod bridge;
mod protocol;
mod ui;

use std::env;
use std::io;
use std::time::Duration;

use crossterm::event::{self, Event, KeyCode, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

use crate::app::{App, RoleTier};
use crate::bridge::{PythonStdioBridge, RagBackend};

struct CliConfig {
    python: String,
    script: String,
    backend: String,
    index: String,
    qdrant_url: Option<String>,
    collection: String,
    role: RoleTier,
    offline: bool,
    use_llm: bool,
}

impl Default for CliConfig {
    fn default() -> Self {
        Self {
            python: "python".to_string(),
            script: "scripts/chat_rag.py".to_string(),
            backend: "jsonl".to_string(),
            index: "data/index.jsonl".to_string(),
            qdrant_url: None,
            collection: "fsai_knowledge".to_string(),
            role: RoleTier::Public,
            offline: true,
            use_llm: false,
        }
    }
}

fn parse_args() -> CliConfig {
    let mut cfg = CliConfig::default();
    let args: Vec<String> = env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--python" if i + 1 < args.len() => {
                cfg.python = args[i + 1].clone();
                i += 2;
            }
            "--script" if i + 1 < args.len() => {
                cfg.script = args[i + 1].clone();
                i += 2;
            }
            "--backend" if i + 1 < args.len() => {
                cfg.backend = args[i + 1].clone();
                i += 2;
            }
            "--index" if i + 1 < args.len() => {
                cfg.index = args[i + 1].clone();
                i += 2;
            }
            "--qdrant-url" if i + 1 < args.len() => {
                cfg.qdrant_url = Some(args[i + 1].clone());
                i += 2;
            }
            "--collection" if i + 1 < args.len() => {
                cfg.collection = args[i + 1].clone();
                i += 2;
            }
            "--role" if i + 1 < args.len() => {
                cfg.role = match args[i + 1].as_str() {
                    "team-internal" => RoleTier::TeamInternal,
                    "maintainer-only" => RoleTier::MaintainerOnly,
                    _ => RoleTier::Public,
                };
                i += 2;
            }
            "--online" => {
                cfg.offline = false;
                i += 1;
            }
            "--offline" => {
                cfg.offline = true;
                i += 1;
            }
            "--use-llm" => {
                cfg.use_llm = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    cfg
}

fn run_event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut App,
    backend: &mut dyn RagBackend,
) -> io::Result<()> {
    while !app.should_quit {
        terminal.draw(|frame| ui::draw(frame, app))?;
        if event::poll(Duration::from_millis(100))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }
                match (key.code, key.modifiers) {
                    (KeyCode::Esc, _) => app.should_quit = true,
                    (KeyCode::Char('c'), KeyModifiers::CONTROL) => app.should_quit = true,
                    (KeyCode::F(2), _) => app.cycle_role(),
                    (KeyCode::F(3), _) => app.toggle_offline(),
                    (KeyCode::Char('u'), KeyModifiers::CONTROL) => app.send_feedback(true, backend),
                    (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                        app.send_feedback(false, backend)
                    }
                    (KeyCode::Up, _) => app.scroll_up(),
                    (KeyCode::Down, _) => app.scroll_down(),
                    (KeyCode::Enter, _) => app.submit_query(backend),
                    (KeyCode::Backspace, _) => {
                        app.input.pop();
                    }
                    (KeyCode::Char(ch), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                        app.input.push(ch);
                    }
                    _ => {}
                }
            }
        }
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cfg = parse_args();
    let mut backend = PythonStdioBridge::spawn(
        &cfg.python,
        &cfg.script,
        &cfg.backend,
        &cfg.index,
        cfg.qdrant_url.as_deref(),
        &cfg.collection,
        cfg.use_llm,
    )?;

    enable_raw_mode()?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen)?;
    let backend_term = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend_term)?;

    let mut app = App::new(cfg.role, cfg.offline);
    let res = run_event_loop(&mut terminal, &mut app, &mut backend);

    disable_raw_mode()?;
    execute!(terminal.backend_mut(), LeaveAlternateScreen)?;
    terminal.show_cursor()?;

    res?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use ratatui::backend::TestBackend;
    use ratatui::Terminal;

    use crate::app::{App, RoleTier};
    use crate::bridge::RagBackend;
    use crate::protocol::{
        BridgeRequest, BridgeResponse, CitationDto, RefusalDecisionDto, RoutingDecisionDto,
    };
    use crate::ui;

    struct FakeBackend {
        feedback_count: usize,
    }

    impl RagBackend for FakeBackend {
        fn send(&mut self, request: &BridgeRequest) -> Result<BridgeResponse, String> {
            match request {
                BridgeRequest::Query { query, role, .. } => Ok(BridgeResponse::Answer {
                    query: query.clone(),
                    answer: "- [fs-ai-2026-rules-v1 | IN2.2.2] Ramp to 200 rpm in 10 s.".to_string(),
                    refused: false,
                    refusal_decision: RefusalDecisionDto {
                        should_refuse: false,
                        reason: "sufficient grounded evidence retrieved".to_string(),
                        escalation_target: "Rules Lead".to_string(),
                    },
                    routing_decision: RoutingDecisionDto {
                        primary_namespace: "ns_rules_ops".to_string(),
                        candidate_namespaces: vec!["ns_rules_ops".to_string()],
                        cross_module: false,
                        confidence: 0.85,
                        matched_signals: BTreeMap::new(),
                        requester_acl: role.clone(),
                        allowed_acls: vec!["public".to_string()],
                    },
                    citations: vec![CitationDto {
                        source_id: "fs-ai-2026-rules-v1".to_string(),
                        file_path: "data/fs-ai-2026-rules-v1.md".to_string(),
                        edition: "FS2026-v1".to_string(),
                        updated_at: "2026-12-01".to_string(),
                        quoted_span: "Ramp to 200 rpm in 10 s.".to_string(),
                        clause_id: "IN2.2.2".to_string(),
                        heading_path: "Static Inspection A".to_string(),
                    }],
                    edition_warning: Some("FS2026-v1 indexed; verify against FS2027.".to_string()),
                    egress_route: "local".to_string(),
                    contributing_namespaces: vec!["ns_rules_ops".to_string()],
                    latency_ms: 12.4,
                }),
                BridgeRequest::Feedback { .. } => {
                    self.feedback_count += 1;
                    Ok(BridgeResponse::FeedbackAck {
                        ok: true,
                        query_hash: "abc123def456".to_string(),
                    })
                }
            }
        }
    }

    #[test]
    fn test_app_query_role_cycle_feedback_and_ratatui_render() {
        let mut app = App::new(RoleTier::Public, true);
        let mut backend = FakeBackend { feedback_count: 0 };

        app.cycle_role();
        assert_eq!(app.role, RoleTier::TeamInternal);
        app.toggle_offline();
        assert!(!app.offline);

        app.input = "What does IN2.2.2 require?".to_string();
        app.submit_query(&mut backend);
        assert_eq!(app.citations.len(), 1);
        assert!(app.edition_warning.is_some());

        app.send_feedback(true, &mut backend);
        assert_eq!(backend.feedback_count, 1);
        assert!(app.status_line.contains("Feedback logged"));

        let test_backend = TestBackend::new(120, 35);
        let mut terminal = Terminal::new(test_backend).unwrap();
        terminal.draw(|frame| ui::draw(frame, &app)).unwrap();
        let buffer = terminal.backend().buffer();
        let rendered: String = buffer
            .content()
            .iter()
            .map(|cell| cell.symbol())
            .collect();
        assert!(rendered.contains("ASURT // FS-AI RAG"));
        assert!(rendered.contains("IN2.2.2"));
        assert!(rendered.contains("EDITION NOTICE"));
    }

    #[test]
    fn test_markdown_parser_strips_raw_markers() {
        use ratatui::style::Style;

        let heading = ui::parse_markdown_line("### Static Inspection A", Style::default());
        let h_text: String = heading.spans.iter().map(|s| s.content.as_ref()).collect();
        assert_eq!(h_text, "Static Inspection A");

        let bullet = ui::parse_markdown_line(
            "- **IN2.2.2** [1]: ramp to `200 rpm` in 10 s",
            Style::default(),
        );
        let b_text: String = bullet.spans.iter().map(|s| s.content.as_ref()).collect();
        assert!(b_text.contains("▸ "));
        assert!(b_text.contains("IN2.2.2"));
        assert!(b_text.contains("200 rpm"));
        assert!(!b_text.contains("**"));
        assert!(!b_text.contains('`'));
    }
}
