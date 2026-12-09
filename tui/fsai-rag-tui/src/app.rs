use crate::bridge::RagBackend;
use crate::protocol::{
    BridgeRequest, BridgeResponse, CitationDto, RefusalDecisionDto, RoutingDecisionDto,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RoleTier {
    Public,
    TeamInternal,
    MaintainerOnly,
}

impl RoleTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Public => "public",
            Self::TeamInternal => "team-internal",
            Self::MaintainerOnly => "maintainer-only",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Public => "PUBLIC",
            Self::TeamInternal => "TEAM-INTERNAL",
            Self::MaintainerOnly => "MAINTAINER-ONLY",
        }
    }

    pub fn next(self) -> Self {
        match self {
            Self::Public => Self::TeamInternal,
            Self::TeamInternal => Self::MaintainerOnly,
            Self::MaintainerOnly => Self::Public,
        }
    }
}

#[derive(Debug, Clone)]
pub enum ChatEntry {
    User {
        role: RoleTier,
        text: String,
    },
    Assistant {
        text: String,
        refused: bool,
        namespace: String,
        egress_route: String,
        latency_ms: f64,
        escalation_target: String,
    },
    System(String),
}

pub struct App {
    pub input: String,
    pub role: RoleTier,
    pub offline: bool,
    pub history: Vec<ChatEntry>,
    pub citations: Vec<CitationDto>,
    pub routing: Option<RoutingDecisionDto>,
    pub refusal: Option<RefusalDecisionDto>,
    pub edition_warning: Option<String>,
    pub egress_route: String,
    pub latency_ms: f64,
    pub status_line: String,
    pub scroll: u16,
    pub auto_scroll: bool,
    pub last_query: Option<String>,
    pub should_quit: bool,
}

impl App {
    pub fn new(role: RoleTier, offline: bool) -> Self {
        Self {
            input: String::new(),
            role,
            offline,
            history: vec![ChatEntry::System(
                "ASURT FS-AI RAG Console ready. Ask about FS-AI 2026 rules, ROS 2 stack, or SOPs."
                    .to_string(),
            )],
            citations: Vec::new(),
            routing: None,
            refusal: None,
            edition_warning: None,
            egress_route: if offline { "local" } else { "idle" }.to_string(),
            latency_ms: 0.0,
            status_line: "Ready | Off-vehicle read-only assistant".to_string(),
            scroll: 0,
            auto_scroll: true,
            last_query: None,
            should_quit: false,
        }
    }

    pub fn cycle_role(&mut self) {
        self.role = self.role.next();
        self.status_line = format!("Active ACL role switched to {}", self.role.label());
    }

    pub fn toggle_offline(&mut self) {
        self.offline = !self.offline;
        self.status_line = if self.offline {
            "Offline trackside mode ON (strictly local)".to_string()
        } else {
            "Online mode ON (api-ok allowed; local-only still pinned local)".to_string()
        };
    }

    pub fn scroll_up(&mut self) {
        self.auto_scroll = false;
        self.scroll = self.scroll.saturating_sub(2);
    }

    pub fn scroll_down(&mut self) {
        self.scroll = self.scroll.saturating_add(2);
    }

    pub fn submit_query(&mut self, backend: &mut dyn RagBackend) {
        let query = self.input.trim().to_string();
        if query.is_empty() {
            return;
        }
        self.input.clear();
        self.auto_scroll = true;
        self.history.push(ChatEntry::User {
            role: self.role,
            text: query.clone(),
        });
        self.last_query = Some(query.clone());

        let req = BridgeRequest::Query {
            query,
            role: self.role.as_str().to_string(),
            offline: self.offline,
            edition: None,
            top_k: 5,
        };

        match backend.send(&req) {
            Ok(BridgeResponse::Answer {
                answer,
                refused,
                refusal_decision,
                routing_decision,
                citations,
                edition_warning,
                egress_route,
                latency_ms,
                ..
            }) => {
                let ns = routing_decision.primary_namespace.clone();
                let target = refusal_decision.escalation_target.clone();
                self.history.push(ChatEntry::Assistant {
                    text: answer,
                    refused,
                    namespace: ns,
                    egress_route: egress_route.clone(),
                    latency_ms,
                    escalation_target: target,
                });
                self.citations = citations;
                self.routing = Some(routing_decision);
                self.refusal = Some(refusal_decision);
                self.edition_warning = edition_warning;
                self.egress_route = egress_route;
                self.latency_ms = latency_ms;
                self.status_line = if refused {
                    "Explicit refusal returned (insufficient grounded evidence or guard triggered)"
                        .to_string()
                } else {
                    format!(
                        "Verified {} citation(s) in {:.1} ms",
                        self.citations.len(),
                        latency_ms
                    )
                };
            }
            Ok(BridgeResponse::Error { error }) => {
                self.history
                    .push(ChatEntry::System(format!("Bridge error: {error}")));
                self.status_line = format!("Error: {error}");
            }
            Ok(BridgeResponse::FeedbackAck { .. }) => {}
            Err(err) => {
                self.history
                    .push(ChatEntry::System(format!("Transport error: {err}")));
                self.status_line = format!("Transport error: {err}");
            }
        }
    }

    pub fn send_feedback(&mut self, helpful: bool, backend: &mut dyn RagBackend) {
        let Some(query) = self.last_query.clone() else {
            self.status_line = "No answer yet to rate.".to_string();
            return;
        };
        let primary_namespace = self
            .routing
            .as_ref()
            .map(|r| r.primary_namespace.clone())
            .unwrap_or_else(|| "ns_rules_ops".to_string());
        let refused = self
            .refusal
            .as_ref()
            .map(|r| r.should_refuse)
            .unwrap_or(false);
        let cited_sources = self
            .citations
            .iter()
            .map(|c| c.source_id.clone())
            .collect::<Vec<_>>();

        let req = BridgeRequest::Feedback {
            query,
            helpful,
            role: self.role.as_str().to_string(),
            primary_namespace,
            refused,
            cited_sources,
            comment: String::new(),
        };
        match backend.send(&req) {
            Ok(BridgeResponse::FeedbackAck { ok: true, query_hash }) => {
                let tag = if helpful { "+1 helpful" } else { "-1 needs work" };
                self.status_line = format!("Feedback logged ({tag}) [{query_hash}]");
            }
            Ok(BridgeResponse::Error { error }) => {
                self.status_line = format!("Feedback error: {error}");
            }
            Err(err) => {
                self.status_line = format!("Feedback transport error: {err}");
            }
            _ => {}
        }
    }
}
