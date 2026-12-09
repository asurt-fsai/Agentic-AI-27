use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BridgeRequest {
    Query {
        query: String,
        role: String,
        offline: bool,
        edition: Option<String>,
        top_k: usize,
    },
    Feedback {
        query: String,
        helpful: bool,
        role: String,
        primary_namespace: String,
        refused: bool,
        cited_sources: Vec<String>,
        comment: String,
    },
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize, Default)]
pub struct CitationDto {
    pub source_id: String,
    pub file_path: String,
    pub edition: String,
    pub updated_at: String,
    pub quoted_span: String,
    #[serde(default)]
    pub clause_id: String,
    #[serde(default)]
    pub heading_path: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize, Default)]
pub struct RoutingDecisionDto {
    pub primary_namespace: String,
    #[serde(default)]
    pub candidate_namespaces: Vec<String>,
    #[serde(default)]
    pub cross_module: bool,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub matched_signals: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub requester_acl: String,
    #[serde(default)]
    pub allowed_acls: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct RefusalDecisionDto {
    #[serde(default)]
    pub should_refuse: bool,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub escalation_target: String,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BridgeResponse {
    Answer {
        query: String,
        answer: String,
        refused: bool,
        refusal_decision: RefusalDecisionDto,
        routing_decision: RoutingDecisionDto,
        citations: Vec<CitationDto>,
        edition_warning: Option<String>,
        egress_route: String,
        #[serde(default)]
        contributing_namespaces: Vec<String>,
        #[serde(default)]
        latency_ms: f64,
    },
    FeedbackAck {
        ok: bool,
        query_hash: String,
    },
    Error {
        error: String,
    },
}
