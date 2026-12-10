from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from fsai_agents.core.memory.qdrant_store import (
    allowed_acls_for_role,
    build_qdrant_acl_filter,
    normalize_requester_acl,
)
from fsai_agents.core.policy.sensitivity import AccessLevel
from fsai_agents.modules.rag_chatbot.retrieval import HybridRetriever, RetrievalResult

FSAI_NAMESPACES: tuple[str, ...] = (
    "ns_perception",
    "ns_localization",
    "ns_planning",
    "ns_control",
    "ns_simulation",
    "ns_psi",
    "ns_ci",
    "ns_agentic_ai",
    "ns_rules_ops",
)

QueryIntent = Literal[
    "parameter_lookup",
    "design_comparison",
    "log_debugging",
    "multi_hop",
    "general",
]

_CLAUSE_ID_RE = re.compile(
    r"\b(?:IN|D|T|S|AI|EV|CV|AD)\d+(?:\.\d+)+\b",
    re.IGNORECASE,
)
_COREF_RE = re.compile(
    r"\b(?:it|its|that|this|those|these|they|them|the same|what about|how about)\b",
    re.IGNORECASE,
)
_COMPARE_RE = re.compile(
    r"\b(?:compare|comparison|versus|vs\.?|difference|differences|between|trade-?offs?)\b",
    re.IGNORECASE,
)
_LOG_DEBUG_RE = re.compile(
    r"\b(?:traceback|error|exception|segfault|crash|colcon|stack trace|timeout|failed|log)\b",
    re.IGNORECASE,
)
_PARAM_RE = re.compile(
    r"\b(?:rpm|baud|can id|pin|frequency|hz|ms|limit|threshold|timeout|penalty|topic|rate)\b",
    re.IGNORECASE,
)

# (namespace, exact_keywords_or_phrases, weight)
_NAMESPACE_SIGNALS: dict[str, tuple[tuple[str, float], ...]] = {
    "ns_perception": (
        ("perception", 2.0),
        ("lidar", 2.0),
        ("velodyne", 2.0),
        ("vlp-32c", 2.0),
        ("pointcloud", 1.8),
        ("point cloud", 1.8),
        ("camera", 1.6),
        ("zed", 1.8),
        ("zed2", 1.8),
        ("zed2i", 2.0),
        ("cone detection", 2.0),
        ("yolo", 1.8),
        ("sahi", 1.8),
        ("fsoco", 2.0),
        ("flare removal", 2.0),
        ("ground removal", 2.0),
        ("euclidean clustering", 2.0),
        ("kd-tree", 1.8),
        ("dynamic roi", 1.8),
        ("bounding box", 1.4),
        ("sensor fusion", 1.6),
        ("clustering", 1.2),
    ),
    "ns_localization": (
        ("localization", 2.0),
        ("localisation", 2.0),
        ("slam", 2.2),
        ("fastslam", 2.0),
        ("graphslam", 2.0),
        ("odometry", 1.8),
        ("mapping", 1.5),
        ("mapping fusion", 2.0),
        ("localization fusion", 2.0),
        ("ekf", 1.6),
        ("imu", 1.4),
        ("gnss", 1.5),
        ("gps", 1.3),
        ("pose estimation", 1.8),
    ),
    "ns_planning": (
        ("planning", 2.0),
        ("path planning", 2.2),
        ("trajectory", 1.8),
        ("delaunay", 2.0),
        ("triangulation", 1.6),
        ("centerline", 1.8),
        ("centreline", 1.8),
        ("waypoint", 1.5),
        ("planner", 1.8),
        ("skidpad", 1.5),
        ("icp", 1.8),
        ("ransac", 1.8),
        ("autocross", 1.5),
        ("trackdrive", 1.5),
    ),
    "ns_control": (
        ("mpc", 2.2),
        ("mpcc", 2.4),
        ("control", 1.6),
        ("controller", 1.8),
        ("pure pursuit", 2.0),
        ("stanley", 1.8),
        ("ackermann", 2.0),
        ("yaw angle", 1.8),
        ("cornering", 1.8),
        ("curvature", 1.6),
        ("pid", 1.5),
        ("steering", 1.6),
        ("throttle", 1.5),
        ("braking", 1.4),
        ("ebs", 1.4),
        ("longitudinal", 1.6),
        ("lateral", 1.6),
        ("torque", 1.4),
    ),
    "ns_simulation": (
        ("simulation", 2.0),
        ("simulator", 2.0),
        ("carla", 2.2),
        ("gazebo", 2.2),
        ("urdf", 2.0),
        ("silverstone", 1.8),
        ("bicycle model", 1.8),
        ("scenic", 2.0),
        ("osc2", 2.0),
        ("fssim", 2.0),
        ("eufs", 2.0),
        ("rosbag", 1.6),
        ("mcap", 1.5),
        ("scenario", 1.4),
        ("flaky", 1.4),
    ),
    "ns_psi": (
        ("psi", 2.0),
        ("vcu", 2.2),
        ("can", 1.5),
        ("can-bus", 2.0),
        ("can bus", 2.0),
        ("handshake", 1.8),
        ("jetson", 2.0),
        ("orin", 1.8),
        ("ads-dv", 1.8),
        ("ecu", 1.6),
        ("wiring", 1.5),
        ("heartbeat", 1.6),
        ("turtlesim", 1.6),
    ),
    "ns_ci": (
        ("ci", 1.8),
        ("github actions", 2.2),
        ("workflow", 1.6),
        ("colcon", 2.2),
        ("ruff", 2.0),
        ("pytest", 1.8),
        ("docker", 1.5),
        ("dockerfile", 1.8),
        ("lint", 1.6),
        ("pull request", 1.4),
        ("pre-commit", 1.8),
    ),
    "ns_agentic_ai": (
        ("agentic", 2.0),
        ("langgraph", 2.2),
        ("langfuse", 2.2),
        ("qdrant", 2.2),
        ("rag", 2.0),
        ("chatbot", 1.8),
        ("reranker", 2.0),
        ("hybrid retrieval", 2.2),
        ("ollama", 1.8),
        ("openrouter", 1.8),
        ("mcp", 1.8),
        ("prompt injection", 1.8),
        ("eval set", 1.6),
    ),
    "ns_rules_ops": (
        ("fs2026", 2.2),
        ("fs2027", 2.2),
        ("rulebook", 2.2),
        ("rule", 1.5),
        ("rules", 1.5),
        ("clause", 1.8),
        ("scrutineering", 2.0),
        ("static inspection", 2.0),
        ("inspection", 1.5),
        ("penalty", 1.8),
        ("doo", 1.8),
        ("uss", 1.6),
        ("asf", 1.8),
        ("adr", 1.8),
        ("bpp", 1.8),
        ("ddt", 1.6),
        ("imeche", 2.0),
    ),
}


def _keyword_matches(query_lower: str, keyword: str) -> bool:
    if " " in keyword or "-" in keyword:
        return keyword in query_lower
    return re.search(rf"\b{re.escape(keyword)}\b", query_lower) is not None


def resolve_coreferences(
    query: str,
    history: Sequence[dict[str, str]] | None = None,
) -> str:
    """Resolve short follow-up questions against the previous user turn deterministically."""
    cleaned = query.strip()
    if not history or len(cleaned.split()) > 18:
        return cleaned
    if not _COREF_RE.search(cleaned):
        return cleaned
    last_user = ""
    for turn in reversed(history):
        if str(turn.get("role", "")).lower() == "user" and turn.get("content"):
            last_user = str(turn["content"]).strip()
            break
    if not last_user:
        return cleaned
    return f"{cleaned} (follow-up context: {last_user[:160]})"


def classify_query_intent(query: str, *, cross_module: bool = False) -> QueryIntent:
    """Classify query execution path (parameter lookup, design comparison, log debugging, etc.)."""
    if _LOG_DEBUG_RE.search(query):
        return "log_debugging"
    if _COMPARE_RE.search(query):
        return "design_comparison"
    if cross_module or len(_CLAUSE_ID_RE.findall(query)) >= 2:
        return "multi_hop"
    if _PARAM_RE.search(query) or _CLAUSE_ID_RE.search(query):
        return "parameter_lookup"
    return "general"


def decompose_query(
    query: str,
    *,
    intent: QueryIntent,
    candidate_namespaces: tuple[str, ...],
) -> tuple[str, ...]:
    """Decompose comparative/multi-hop queries into focused retrieval sub-queries."""
    clauses = _CLAUSE_ID_RE.findall(query)
    if len(clauses) >= 2:
        sub_qs = [f"{query} {clause.upper()}" for clause in dict.fromkeys(clauses[:3])]
        return tuple(sub_qs)

    if intent == "design_comparison":
        parts = re.split(r"\b(?:vs\.?|versus|compared to|compared with)\b", query, flags=re.I)
        cleaned_parts = [p.strip(" ?.,") for p in parts if len(p.strip()) >= 4]
        if len(cleaned_parts) >= 2:
            return tuple([query, *cleaned_parts[:2]])

    if len(candidate_namespaces) >= 2 and intent in {"design_comparison", "multi_hop"}:
        ns_queries = [query]
        for ns in candidate_namespaces[:3]:
            label = ns.removeprefix("ns_").replace("_", " ")
            ns_queries.append(f"{query} {label}")
        return tuple(ns_queries)

    return (query,)


class ClassifierHook(Protocol):
    """Optional LLM or ML classifier hook for low-confidence intent disambiguation."""

    def classify(self, query: str, namespaces: tuple[str, ...]) -> list[tuple[str, float]]: ...


@dataclass(frozen=True)
class RoutingDecision:
    """Output of IntentRouter + AccessGuard prior to retrieval execution."""

    primary_namespace: str
    candidate_namespaces: tuple[str, ...]
    cross_module: bool
    confidence: float
    matched_signals: dict[str, tuple[str, ...]]
    requester_acl: str
    allowed_acls: frozenset[str]
    qdrant_filter: dict[str, Any]


@dataclass(frozen=True)
class QueryPlan:
    """Structured agentic query plan produced before hybrid retrieval."""

    original_query: str
    resolved_query: str
    intent: QueryIntent
    sub_queries: tuple[str, ...]
    routing: RoutingDecision
    live_tool_candidates: tuple[str, ...] = ()


class AccessGuard:
    """Pre-retrieval role validator and Qdrant ACL filter builder (fail-closed)."""

    def __init__(
        self,
        *,
        allowed_namespaces: Sequence[str] = FSAI_NAMESPACES,
        namespace_min_acl: dict[str, AccessLevel] | None = None,
    ) -> None:
        self.allowed_namespaces = frozenset(allowed_namespaces)
        self.namespace_min_acl = dict(namespace_min_acl or {})

    def validate_role(self, requester_acl: str | AccessLevel | None) -> str:
        """Normalize requester_acl; unknown/invalid roles downgrade safely to 'public'."""
        return normalize_requester_acl(requester_acl)

    def allowed_acls(self, requester_acl: str | AccessLevel | None) -> frozenset[str]:
        """Return permitted chunk ACL tiers for requester_acl."""
        return allowed_acls_for_role(requester_acl)

    def is_namespace_permitted(
        self,
        namespace: str,
        requester_acl: str | AccessLevel | None,
    ) -> bool:
        """Check whether namespace is registered and allowed for requester_acl."""
        if namespace not in self.allowed_namespaces:
            return False
        required = self.namespace_min_acl.get(namespace)
        if required is None:
            return True
        return required.value in self.allowed_acls(requester_acl)

    def filter_permitted_namespaces(
        self,
        namespaces: Sequence[str],
        requester_acl: str | AccessLevel | None,
    ) -> tuple[str, ...]:
        """Keep only registered namespaces accessible by requester_acl."""
        return tuple(ns for ns in namespaces if self.is_namespace_permitted(ns, requester_acl))

    def build_filter(
        self,
        requester_acl: str | AccessLevel | None,
        *,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
    ) -> dict[str, Any]:
        """Construct the pre-retrieval Qdrant payload filter for requester_acl."""
        safe_role = self.validate_role(requester_acl)
        filtered_ns: str | Sequence[str] | None = namespace
        if isinstance(namespace, str):
            if not self.is_namespace_permitted(namespace, safe_role):
                msg = f"Role {safe_role!r} is not permitted to query namespace {namespace!r}."
                raise PermissionError(msg)
        elif namespace is not None:
            permitted = self.filter_permitted_namespaces(namespace, safe_role)
            if not permitted:
                msg = f"Role {safe_role!r} is not permitted to query requested namespaces."
                raise PermissionError(msg)
            filtered_ns = permitted

        return build_qdrant_acl_filter(
            safe_role,
            namespace=filtered_ns,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )


class IntentRouter:
    """Deterministic 9-namespace FS-AI intent router paired with AccessGuard & QueryPlan."""

    def __init__(
        self,
        *,
        access_guard: AccessGuard | None = None,
        classifier: ClassifierHook | None = None,
        classifier_threshold: float = 0.45,
        default_namespace: str = "ns_rules_ops",
    ) -> None:
        self.access_guard = access_guard or AccessGuard()
        self.classifier = classifier
        self.classifier_threshold = classifier_threshold
        self.default_namespace = default_namespace

    def _score_deterministic(self, query: str) -> tuple[dict[str, float], dict[str, list[str]]]:
        q_lower = query.lower()
        scores: dict[str, float] = {}
        signals: dict[str, list[str]] = {}

        clause_matches = _CLAUSE_ID_RE.findall(query)
        if clause_matches:
            scores["ns_rules_ops"] = scores.get("ns_rules_ops", 0.0) + (3.0 * len(clause_matches))
            clause_tags = [f"clause:{match.upper()}" for match in clause_matches]
            signals.setdefault("ns_rules_ops", []).extend(clause_tags)

        for namespace, entries in _NAMESPACE_SIGNALS.items():
            for keyword, weight in entries:
                if _keyword_matches(q_lower, keyword):
                    scores[namespace] = scores.get(namespace, 0.0) + weight
                    signals.setdefault(namespace, []).append(keyword)

        return scores, signals

    def route(
        self,
        query: str,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
    ) -> RoutingDecision:
        """Classify query into FS-AI namespaces and build pre-retrieval ACL filter."""
        safe_role = self.access_guard.validate_role(requester_acl)
        allowed = self.access_guard.allowed_acls(safe_role)

        scores, raw_signals = self._score_deterministic(query)
        matched_signals: dict[str, tuple[str, ...]] = {}
        for ns, sig_list in raw_signals.items():
            matched_signals[ns] = tuple(dict.fromkeys(sig_list))

        ranked = sorted(scores.items(), key=lambda item: (-item[1], FSAI_NAMESPACES.index(item[0])))
        total_score = sum(score for _, score in ranked)
        top_score = ranked[0][1] if ranked else 0.0

        if ranked:
            base_conf = min(1.0, top_score / (top_score + 1.5))
            confidence = round(base_conf, 4)
        else:
            confidence = 0.2

        if self.classifier is not None and confidence < self.classifier_threshold:
            hook_ranked: list[tuple[str, float]] = []
            for ns, sc in self.classifier.classify(query, FSAI_NAMESPACES):
                if ns in FSAI_NAMESPACES and sc > 0.0:
                    hook_ranked.append((ns, float(sc)))
            if hook_ranked:
                hook_ranked.sort(key=lambda item: (-item[1], FSAI_NAMESPACES.index(item[0])))
                ranked = hook_ranked
                total_score = sum(score for _, score in ranked)
                top_score = ranked[0][1]
                confidence = round(min(1.0, top_score), 4)
                matched_signals.setdefault(ranked[0][0], ("classifier_hook",))

        if not ranked:
            candidates: tuple[str, ...] = (self.default_namespace,)
            cross_module = False
        else:
            selected: list[str] = []
            denom = max(total_score, 1e-6)
            for ns, sc in ranked:
                if sc >= 1.2 and (sc >= 0.35 * top_score or sc / denom >= 0.2):
                    selected.append(ns)
            if not selected:
                selected = [ranked[0][0]]
            candidates = tuple(selected)
            cross_module = len(candidates) > 1

        permitted_candidates = self.access_guard.filter_permitted_namespaces(candidates, safe_role)
        if not permitted_candidates:
            default_pair = (self.default_namespace,)
            permitted_candidates = self.access_guard.filter_permitted_namespaces(
                default_pair,
                safe_role,
            )
            if not permitted_candidates:
                msg = f"Role {safe_role!r} has no permitted namespaces for this query."
                raise PermissionError(msg)
            cross_module = False

        primary_namespace = permitted_candidates[0]
        if not ranked:
            filter_namespace: str | Sequence[str] | None = None
        elif cross_module:
            filter_namespace = permitted_candidates
        else:
            filter_namespace = primary_namespace

        qdrant_filter = self.access_guard.build_filter(
            safe_role,
            namespace=filter_namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )

        return RoutingDecision(
            primary_namespace=primary_namespace,
            candidate_namespaces=permitted_candidates,
            cross_module=cross_module,
            confidence=confidence,
            matched_signals=matched_signals,
            requester_acl=safe_role,
            allowed_acls=allowed,
            qdrant_filter=qdrant_filter,
        )

    def plan_query(
        self,
        query: str,
        *,
        history: Sequence[dict[str, str]] | None = None,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
    ) -> QueryPlan:
        """Build a full RAG v2 QueryPlan (coreference, routing, intent, sub-queries)."""
        resolved = resolve_coreferences(query, history)
        routing = self.route(
            resolved,
            requester_acl=requester_acl,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        intent = classify_query_intent(resolved, cross_module=routing.cross_module)
        sub_queries = decompose_query(
            resolved,
            intent=intent,
            candidate_namespaces=routing.candidate_namespaces,
        )
        q_lower = resolved.lower()
        live_tools: list[str] = []
        if "flaky" in q_lower:
            live_tools.append("flaky_status")
        if any(word in q_lower for word in ("ci status", "latest build", "github actions status")):
            live_tools.append("ci_status")
        return QueryPlan(
            original_query=query,
            resolved_query=resolved,
            intent=intent,
            sub_queries=sub_queries,
            routing=routing,
            live_tool_candidates=tuple(live_tools),
        )

    def route_and_retrieve(
        self,
        query: str,
        retriever: HybridRetriever,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        candidate_k: int = 50,
        top_k: int = 5,
        apply_u_shape: bool = True,
    ) -> tuple[RoutingDecision, RetrievalResult]:
        """Route the query, enforce pre-retrieval AccessGuard, and execute HybridRetriever."""
        decision = self.route(
            query,
            requester_acl=requester_acl,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        if decision.cross_module or decision.confidence < 0.45:
            retrieval_namespace: str | None = None
        else:
            retrieval_namespace = decision.primary_namespace
        result = retriever.retrieve(
            query,
            requester_acl=decision.requester_acl,
            namespace=retrieval_namespace,
            edition=edition,
            sensitivity=sensitivity,
            candidate_k=candidate_k,
            top_k=top_k,
            apply_u_shape=apply_u_shape,
        )
        return decision, result
