from __future__ import annotations

import time
import uuid
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

from fsai_agents.core.memory.store import ChunkStore
from fsai_agents.core.policy.author_privacy import (
    AuditEvent,
    AuthorPrivacyDirectory,
    AuthorPublicProfile,
    SqliteAuditLogStore,
)
from fsai_agents.core.policy.sensitivity import AccessLevel, scrub_sensitive_text
from fsai_agents.core.tools.registry import ToolRegistry
from fsai_agents.modules.rag_chatbot.citations import (
    CitationRecord,
    CitationVerificationResult,
    ClaimVerificationResult,
    build_citations_from_chunks,
    verify_answer_grounding,
    verify_citations,
)
from fsai_agents.modules.rag_chatbot.refusal import (
    RefusalDecision,
    detect_untrusted_instructions,
    evaluate_refusal,
    sanitize_retrieved_chunks,
)
from fsai_agents.modules.rag_chatbot.retrieval import (
    Embedder,
    HybridRetriever,
    Reranker,
    ScoredChunk,
    expand_fsai_query,
)
from fsai_agents.modules.rag_chatbot.router import (
    IntentRouter,
    QueryPlan,
    RoutingDecision,
)
from fsai_agents.modules.rag_chatbot.synthesizer import (
    AnswerGenerator,
    CrossModuleRetriever,
    GroundedExtractiveGenerator,
    resolve_egress_route,
)


@dataclass(frozen=True)
class RagResponse:
    """Structured output of the 6-node agentic FS-AI RAG v2 pipeline."""

    query: str
    answer: str
    refused: bool
    refusal_decision: RefusalDecision
    routing_decision: RoutingDecision
    citations: list[CitationRecord]
    citation_verification: CitationVerificationResult
    edition_warning: str | None
    egress_route: str
    contributing_namespaces: tuple[str, ...]
    latency_ms: float
    response_id: str = ""
    resolved_query: str = ""
    query_intent: str = "general"
    sub_queries: tuple[str, ...] = ()
    refinement_iterations: int = 0
    generation_mode: str = "extractive"
    quarantined_chunks: tuple[str, ...] = ()
    claim_verification: ClaimVerificationResult | None = None
    pipeline_trace: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    contact_relay_profile: AuthorPublicProfile | None = None

    def to_dict(self) -> dict[str, Any]:
        signals = {k: list(v) for k, v in self.routing_decision.matched_signals.items()}
        return {
            "response_id": self.response_id,
            "query": self.query,
            "resolved_query": self.resolved_query or self.query,
            "query_intent": self.query_intent,
            "sub_queries": list(self.sub_queries),
            "refinement_iterations": self.refinement_iterations,
            "generation_mode": self.generation_mode,
            "quarantined_chunks": list(self.quarantined_chunks),
            "answer": self.answer,
            "refused": self.refused,
            "refusal_decision": self.refusal_decision.to_dict(),
            "routing_decision": {
                "primary_namespace": self.routing_decision.primary_namespace,
                "candidate_namespaces": list(self.routing_decision.candidate_namespaces),
                "cross_module": self.routing_decision.cross_module,
                "confidence": self.routing_decision.confidence,
                "matched_signals": signals,
                "requester_acl": self.routing_decision.requester_acl,
                "allowed_acls": sorted(self.routing_decision.allowed_acls),
                "qdrant_filter": self.routing_decision.qdrant_filter,
            },
            "citations": [c.to_dict() for c in self.citations],
            "citation_verification": self.citation_verification.to_dict(),
            "claim_verification": (
                self.claim_verification.to_dict() if self.claim_verification else None
            ),
            "edition_warning": self.edition_warning,
            "egress_route": self.egress_route,
            "contributing_namespaces": list(self.contributing_namespaces),
            "pipeline_trace": list(self.pipeline_trace),
            "contact_relay_profile": (
                self.contact_relay_profile.to_dict() if self.contact_relay_profile else None
            ),
            "latency_ms": self.latency_ms,
        }


class RagGraphState(TypedDict, total=False):
    """State dictionary shared across all 6 LangGraph RAG v2 nodes."""

    response_id: str
    started_at: float
    query: str
    resolved_query: str
    history: list[dict[str, str]]
    requester_acl: str
    edition: str | None
    sensitivity: str | None
    preferred_route: str
    offline: bool
    top_k: int
    live_tool_calls: list[tuple[str, dict[str, Any]]] | None
    query_plan: QueryPlan
    routing_decision: RoutingDecision
    chunks: list[ScoredChunk]
    clean_chunks: list[ScoredChunk]
    quarantined_chunks: list[str]
    contributing_namespaces: tuple[str, ...]
    refinement_iterations: int
    refusal_decision: RefusalDecision
    egress_route: str
    generation_mode: str
    answer: str
    citations: list[CitationRecord]
    citation_verification: CitationVerificationResult
    claim_verification: ClaimVerificationResult
    pipeline_trace: list[dict[str, Any]]
    response: RagResponse


class _NoOpTracer:
    """Zero-dependency default tracer matching core.observability.tracing.NullTracer."""

    @contextmanager
    def span(self, name: str, as_type: str, input: Any = None):
        yield SimpleNamespace(update=lambda **kwargs: None)


class RagPipeline:
    """Six-node agentic, ACL-guarded, claim-verified, auditable FS-AI RAG v2 pipeline."""

    def __init__(
        self,
        store: ChunkStore,
        *,
        router: IntentRouter | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        generator: AnswerGenerator | None = None,
        tracer: Any | None = None,
        read_only_tools: ToolRegistry | None = None,
        inventory_path: Path | None = None,
        privacy_directory: AuthorPrivacyDirectory | None = None,
        audit_store: SqliteAuditLogStore | None = None,
        min_rerank_score: float = 0.25,
        max_refinements: int = 2,
    ) -> None:
        self.store = store
        self.router = router or IntentRouter()
        self.retriever = HybridRetriever(store, embedder=embedder, reranker=reranker)
        self.cross_retriever = CrossModuleRetriever(
            self.retriever,
            read_only_tools=read_only_tools,
        )
        self.generator: AnswerGenerator = generator or GroundedExtractiveGenerator()
        self.tracer = tracer or _NoOpTracer()
        self.inventory_path = inventory_path
        self.privacy_directory = privacy_directory or (
            AuthorPrivacyDirectory(inventory_path=inventory_path)
            if inventory_path is not None
            else None
        )
        self.audit_store = audit_store
        self.min_rerank_score = min_rerank_score
        self.max_refinements = max(0, min(2, max_refinements))

    def _record_audit(self, resp: RagResponse) -> None:
        if self.audit_store is None:
            return
        event = AuditEvent.create(
            requester_acl=resp.routing_decision.requester_acl,
            action="rag.query",
            query=resp.query,
            namespaces=resp.contributing_namespaces or (resp.routing_decision.primary_namespace,),
            chunk_ids=[c.source_id for c in resp.citations],
            egress_route=resp.egress_route,
            refused=resp.refused,
            refusal_reason=resp.refusal_decision.reason if resp.refused else "",
            injection_flags=len(resp.quarantined_chunks),
            details={
                "response_id": resp.response_id,
                "intent": resp.query_intent,
                "refinements": resp.refinement_iterations,
                "generation_mode": resp.generation_mode,
            },
        )
        self.audit_store.record(event)

    def _node_validate_and_auth(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        query = str(state["query"]).strip()
        history = state.get("history") or []
        plan = self.router.plan_query(
            query,
            history=history,
            requester_acl=state.get("requester_acl", AccessLevel.PUBLIC.value),
            edition=state.get("edition"),
            sensitivity=state.get("sensitivity"),
        )
        injection_hits = detect_untrusted_instructions(query)
        trace = list(state.get("pipeline_trace") or [])
        trace.append(
            {
                "node": "validate_and_auth",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "requester_acl": plan.routing.requester_acl,
                "query_injection_hits": len(injection_hits),
                "coreference_rewritten": plan.resolved_query != query,
            }
        )
        return {
            **state,
            "resolved_query": plan.resolved_query,
            "query_plan": plan,
            "routing_decision": plan.routing,
            "refinement_iterations": 0,
            "quarantined_chunks": [],
            "pipeline_trace": trace,
        }

    def _node_plan_and_route(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        plan = state["query_plan"]
        trace = list(state.get("pipeline_trace") or [])
        with self.tracer.span(
            "rag.plan_and_route",
            as_type="span",
            input={"query": state["resolved_query"]},
        ) as span:
            span.update(
                output={
                    "intent": plan.intent,
                    "primary_namespace": plan.routing.primary_namespace,
                    "sub_queries": list(plan.sub_queries),
                }
            )
        trace.append(
            {
                "node": "plan_and_route",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "intent": plan.intent,
                "primary_namespace": plan.routing.primary_namespace,
                "candidate_namespaces": list(plan.routing.candidate_namespaces),
                "sub_queries": list(plan.sub_queries),
            }
        )
        return {**state, "pipeline_trace": trace}

    def _node_retrieve_hybrid(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        plan = state["query_plan"]
        decision = state["routing_decision"]
        iteration = int(state.get("refinement_iterations", 0))
        top_k = int(state.get("top_k", 5))

        if iteration == 0:
            active_queries = plan.sub_queries
            widen = False
        elif iteration == 1:
            active_queries = tuple(expand_fsai_query(q) for q in plan.sub_queries)
            widen = False
        else:
            active_queries = (expand_fsai_query(plan.resolved_query),)
            widen = True

        with self.tracer.span(
            "rag.retrieve_hybrid",
            as_type="retriever",
            input={
                "iteration": iteration,
                "primary_namespace": decision.primary_namespace,
                "widen": widen,
                "requester_acl": decision.requester_acl,
            },
        ) as span:
            cross_res = self.cross_retriever.retrieve_for_decision(
                plan.resolved_query,
                decision,
                sub_queries=active_queries,
                edition=state.get("edition"),
                sensitivity=state.get("sensitivity"),
                top_k=top_k,
                widen_all_namespaces=widen,
            )
            span.update(output={"retrieved": len(cross_res.retrieval.chunks)})

        trace = list(state.get("pipeline_trace") or [])
        trace.append(
            {
                "node": "retrieve_hybrid",
                "iteration": iteration,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "widen_all_namespaces": widen,
                "candidates_after_acl": cross_res.retrieval.total_candidates_after_acl,
                "returned_chunks": len(cross_res.retrieval.chunks),
                "namespaces": list(cross_res.contributing_namespaces),
            }
        )
        return {
            **state,
            "chunks": cross_res.retrieval.chunks,
            "contributing_namespaces": cross_res.contributing_namespaces,
            "pipeline_trace": trace,
        }

    def _node_sufficiency_and_security_gate(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        decision = state["routing_decision"]
        chunks = list(state.get("chunks") or [])
        iteration = int(state.get("refinement_iterations", 0))
        clean_chunks, newly_quarantined = sanitize_retrieved_chunks(chunks)
        all_quarantined = list(
            dict.fromkeys([*(state.get("quarantined_chunks") or []), *newly_quarantined])
        )

        with self.tracer.span(
            "rag.sufficiency_and_security_gate",
            as_type="span",
            input={"chunks": len(chunks), "iteration": iteration},
        ) as span:
            refusal = evaluate_refusal(
                state["query"],
                chunks,
                min_rerank_score=self.min_rerank_score,
                namespace=decision.primary_namespace,
                inventory_path=self.inventory_path,
                requester_acl=decision.requester_acl,
                privacy_directory=self.privacy_directory,
            )
            span.update(
                output={
                    "should_refuse": refusal.should_refuse,
                    "top_score": refusal.top_score,
                    "quarantined": len(all_quarantined),
                }
            )

        trace = list(state.get("pipeline_trace") or [])
        trace.append(
            {
                "node": "sufficiency_and_security_gate",
                "iteration": iteration,
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "clean_chunks": len(clean_chunks),
                "quarantined_chunks": len(all_quarantined),
                "top_score": refusal.top_score,
                "sufficient": not refusal.should_refuse,
            }
        )
        return {
            **state,
            "clean_chunks": clean_chunks,
            "quarantined_chunks": all_quarantined,
            "refusal_decision": refusal,
            "pipeline_trace": trace,
        }

    def _should_refine(self, state: RagGraphState) -> str:
        refusal = state["refusal_decision"]
        if not refusal.should_refuse:
            return "synthesize"
        if "prompt-injection" in refusal.reason:
            return "refuse"
        iteration = int(state.get("refinement_iterations", 0))
        if iteration < self.max_refinements:
            return "refine"
        return "refuse"

    def _node_synthesize_grounded(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        decision = state["routing_decision"]
        clean_chunks = list(state.get("clean_chunks") or [])
        offline = bool(state.get("offline", False))
        preferred_route = str(state.get("preferred_route", "api"))

        egress_route = resolve_egress_route(
            clean_chunks,
            preferred_route=preferred_route,
            offline=offline,
            strict_egress=False,
            query=state["resolved_query"],
        )
        live_status = self.cross_retriever.fetch_live_status(state.get("live_tool_calls"))

        with self.tracer.span(
            "rag.synthesize_grounded",
            as_type="generation",
            input={"egress_route": egress_route, "chunks": len(clean_chunks)},
        ) as span:
            answer_text = self.generator.generate(
                state["resolved_query"],
                clean_chunks,
                decision,
                route=egress_route,
                live_status=live_status,
            )
            gen_mode = str(getattr(self.generator, "last_generation_mode", "extractive"))
            span.update(output={"generation_mode": gen_mode, "answer_len": len(answer_text)})

        trace = list(state.get("pipeline_trace") or [])
        trace.append(
            {
                "node": "synthesize_grounded",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "egress_route": egress_route,
                "generation_mode": gen_mode,
                "live_tools_used": sorted(live_status.keys()),
            }
        )
        return {
            **state,
            "egress_route": egress_route,
            "generation_mode": gen_mode,
            "answer": answer_text,
            "pipeline_trace": trace,
        }

    def _node_verify_claims_and_dlp(self, state: RagGraphState) -> RagGraphState:
        t0 = time.perf_counter()
        decision = state["routing_decision"]
        clean_chunks = list(state.get("clean_chunks") or [])
        refusal = state["refusal_decision"]
        egress_route = state["egress_route"]
        gen_mode = state.get("generation_mode", "extractive")
        answer_text = scrub_sensitive_text(str(state.get("answer", "")))

        with self.tracer.span("rag.verify_claims_and_dlp", as_type="span") as span:
            citations = build_citations_from_chunks(clean_chunks, query=state["resolved_query"])
            verification = verify_citations(citations, [item.chunk for item in clean_chunks])
            claim_check = verify_answer_grounding(answer_text, citations)
            span.update(
                output={
                    "citation_passed": verification.passed,
                    "claim_passed": claim_check.passed,
                    "cited_indices": claim_check.cited_indices,
                }
            )

        trace = list(state.get("pipeline_trace") or [])
        trace.append(
            {
                "node": "verify_claims_and_dlp",
                "ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "citation_passed": verification.passed,
                "claim_passed": claim_check.passed,
                "cited_indices": claim_check.cited_indices,
            }
        )
        plan = state["query_plan"]
        relay_profile = (
            self.privacy_directory.resolve_profile(
                namespace=decision.primary_namespace,
                requester_acl=decision.requester_acl,
            )
            if self.privacy_directory is not None
            else None
        )
        elapsed_ms = round((time.perf_counter() - state["started_at"]) * 1000.0, 2)

        if not verification.passed or not claim_check.passed:
            target = refusal.escalation_target
            fail_reason = (
                claim_check.reason
                if not claim_check.passed
                else "citation verification failed on retrieved evidence"
            )
            fail_refusal = RefusalDecision(
                should_refuse=True,
                reason=fail_reason,
                escalation_target=target,
                refusal_message=(
                    f"Cannot confirm with verified citations; ask {target} or FS Question Database."
                ),
                top_score=refusal.top_score,
                injection_flagged_chunks=list(state.get("quarantined_chunks") or []),
            )
            resp = RagResponse(
                query=state["query"],
                resolved_query=state["resolved_query"],
                response_id=state["response_id"],
                query_intent=plan.intent,
                sub_queries=plan.sub_queries,
                refinement_iterations=int(state.get("refinement_iterations", 0)),
                generation_mode=gen_mode,
                quarantined_chunks=tuple(state.get("quarantined_chunks") or ()),
                answer=fail_refusal.refusal_message,
                refused=True,
                refusal_decision=fail_refusal,
                routing_decision=decision,
                citations=[],
                citation_verification=verification,
                claim_verification=claim_check,
                edition_warning=verification.edition_warning,
                egress_route=egress_route,
                contributing_namespaces=state.get("contributing_namespaces", ()),
                pipeline_trace=tuple(trace),
                contact_relay_profile=relay_profile,
                latency_ms=elapsed_ms,
            )
        else:
            resp = RagResponse(
                query=state["query"],
                resolved_query=state["resolved_query"],
                response_id=state["response_id"],
                query_intent=plan.intent,
                sub_queries=plan.sub_queries,
                refinement_iterations=int(state.get("refinement_iterations", 0)),
                generation_mode=gen_mode,
                quarantined_chunks=tuple(state.get("quarantined_chunks") or ()),
                answer=answer_text,
                refused=False,
                refusal_decision=refusal,
                routing_decision=decision,
                citations=verification.verified_citations,
                citation_verification=verification,
                claim_verification=claim_check,
                edition_warning=verification.edition_warning,
                egress_route=egress_route,
                contributing_namespaces=state.get("contributing_namespaces", ()),
                pipeline_trace=tuple(trace),
                contact_relay_profile=relay_profile,
                latency_ms=elapsed_ms,
            )

        self._record_audit(resp)
        return {
            **state,
            "citations": resp.citations,
            "citation_verification": verification,
            "claim_verification": claim_check,
            "pipeline_trace": trace,
            "response": resp,
        }

    def _node_finalize_refusal(self, state: RagGraphState) -> RagGraphState:
        decision = state["routing_decision"]
        refusal = state["refusal_decision"]
        plan = state["query_plan"]
        offline = bool(state.get("offline", False))
        elapsed_ms = round((time.perf_counter() - state["started_at"]) * 1000.0, 2)
        relay_profile = (
            self.privacy_directory.resolve_profile(
                namespace=decision.primary_namespace,
                requester_acl=decision.requester_acl,
            )
            if self.privacy_directory is not None
            else None
        )
        resp = RagResponse(
            query=state["query"],
            resolved_query=state["resolved_query"],
            response_id=state["response_id"],
            query_intent=plan.intent,
            sub_queries=plan.sub_queries,
            refinement_iterations=int(state.get("refinement_iterations", 0)),
            generation_mode="refused",
            quarantined_chunks=tuple(state.get("quarantined_chunks") or ()),
            answer=refusal.refusal_message,
            refused=True,
            refusal_decision=refusal,
            routing_decision=decision,
            citations=[],
            citation_verification=CitationVerificationResult(passed=True),
            claim_verification=ClaimVerificationResult(passed=True, reason="structured abstention"),
            edition_warning=None,
            egress_route="local" if offline else "none",
            contributing_namespaces=state.get("contributing_namespaces", ()),
            pipeline_trace=tuple(state.get("pipeline_trace") or ()),
            contact_relay_profile=relay_profile,
            latency_ms=elapsed_ms,
        )
        self._record_audit(resp)
        return {**state, "response": resp}

    def invoke(
        self,
        query: str,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        edition: str | None = None,
        sensitivity: str | None = None,
        preferred_route: str = "api",
        offline: bool = False,
        top_k: int = 5,
        live_tool_calls: list[tuple[str, dict[str, Any]]] | None = None,
        history: Sequence[dict[str, str]] | None = None,
    ) -> RagResponse:
        state: RagGraphState = {
            "response_id": f"rag_{uuid.uuid4().hex[:12]}",
            "started_at": time.perf_counter(),
            "query": query,
            "history": list(history or []),
            "requester_acl": str(
                requester_acl.value if isinstance(requester_acl, AccessLevel) else requester_acl
            ),
            "edition": edition,
            "sensitivity": sensitivity,
            "preferred_route": preferred_route,
            "offline": offline,
            "top_k": top_k,
            "live_tool_calls": live_tool_calls,
            "pipeline_trace": [],
        }

        state = self._node_validate_and_auth(state)
        state = self._node_plan_and_route(state)

        while True:
            state = self._node_retrieve_hybrid(state)
            state = self._node_sufficiency_and_security_gate(state)
            branch = self._should_refine(state)
            if branch == "refine":
                state["refinement_iterations"] = int(state.get("refinement_iterations", 0)) + 1
                continue
            if branch == "refuse":
                state = self._node_finalize_refusal(state)
                return state["response"]
            break

        state = self._node_synthesize_grounded(state)
        state = self._node_verify_claims_and_dlp(state)
        return state["response"]


def build_rag_graph(pipeline: RagPipeline):
    """Compile RagPipeline as a true 6-node stateful LangGraph StateGraph."""
    from langgraph.graph import END, START, StateGraph

    def init_and_validate(state: RagGraphState) -> dict[str, Any]:
        seeded: RagGraphState = {
            "response_id": state.get("response_id") or f"rag_{uuid.uuid4().hex[:12]}",
            "started_at": state.get("started_at") or time.perf_counter(),
            "pipeline_trace": list(state.get("pipeline_trace") or []),
            **state,
        }
        return dict(pipeline._node_validate_and_auth(seeded))

    def bump_refinement(state: RagGraphState) -> dict[str, Any]:
        return {"refinement_iterations": int(state.get("refinement_iterations", 0)) + 1}

    graph = StateGraph(RagGraphState)
    graph.add_node("validate_and_auth", init_and_validate)
    graph.add_node("plan_and_route", pipeline._node_plan_and_route)
    graph.add_node("retrieve_hybrid", pipeline._node_retrieve_hybrid)
    graph.add_node("sufficiency_and_security_gate", pipeline._node_sufficiency_and_security_gate)
    graph.add_node("bump_refinement", bump_refinement)
    graph.add_node("synthesize_grounded", pipeline._node_synthesize_grounded)
    graph.add_node("verify_claims_and_dlp", pipeline._node_verify_claims_and_dlp)
    graph.add_node("finalize_refusal", pipeline._node_finalize_refusal)

    graph.add_edge(START, "validate_and_auth")
    graph.add_edge("validate_and_auth", "plan_and_route")
    graph.add_edge("plan_and_route", "retrieve_hybrid")
    graph.add_edge("retrieve_hybrid", "sufficiency_and_security_gate")
    graph.add_conditional_edges(
        "sufficiency_and_security_gate",
        pipeline._should_refine,
        {
            "refine": "bump_refinement",
            "synthesize": "synthesize_grounded",
            "refuse": "finalize_refusal",
        },
    )
    graph.add_edge("bump_refinement", "retrieve_hybrid")
    graph.add_edge("synthesize_grounded", "verify_claims_and_dlp")
    graph.add_edge("verify_claims_and_dlp", END)
    graph.add_edge("finalize_refusal", END)
    return graph.compile()


__all__ = [
    "RagGraphState",
    "RagPipeline",
    "RagResponse",
    "build_rag_graph",
]
