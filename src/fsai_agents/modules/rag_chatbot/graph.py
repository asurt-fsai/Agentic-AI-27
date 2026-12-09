from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TypedDict

from fsai_agents.core.memory.store import ChunkStore
from fsai_agents.core.policy.sensitivity import AccessLevel
from fsai_agents.core.tools.registry import ToolRegistry
from fsai_agents.modules.rag_chatbot.citations import (
    CitationRecord,
    CitationVerificationResult,
    build_citations_from_chunks,
    verify_citations,
)
from fsai_agents.modules.rag_chatbot.refusal import RefusalDecision, evaluate_refusal
from fsai_agents.modules.rag_chatbot.retrieval import (
    Embedder,
    HybridRetriever,
    Reranker,
    ScoredChunk,
)
from fsai_agents.modules.rag_chatbot.router import IntentRouter, RoutingDecision
from fsai_agents.modules.rag_chatbot.synthesizer import (
    AnswerGenerator,
    CrossModuleRetriever,
    GroundedExtractiveGenerator,
    resolve_egress_route,
)


@dataclass(frozen=True)
class RagResponse:
    """Structured output of the end-to-end FS-AI RAG Chatbot pipeline."""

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

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "answer": self.answer,
            "refused": self.refused,
            "refusal_decision": self.refusal_decision.to_dict(),
            "routing_decision": {
                "primary_namespace": self.routing_decision.primary_namespace,
                "candidate_namespaces": list(self.routing_decision.candidate_namespaces),
                "cross_module": self.routing_decision.cross_module,
                "confidence": self.routing_decision.confidence,
                "matched_signals": {
                    k: list(v) for k, v in self.routing_decision.matched_signals.items()
                },
                "requester_acl": self.routing_decision.requester_acl,
                "allowed_acls": sorted(self.routing_decision.allowed_acls),
                "qdrant_filter": self.routing_decision.qdrant_filter,
            },
            "citations": [c.to_dict() for c in self.citations],
            "citation_verification": self.citation_verification.to_dict(),
            "edition_warning": self.edition_warning,
            "egress_route": self.egress_route,
            "contributing_namespaces": list(self.contributing_namespaces),
            "latency_ms": self.latency_ms,
        }


class RagGraphState(TypedDict, total=False):
    """State dictionary shared across LangGraph nodes when compiled via build_rag_graph()."""

    query: str
    requester_acl: str
    edition: str | None
    sensitivity: str | None
    preferred_route: str
    offline: bool
    top_k: int
    routing_decision: RoutingDecision
    chunks: list[ScoredChunk]
    contributing_namespaces: tuple[str, ...]
    refusal_decision: RefusalDecision
    egress_route: str
    answer: str
    citations: list[CitationRecord]
    citation_verification: CitationVerificationResult
    response: RagResponse


class _NoOpTracer:
    """Zero-dependency default tracer matching core.observability.tracing.NullTracer."""

    @contextmanager
    def span(self, name: str, as_type: str, input: Any = None):
        yield SimpleNamespace(update=lambda **kwargs: None)


class RagPipeline:
    """End-to-end ACL-guarded, citation-verified, traceable FS-AI RAG pipeline."""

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
        min_rerank_score: float = 0.25,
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
        self.min_rerank_score = min_rerank_score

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
    ) -> RagResponse:
        started = time.perf_counter()

        with self.tracer.span("rag.route_and_guard", as_type="span", input={"query": query}):
            decision = self.router.route(
                query,
                requester_acl=requester_acl,
                edition=edition,
                sensitivity=sensitivity,
            )

        with self.tracer.span(
            "rag.retrieve",
            as_type="retriever",
            input={
                "primary_namespace": decision.primary_namespace,
                "cross_module": decision.cross_module,
                "requester_acl": decision.requester_acl,
            },
        ):
            cross_res = self.cross_retriever.retrieve_for_decision(
                query,
                decision,
                edition=edition,
                sensitivity=sensitivity,
                top_k=top_k,
            )
            chunks = cross_res.retrieval.chunks

        with self.tracer.span("rag.refusal_gate", as_type="span", input={"chunks": len(chunks)}):
            refusal = evaluate_refusal(
                query,
                chunks,
                min_rerank_score=self.min_rerank_score,
                namespace=decision.primary_namespace,
                inventory_path=self.inventory_path,
            )

        if refusal.should_refuse:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            empty_verify = CitationVerificationResult(passed=True)
            return RagResponse(
                query=query,
                answer=refusal.refusal_message,
                refused=True,
                refusal_decision=refusal,
                routing_decision=decision,
                citations=[],
                citation_verification=empty_verify,
                edition_warning=None,
                egress_route="local" if offline else "none",
                contributing_namespaces=cross_res.contributing_namespaces,
                latency_ms=elapsed_ms,
            )

        egress_route = resolve_egress_route(
            chunks,
            preferred_route=preferred_route,
            offline=offline,
            strict_egress=False,
        )
        live_status = self.cross_retriever.fetch_live_status(live_tool_calls)

        with self.tracer.span(
            "rag.synthesize",
            as_type="generation",
            input={"egress_route": egress_route, "cross_module": decision.cross_module},
        ):
            answer_text = self.generator.generate(
                query,
                chunks,
                decision,
                route=egress_route,
                live_status=live_status,
            )

        with self.tracer.span("rag.verify_citations", as_type="span"):
            citations = build_citations_from_chunks(chunks)
            verification = verify_citations(citations, [item.chunk for item in chunks])

        if not verification.passed:
            elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
            fail_refusal = RefusalDecision(
                should_refuse=True,
                reason="citation verification failed on retrieved evidence",
                escalation_target=refusal.escalation_target,
                refusal_message=(
                    "Cannot confirm with verified citations; "
                    f"ask {refusal.escalation_target} or FS Question Database."
                ),
                top_score=refusal.top_score,
                injection_flagged_chunks=list(refusal.injection_flagged_chunks),
            )
            return RagResponse(
                query=query,
                answer=fail_refusal.refusal_message,
                refused=True,
                refusal_decision=fail_refusal,
                routing_decision=decision,
                citations=[],
                citation_verification=verification,
                edition_warning=verification.edition_warning,
                egress_route=egress_route,
                contributing_namespaces=cross_res.contributing_namespaces,
                latency_ms=elapsed_ms,
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
        return RagResponse(
            query=query,
            answer=answer_text,
            refused=False,
            refusal_decision=refusal,
            routing_decision=decision,
            citations=verification.verified_citations,
            citation_verification=verification,
            edition_warning=verification.edition_warning,
            egress_route=egress_route,
            contributing_namespaces=cross_res.contributing_namespaces,
            latency_ms=elapsed_ms,
        )


def build_rag_graph(pipeline: RagPipeline):
    """Compile RagPipeline as a LangGraph StateGraph (requires langgraph in runtime)."""
    from langgraph.graph import END, START, StateGraph

    def run_pipeline_node(state: RagGraphState) -> dict[str, Any]:
        resp = pipeline.invoke(
            state["query"],
            requester_acl=state.get("requester_acl", AccessLevel.PUBLIC.value),
            edition=state.get("edition"),
            sensitivity=state.get("sensitivity"),
            preferred_route=state.get("preferred_route", "api"),
            offline=bool(state.get("offline", False)),
            top_k=int(state.get("top_k", 5)),
        )
        return {
            "routing_decision": resp.routing_decision,
            "contributing_namespaces": resp.contributing_namespaces,
            "refusal_decision": resp.refusal_decision,
            "egress_route": resp.egress_route,
            "answer": resp.answer,
            "citations": resp.citations,
            "citation_verification": resp.citation_verification,
            "response": resp,
        }

    graph = StateGraph(RagGraphState)
    graph.add_node("rag_pipeline", run_pipeline_node)
    graph.add_edge(START, "rag_pipeline")
    graph.add_edge("rag_pipeline", END)
    return graph.compile()


__all__ = [
    "RagGraphState",
    "RagPipeline",
    "RagResponse",
    "build_rag_graph",
]
