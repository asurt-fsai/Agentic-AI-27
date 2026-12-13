"""Retrieve permitted knowledge and verify source spans before returning them."""

from fsai_agents.core.policy.sensitivity import find_sensitive_content
from fsai_agents.modules.rag_chatbot.citations import build_citations_from_chunks, verify_citations
from fsai_agents.modules.rag_chatbot.refusal import detect_untrusted_instructions, evaluate_refusal
from fsai_agents.modules.rag_chatbot.retrieval import HybridRetriever


def search_knowledge(retriever: HybridRetriever, query: str, namespace: str | None) -> dict:
    retrieved = retriever.retrieve(query, namespace=namespace)
    usable = [
        item
        for item in retrieved.chunks
        if not detect_untrusted_instructions(item.chunk.text)
        and not find_sensitive_content(item.chunk.text)
    ]
    decision = evaluate_refusal(query, usable, namespace=namespace)
    if decision.should_refuse:
        return {"status": "refused", "decision": decision.to_dict()}

    citations = build_citations_from_chunks(usable)
    verification = verify_citations(citations, [item.chunk for item in usable])
    return {
        "status": "grounded" if verification.passed else "refused",
        "citations": [citation.to_dict() for citation in citations] if verification.passed else [],
        "verification": verification.to_dict(),
    }
