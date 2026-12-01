from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from fsai_agents.core.memory.models import DocumentChunk
from fsai_agents.modules.rag_chatbot.retrieval import ScoredChunk

WHITESPACE_RE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class CitationRecord:
    """Required T073 / R10 citation fields for a grounded RAG claim."""

    source_id: str
    file_path: str
    edition: str
    updated_at: str
    quoted_span: str
    clause_id: str = ""
    heading_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CitationVerificationResult:
    """Outcome of T073 deterministic citation and span verification."""

    passed: bool
    verified_citations: list[CitationRecord] = field(default_factory=list)
    missing_fields: list[str] = field(default_factory=list)
    ungrounded_spans: list[str] = field(default_factory=list)
    edition_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_citations_from_chunks(
    scored_chunks: list[ScoredChunk],
    *,
    default_updated_at: str = "2026-11-26",
    max_span_chars: int = 180,
) -> list[CitationRecord]:
    """Construct verifiable CitationRecord objects directly from retrieved chunks."""
    citations: list[CitationRecord] = []
    for item in scored_chunks:
        chunk = item.chunk
        meta = chunk.metadata
        updated_at = str(meta.extra.get("updated_at") or default_updated_at)
        snippet = WHITESPACE_RE.sub(" ", chunk.text).strip()[:max_span_chars]
        citations.append(
            CitationRecord(
                source_id=meta.source_id,
                file_path=meta.file_path,
                edition=meta.edition,
                updated_at=updated_at,
                quoted_span=snippet,
                clause_id=meta.clause_id,
                heading_path=meta.heading_path,
            )
        )
    return citations


def verify_citations(
    citations: list[CitationRecord],
    retrieved_chunks: list[DocumentChunk],
    *,
    current_rulebook_edition: str = "FS2027",
) -> CitationVerificationResult:
    """Verify every citation has source/version/date and its quoted span is retrieved."""
    if not citations:
        return CitationVerificationResult(
            passed=False,
            missing_fields=["no citations provided"],
        )

    missing_fields: list[str] = []
    ungrounded_spans: list[str] = []
    verified: list[CitationRecord] = []
    edition_warning: str | None = None

    chunks_by_source: dict[str, list[str]] = {}
    for chunk in retrieved_chunks:
        norm_text = _normalize(chunk.text)
        chunks_by_source.setdefault(chunk.metadata.source_id, []).append(norm_text)
        chunks_by_source.setdefault(chunk.metadata.file_path, []).append(norm_text)

    for idx, cite in enumerate(citations):
        label = f"citation[{idx}]"
        if not cite.source_id and not cite.file_path:
            missing_fields.append(f"{label}: missing source_id/file_path")
        if not cite.edition:
            missing_fields.append(f"{label}: missing edition/version")
        if not cite.updated_at:
            missing_fields.append(f"{label}: missing updated_at date")
        if not cite.quoted_span.strip():
            missing_fields.append(f"{label}: missing quoted_span")

        if (
            cite.edition
            and "FS2026" in cite.edition.upper()
            and current_rulebook_edition not in cite.edition.upper()
        ):
            edition_warning = (
                f"Indexed rulebook edition is {cite.edition}; {current_rulebook_edition} rules "
                "not yet indexed."
            )

        norm_span = _normalize(cite.quoted_span)
        candidate_texts = chunks_by_source.get(cite.source_id, []) + chunks_by_source.get(
            cite.file_path, []
        )
        span_found = bool(norm_span) and any(norm_span in body for body in candidate_texts)
        if not span_found:
            ungrounded_spans.append(f"{label}: span not found in retrieved chunks")
        elif cite.edition and cite.updated_at and (cite.source_id or cite.file_path):
            verified.append(cite)

    passed = not missing_fields and not ungrounded_spans and len(verified) == len(citations)
    return CitationVerificationResult(
        passed=passed,
        verified_citations=verified,
        missing_fields=missing_fields,
        ungrounded_spans=ungrounded_spans,
        edition_warning=edition_warning,
    )
