from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from fsai_agents.core.memory.models import DocumentChunk
from fsai_agents.modules.rag_chatbot.retrieval import ScoredChunk, tokenize

WHITESPACE_RE = re.compile(r"\s+")
INLINE_CITATION_RE = re.compile(r"\[(\d+)\]")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _normalize(text: str) -> str:
    return WHITESPACE_RE.sub(" ", text).strip().lower()


def _best_supporting_span(chunk_text: str, query: str, max_span_chars: int) -> str:
    """Pick the highest query-overlap verbatim substring inside chunk_text."""
    compact = WHITESPACE_RE.sub(" ", chunk_text).strip()
    if not query.strip():
        return compact[:max_span_chars]

    # Strip situating header line "[Title | Heading]\n" when searching body sentences.
    body = chunk_text.split("\n", 1)[1] if "\n" in chunk_text else chunk_text
    q_tokens = set(tokenize(query))
    best_line = ""
    best_overlap = -1.0
    for segment in SENTENCE_SPLIT_RE.split(body):
        cand = WHITESPACE_RE.sub(" ", segment).strip()
        if len(cand) < 16:
            continue
        c_tokens = set(tokenize(cand))
        overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
        if overlap > best_overlap:
            best_overlap = overlap
            best_line = cand
    if best_line and best_overlap > 0.0:
        return best_line[:max_span_chars]
    return compact[:max_span_chars]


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
    page_number: int | None = None
    namespace: str = ""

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


@dataclass(frozen=True)
class ClaimVerificationResult:
    """Outcome of RAG v2 claim-level inline [n] citation grounding check on LLM answers."""

    passed: bool
    cited_indices: list[int] = field(default_factory=list)
    invalid_indices: list[int] = field(default_factory=list)
    uncited_answer: bool = False
    reason: str = "ok"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_citations_from_chunks(
    scored_chunks: list[ScoredChunk],
    *,
    query: str = "",
    default_updated_at: str = "2026-11-26",
    max_span_chars: int = 180,
) -> list[CitationRecord]:
    """Construct verifiable CitationRecord objects directly from retrieved chunks."""
    citations: list[CitationRecord] = []
    for item in scored_chunks:
        chunk = item.chunk
        meta = chunk.metadata
        updated_at = meta.updated_at or str(meta.extra.get("updated_at") or default_updated_at)
        edition = meta.edition or "unversioned"
        snippet = _best_supporting_span(chunk.text, query, max_span_chars)
        citations.append(
            CitationRecord(
                source_id=meta.source_id,
                file_path=meta.file_path,
                edition=edition,
                updated_at=updated_at,
                quoted_span=snippet,
                clause_id=meta.clause_id,
                heading_path=meta.heading_path,
                page_number=meta.page_number,
                namespace=meta.namespace,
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
        return CitationVerificationResult(passed=False, missing_fields=["no citations provided"])

    missing_fields: list[str] = []
    ungrounded_spans: list[str] = []
    verified: list[CitationRecord] = []
    edition_warning: str | None = None

    chunks_by_source: dict[str, list[str]] = {}
    rulebook_sources: set[str] = set()
    for chunk in retrieved_chunks:
        norm_text = _normalize(chunk.text)
        chunks_by_source.setdefault(chunk.metadata.source_id, []).append(norm_text)
        chunks_by_source.setdefault(chunk.metadata.file_path, []).append(norm_text)
        if chunk.metadata.source_type == "rulebook":
            rulebook_sources.add(chunk.metadata.source_id)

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

        ed_upper = cite.edition.upper()
        is_rulebook = not rulebook_sources or cite.source_id in rulebook_sources
        if (
            is_rulebook
            and ed_upper
            and "FS2026" in ed_upper
            and current_rulebook_edition not in ed_upper
        ):
            prefix = f"Indexed rulebook edition is {cite.edition};"
            edition_warning = f"{prefix} {current_rulebook_edition} rules not yet indexed."

        norm_span = _normalize(cite.quoted_span)
        by_id = chunks_by_source.get(cite.source_id, [])
        by_path = chunks_by_source.get(cite.file_path, [])
        candidate_texts = by_id + by_path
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


def verify_answer_grounding(
    answer_text: str,
    citations: list[CitationRecord],
    *,
    require_inline_markers: bool = False,
) -> ClaimVerificationResult:
    """Verify inline [n] markers in generated answer reference real retrieved citations."""
    raw_indices = [int(m) for m in INLINE_CITATION_RE.findall(answer_text)]
    unique_indices = list(dict.fromkeys(raw_indices))
    max_valid = len(citations)
    invalid = [idx for idx in unique_indices if idx < 1 or idx > max_valid]
    if invalid:
        return ClaimVerificationResult(
            passed=False,
            cited_indices=unique_indices,
            invalid_indices=invalid,
            uncited_answer=False,
            reason=f"answer references fabricated/out-of-range citation indices: {invalid}",
        )
    if require_inline_markers and not unique_indices:
        return ClaimVerificationResult(
            passed=False,
            cited_indices=[],
            invalid_indices=[],
            uncited_answer=True,
            reason="answer contains no inline [n] citations to verified sources",
        )
    return ClaimVerificationResult(
        passed=True,
        cited_indices=unique_indices,
        invalid_indices=[],
        uncited_answer=not bool(unique_indices),
        reason="inline citations verified against retrieved sources",
    )
