from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Protocol

from fsai_agents.core.memory.models import DocumentChunk
from fsai_agents.core.memory.store import ChunkStore
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag

TOKEN_RE = re.compile(r"[a-z0-9_.\-]+", re.IGNORECASE)

FSAI_ACRONYMS: dict[str, str] = {
    "SLAM": "simultaneous localization and mapping",
    "PSI": "platform supervision integration",
    "DDT": "dynamic driving task",
    "ADS-DV": "autonomous driving system dedicated vehicle",
    "DOO": "down or out cone penalty",
    "OC": "off course penalty",
    "USS": "unsafe stop penalty",
    "EBS": "emergency braking system",
    "ASF": "autonomous system form",
    "ADR": "autonomous design report",
    "BPP": "business plan presentation",
    "VCU": "vehicle control unit",
}

ROLE_ALLOWED_ACLS: dict[str, frozenset[str]] = {
    AccessLevel.PUBLIC.value: frozenset({AccessLevel.PUBLIC.value}),
    AccessLevel.TEAM_INTERNAL.value: frozenset(
        {AccessLevel.PUBLIC.value, AccessLevel.TEAM_INTERNAL.value}
    ),
    AccessLevel.MAINTAINER_ONLY.value: frozenset(
        {
            AccessLevel.PUBLIC.value,
            AccessLevel.TEAM_INTERNAL.value,
            AccessLevel.MAINTAINER_ONLY.value,
        }
    ),
}


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric/clause tokenizer preserving clause IDs like IN2.2.2."""
    return [tok.lower() for tok in TOKEN_RE.findall(text)]


def expand_fsai_query(query: str) -> str:
    """Expand known FS-AI domain acronyms for improved keyword and dense recall."""
    expansions: list[str] = []
    upper_tokens = {tok.upper() for tok in TOKEN_RE.findall(query)}
    for acronym, expansion in FSAI_ACRONYMS.items():
        if acronym in upper_tokens:
            expansions.append(expansion)
    if not expansions:
        return query
    return f"{query} {' '.join(expansions)}"


def filter_chunks_for_role(
    chunks: list[DocumentChunk],
    *,
    requester_acl: str = AccessLevel.PUBLIC.value,
    namespace: str | None = None,
    edition: str | None = None,
    sensitivity: str | None = None,
) -> list[DocumentChunk]:
    """Enforce pre-retrieval ACL, sensitivity, namespace, and edition guards."""
    allowed_acls = ROLE_ALLOWED_ACLS.get(requester_acl, frozenset({AccessLevel.PUBLIC.value}))
    permitted: list[DocumentChunk] = []
    for chunk in chunks:
        meta = chunk.metadata
        if meta.sensitivity == SensitivityTag.EXCLUDED.value:
            continue
        if meta.acl not in allowed_acls:
            continue
        if namespace is not None and meta.namespace != namespace:
            continue
        if edition is not None and meta.edition != edition:
            continue
        if sensitivity is not None and meta.sensitivity != sensitivity:
            continue
        permitted.append(chunk)
    return permitted


def _chunk_searchable_text(chunk: DocumentChunk) -> str:
    meta = chunk.metadata
    parts = [chunk.text, meta.title, meta.heading_path, meta.clause_id, meta.symbol]
    return " ".join(part for part in parts if part)


def bm25_score_chunks(
    query: str,
    chunks: list[DocumentChunk],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[DocumentChunk, float]]:
    """Rank chunks using Okapi BM25 keyword relevance."""
    if not chunks:
        return []
    q_tokens = tokenize(query)
    if not q_tokens:
        return []

    doc_tokens = [tokenize(_chunk_searchable_text(chunk)) for chunk in chunks]
    doc_freqs: Counter[str] = Counter()
    for tokens in doc_tokens:
        doc_freqs.update(set(tokens))

    n_docs = len(chunks)
    avgdl = sum(len(t) for t in doc_tokens) / max(1, n_docs)

    scored: list[tuple[DocumentChunk, float]] = []
    for chunk, tokens in zip(chunks, doc_tokens, strict=True):
        if not tokens:
            continue
        tf_map = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in q_tokens:
            tf = tf_map.get(term, 0)
            if tf == 0:
                continue
            df = doc_freqs.get(term, 0)
            idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
            score += idf * ((tf * (k1 + 1.0)) / denom)
        if score > 0.0:
            scored.append((chunk, score))

    scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
    return scored


class Embedder(Protocol):
    """Embedding backend contract (e.g. BAAI/bge-m3 or deterministic test embedder)."""

    def embed_query(self, text: str) -> list[float]: ...

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...


class HashedNgramEmbedder:
    """Zero-dependency deterministic dense embedder for offline & CI unit tests."""

    def __init__(self, dims: int = 128) -> None:
        self.dims = dims

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dims
        tokens = tokenize(text)
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                for i in range(len(tok) - 2):
                    features.append(tok[i : i + 3])
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dims
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 0.0:
            return [v / norm for v in vec]
        return vec

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def reciprocal_rank_fusion(
    ranked_lists: list[list[str]],
    *,
    k: int = 60,
) -> dict[str, float]:
    """Fuse multiple ranked chunk_id lists via RRF: sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    for ranked in ranked_lists:
        for rank, chunk_id in enumerate(ranked, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (k + rank))
    return scores


@dataclass(frozen=True)
class ScoredChunk:
    """Chunk annotated with hybrid retrieval and rerank scores."""

    chunk: DocumentChunk
    bm25_score: float = 0.0
    dense_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0


class Reranker(Protocol):
    """Cross-encoder or lexical reranker protocol (BAAI/bge-reranker-v2-m3 in prod)."""

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]: ...


class LexicalOverlapReranker:
    """Deterministic zero-dependency reranker for offline & CI retrieval evaluation."""

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        top_k: int = 5,
    ) -> list[ScoredChunk]:
        q_tokens = set(tokenize(query))
        q_lower = query.lower()
        rescored: list[ScoredChunk] = []
        for item in candidates:
            chunk = item.chunk
            searchable = _chunk_searchable_text(chunk)
            c_tokens = set(tokenize(searchable))
            overlap = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            clause = chunk.metadata.clause_id.lower()
            clause_boost = 0.25 if clause and clause in q_lower else 0.0
            symbol = chunk.metadata.symbol.lower()
            symbol_boost = 0.15 if symbol and symbol in q_lower else 0.0
            raw = (0.65 * overlap) + (0.20 * max(0.0, item.dense_score))
            score = min(1.0, raw + clause_boost + symbol_boost)
            rescored.append(
                ScoredChunk(
                    chunk=chunk,
                    bm25_score=item.bm25_score,
                    dense_score=item.dense_score,
                    rrf_score=item.rrf_score,
                    rerank_score=round(score, 4),
                )
            )
        rescored.sort(key=lambda c: (-c.rerank_score, -c.rrf_score, c.chunk.chunk_id))
        return rescored[:top_k]


def u_shape_order(chunks: list[ScoredChunk]) -> list[ScoredChunk]:
    """Place highest-relevance chunks at prompt start and end (mitigates lost-in-middle)."""
    if len(chunks) <= 2:
        return list(chunks)
    front: list[ScoredChunk] = []
    back: list[ScoredChunk] = []
    for idx, chunk in enumerate(chunks):
        if idx % 2 == 0:
            front.append(chunk)
        else:
            back.append(chunk)
    back.reverse()
    return front + back


@dataclass(frozen=True)
class RetrievalResult:
    """Output of HybridRetriever containing ACL-filtered, fused, reranked chunks."""

    query: str
    expanded_query: str
    requester_acl: str
    total_candidates_after_acl: int
    chunks: list[ScoredChunk]


class HybridRetriever:
    """T070/T077 ACL-guarded BM25 + dense + RRF (k=60) + reranker pipeline."""

    def __init__(
        self,
        store: ChunkStore,
        *,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.store = store
        self.embedder = embedder or HashedNgramEmbedder()
        self.reranker = reranker or LexicalOverlapReranker()
        self.rrf_k = rrf_k

    def retrieve(
        self,
        query: str,
        *,
        requester_acl: str = AccessLevel.PUBLIC.value,
        namespace: str | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        candidate_k: int = 50,
        top_k: int = 5,
        apply_u_shape: bool = True,
    ) -> RetrievalResult:
        expanded = expand_fsai_query(query)
        all_chunks = self.store.list_chunks(sensitivity=sensitivity)
        permitted = filter_chunks_for_role(
            all_chunks,
            requester_acl=requester_acl,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
        )
        if not permitted:
            return RetrievalResult(
                query=query,
                expanded_query=expanded,
                requester_acl=requester_acl,
                total_candidates_after_acl=0,
                chunks=[],
            )

        bm25_ranked = bm25_score_chunks(expanded, permitted)[:candidate_k]
        bm25_map = {chunk.chunk_id: score for chunk, score in bm25_ranked}

        q_vec = self.embedder.embed_query(expanded)
        doc_vecs = self.embedder.embed_documents([_chunk_searchable_text(c) for c in permitted])
        dense_pairs = [
            (chunk, cosine_similarity(q_vec, vec))
            for chunk, vec in zip(permitted, doc_vecs, strict=True)
        ]
        dense_pairs.sort(key=lambda item: (-item[1], item[0].chunk_id))
        dense_ranked = dense_pairs[:candidate_k]
        dense_map = {chunk.chunk_id: score for chunk, score in dense_ranked}

        rrf_scores = reciprocal_rank_fusion(
            [
                [chunk.chunk_id for chunk, _ in bm25_ranked],
                [chunk.chunk_id for chunk, _ in dense_ranked],
            ],
            k=self.rrf_k,
        )

        by_id = {chunk.chunk_id: chunk for chunk in permitted}
        fused: list[ScoredChunk] = []
        for chunk_id, rrf_score in sorted(rrf_scores.items(), key=lambda x: (-x[1], x[0])):
            fused.append(
                ScoredChunk(
                    chunk=by_id[chunk_id],
                    bm25_score=round(bm25_map.get(chunk_id, 0.0), 4),
                    dense_score=round(dense_map.get(chunk_id, 0.0), 4),
                    rrf_score=round(rrf_score, 6),
                )
            )

        reranked = self.reranker.rerank(expanded, fused, top_k=top_k)
        ordered = u_shape_order(reranked) if apply_u_shape else reranked
        return RetrievalResult(
            query=query,
            expanded_query=expanded,
            requester_acl=requester_acl,
            total_candidates_after_acl=len(permitted),
            chunks=ordered,
        )
