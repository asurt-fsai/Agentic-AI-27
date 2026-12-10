from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from typing import Any

from fsai_agents.core.memory.embeddings import HashedNgramEmbedder, VectorEmbedder
from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag

DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_QDRANT_COLLECTION = "fsai_knowledge"
DEFAULT_UPSERT_BATCH_SIZE = 64
QDRANT_PAYLOAD_INDEX_FIELDS: tuple[str, ...] = (
    "acl",
    "sensitivity",
    "namespace",
    "edition",
    "source_id",
)

_PUBLIC_ACLS = frozenset({AccessLevel.PUBLIC.value})
_TEAM_ACLS = frozenset({AccessLevel.PUBLIC.value, AccessLevel.TEAM_INTERNAL.value})
_MAINTAINER_ACLS = _TEAM_ACLS | {AccessLevel.MAINTAINER_ONLY.value}

ROLE_ALLOWED_ACLS: dict[str, frozenset[str]] = {
    AccessLevel.PUBLIC.value: _PUBLIC_ACLS,
    AccessLevel.TEAM_INTERNAL.value: _TEAM_ACLS,
    AccessLevel.MAINTAINER_ONLY.value: _MAINTAINER_ACLS,
}

QdrantTransport = Callable[[str, str, dict[str, Any] | None], dict[str, Any]]
_DeterministicHashEmbedder = HashedNgramEmbedder


def normalize_requester_acl(requester_acl: str | AccessLevel | None) -> str:
    """Fail-closed role normalization: unknown or invalid roles downgrade to 'public'."""
    if isinstance(requester_acl, AccessLevel):
        return requester_acl.value
    if isinstance(requester_acl, str):
        candidate = requester_acl.strip().lower()
        if candidate in ROLE_ALLOWED_ACLS:
            return candidate
    return AccessLevel.PUBLIC.value


def allowed_acls_for_role(requester_acl: str | AccessLevel | None) -> frozenset[str]:
    """Return the exact ACL tiers permitted for a requester role (fail-closed)."""
    normalized = normalize_requester_acl(requester_acl)
    return ROLE_ALLOWED_ACLS[normalized]


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUIDv5 Qdrant point ID from a chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"fsai-chunk:{chunk_id}"))


def build_qdrant_acl_filter(
    requester_acl: str | AccessLevel | None,
    *,
    namespace: str | Sequence[str] | None = None,
    edition: str | None = None,
    sensitivity: str | None = None,
    source_id: str | None = None,
) -> dict[str, Any]:
    """Build a Qdrant pre-retrieval payload filter enforcing ACL and sensitivity rules."""
    allowed = sorted(allowed_acls_for_role(requester_acl))
    must: list[dict[str, Any]] = [
        {"key": "acl", "match": {"any": allowed}},
    ]
    if namespace is not None:
        if isinstance(namespace, str):
            if namespace:
                must.append({"key": "namespace", "match": {"value": namespace}})
        else:
            ns_values = [ns for ns in namespace if ns]
            if len(ns_values) == 1:
                must.append({"key": "namespace", "match": {"value": ns_values[0]}})
            elif ns_values:
                must.append({"key": "namespace", "match": {"any": ns_values}})
    if edition is not None:
        must.append({"key": "edition", "match": {"value": edition}})
    if sensitivity is not None:
        must.append({"key": "sensitivity", "match": {"value": sensitivity}})
    if source_id is not None:
        must.append({"key": "source_id", "match": {"value": source_id}})

    return {
        "must": must,
        "must_not": [
            {"key": "sensitivity", "match": {"value": SensitivityTag.EXCLUDED.value}},
        ],
    }


def _chunk_searchable_text(chunk: DocumentChunk) -> str:
    meta = chunk.metadata
    parts = [chunk.text, meta.title, meta.heading_path, meta.clause_id, meta.symbol]
    return " ".join(part for part in parts if part)


def _chunk_to_payload(chunk: DocumentChunk) -> dict[str, Any]:
    meta = chunk.metadata
    now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
    updated_at = meta.updated_at or str(meta.extra.get("updated_at") or now_iso)
    return {
        "chunk_id": chunk.chunk_id,
        "text": chunk.text,
        "source_id": meta.source_id,
        "source_type": meta.source_type,
        "sensitivity": meta.sensitivity,
        "acl": meta.acl,
        "namespace": meta.namespace,
        "file_path": meta.file_path,
        "title": meta.title,
        "edition": meta.edition,
        "heading_path": meta.heading_path,
        "symbol": meta.symbol,
        "clause_id": meta.clause_id,
        "page_number": meta.page_number,
        "doc_sha256": meta.doc_sha256,
        "chunk_index": meta.chunk_index,
        "parent_id": meta.parent_id,
        "author_relay_id": meta.author_relay_id,
        "updated_at": updated_at,
        "extra": dict(meta.extra),
    }


def _payload_to_chunk(payload: dict[str, Any]) -> DocumentChunk:
    extra = dict(payload.get("extra") or {})
    if "updated_at" in payload and "updated_at" not in extra:
        extra["updated_at"] = str(payload["updated_at"])
    return DocumentChunk(
        chunk_id=str(payload["chunk_id"]),
        text=str(payload["text"]),
        metadata=ChunkMetadata(
            source_id=str(payload["source_id"]),
            source_type=payload["source_type"],
            sensitivity=str(payload["sensitivity"]),
            acl=str(payload["acl"]),
            namespace=str(payload["namespace"]),
            file_path=str(payload["file_path"]),
            title=str(payload["title"]),
            edition=str(payload.get("edition", "")),
            heading_path=str(payload.get("heading_path", "")),
            symbol=str(payload.get("symbol", "")),
            clause_id=str(payload.get("clause_id", "")),
            page_number=payload.get("page_number"),
            updated_at=str(payload.get("updated_at", "")),
            doc_sha256=str(payload.get("doc_sha256", "")),
            chunk_index=int(payload.get("chunk_index", 0)),
            parent_id=str(payload.get("parent_id", "")),
            author_relay_id=str(payload.get("author_relay_id", "")),
            extra=extra,
        ),
    )


class QdrantChunkStore:
    """Zero-dependency Qdrant HTTP REST ChunkStore with pre-retrieval ACL filtering."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        collection_name: str = DEFAULT_QDRANT_COLLECTION,
        vector_size: int = 128,
        embedder: VectorEmbedder | None = None,
        transport: QdrantTransport | None = None,
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        batch_size: int = DEFAULT_UPSERT_BATCH_SIZE,
    ) -> None:
        raw_url = base_url or os.environ.get("QDRANT_URL") or DEFAULT_QDRANT_URL
        self.base_url = raw_url.rstrip("/")
        self.collection_name = collection_name
        self.vector_size = vector_size
        self.embedder: VectorEmbedder = embedder or HashedNgramEmbedder(dims=vector_size)
        self._transport = transport or self._urllib_transport
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self.batch_size = max(1, batch_size)

    def _urllib_transport(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["api-key"] = self.api_key
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Qdrant HTTP {exc.code} on {method} {url}: {body}") from exc

    def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        clean_path = path.lstrip("/")
        url = f"{self.base_url}/{clean_path}"
        return self._transport(method, url, payload)

    def ensure_collection(self) -> dict[str, Any]:
        """Idempotently create the cosine collection and required keyword payload indexes."""
        collection_path = f"collections/{self.collection_name}"
        vectors_cfg = {"vectors": {"size": self.vector_size, "distance": "Cosine"}}
        try:
            collection_resp = self._request("PUT", collection_path, vectors_cfg)
        except RuntimeError as exc:
            if "HTTP 409" in str(exc) or "already exists" in str(exc).lower():
                collection_resp = {"status": "exists"}
            else:
                raise
        indexed_fields: list[str] = []
        for field_name in QDRANT_PAYLOAD_INDEX_FIELDS:
            self._request(
                "PUT",
                f"{collection_path}/index",
                {
                    "field_name": field_name,
                    "field_schema": "keyword",
                },
            )
            indexed_fields.append(field_name)
        return {
            "collection": self.collection_name,
            "vector_size": self.vector_size,
            "indexed_fields": indexed_fields,
            "response": collection_resp,
        }

    def upsert(
        self,
        chunks: list[DocumentChunk],
        *,
        vectors: list[list[float]] | None = None,
    ) -> int:
        """Upsert non-excluded chunks in batches using deterministic UUIDv5 point IDs."""
        for chunk in chunks:
            if chunk.metadata.sensitivity == SensitivityTag.EXCLUDED.value:
                msg = f"Chunk {chunk.chunk_id!r} is tagged 'excluded' and cannot be indexed."
                raise PermissionError(msg)
        if not chunks:
            return 0

        if vectors is not None:
            if len(vectors) != len(chunks):
                raise ValueError("vectors length must match chunks length")
            point_vectors = vectors
        else:
            texts = [_chunk_searchable_text(chunk) for chunk in chunks]
            point_vectors = self.embedder.embed_documents(texts)

        points: list[dict[str, Any]] = []
        for chunk, vec in zip(chunks, point_vectors, strict=True):
            if len(vec) != self.vector_size:
                prefix = f"Vector dimension {len(vec)} does not match collection"
                raise ValueError(f"{prefix} vector_size {self.vector_size}")
            points.append(
                {
                    "id": chunk_point_id(chunk.chunk_id),
                    "vector": vec,
                    "payload": _chunk_to_payload(chunk),
                }
            )

        for start in range(0, len(points), self.batch_size):
            batch = points[start : start + self.batch_size]
            self._request(
                "PUT",
                f"collections/{self.collection_name}/points?wait=true",
                {"points": batch},
            )
        return len(points)

    def delete_by_file(self, source_id: str, file_path: str) -> int:
        """Delete stale points for a modified/removed file by payload filter."""
        body = {
            "filter": {
                "must": [
                    {"key": "source_id", "match": {"value": source_id}},
                    {"key": "file_path", "match": {"value": file_path}},
                ]
            }
        }
        try:
            self._request(
                "POST",
                f"collections/{self.collection_name}/points/delete?wait=true",
                body,
            )
            return 1
        except (RuntimeError, ValueError):
            return 0

    def _scroll(
        self,
        *,
        qdrant_filter: dict[str, Any],
        limit: int = 256,
    ) -> list[DocumentChunk]:
        chunks: list[DocumentChunk] = []
        offset: Any = None
        while True:
            body: dict[str, Any] = {
                "filter": qdrant_filter,
                "limit": limit,
                "with_payload": True,
                "with_vector": False,
            }
            if offset is not None:
                body["offset"] = offset
            resp = self._request(
                "POST",
                f"collections/{self.collection_name}/points/scroll",
                body,
            )
            result = resp.get("result", {})
            points = result.get("points", [])
            for point in points:
                payload = point.get("payload")
                if payload:
                    chunks.append(_payload_to_chunk(payload))
            offset = result.get("next_page_offset")
            if offset is None or not points:
                break
        return chunks

    def list_chunks(
        self,
        *,
        sensitivity: str | None = None,
        source_id: str | None = None,
        requester_acl: str | AccessLevel | None = None,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
    ) -> list[DocumentChunk]:
        """List chunks via Qdrant scroll, always excluding SensitivityTag.EXCLUDED."""
        role = requester_acl if requester_acl is not None else AccessLevel.MAINTAINER_ONLY.value
        qdrant_filter = build_qdrant_acl_filter(
            role,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        return self._scroll(qdrant_filter=qdrant_filter)

    def query_for_role(
        self,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        limit: int = 256,
    ) -> list[DocumentChunk]:
        """Scroll chunks permitted for requester_acl using server-side Qdrant payload filtering."""
        qdrant_filter = build_qdrant_acl_filter(
            requester_acl,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        return self._scroll(qdrant_filter=qdrant_filter, limit=limit)

    def search_dense(
        self,
        query: str | list[float],
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        limit: int = 10,
        score_threshold: float | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """Run dense vector search with server-side pre-retrieval ACL & metadata filters."""
        if isinstance(query, str):
            query_vector = self.embedder.embed_query(query)
        else:
            query_vector = list(query)
        if len(query_vector) != self.vector_size:
            prefix = f"Query vector dimension {len(query_vector)} does not match collection"
            raise ValueError(f"{prefix} vector_size {self.vector_size}")
        qdrant_filter = build_qdrant_acl_filter(
            requester_acl,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        body: dict[str, Any] = {
            "vector": query_vector,
            "limit": limit,
            "with_payload": True,
            "filter": qdrant_filter,
        }
        if score_threshold is not None:
            body["score_threshold"] = score_threshold
        resp = self._request(
            "POST",
            f"collections/{self.collection_name}/points/search",
            body,
        )
        hits: list[tuple[DocumentChunk, float]] = []
        for item in resp.get("result", []):
            payload = item.get("payload")
            if payload:
                hits.append((_payload_to_chunk(payload), float(item.get("score", 0.0))))
        return hits
