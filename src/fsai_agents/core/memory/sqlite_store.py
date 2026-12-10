from __future__ import annotations

import array
import json
import math
import re
import sqlite3
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fsai_agents.core.memory.embeddings import HashedNgramEmbedder, VectorEmbedder
from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_ROLE_ACLS: dict[str, tuple[str, ...]] = {
    AccessLevel.PUBLIC.value: (AccessLevel.PUBLIC.value,),
    AccessLevel.TEAM_INTERNAL.value: (
        AccessLevel.PUBLIC.value,
        AccessLevel.TEAM_INTERNAL.value,
    ),
    AccessLevel.MAINTAINER_ONLY.value: (
        AccessLevel.PUBLIC.value,
        AccessLevel.TEAM_INTERNAL.value,
        AccessLevel.MAINTAINER_ONLY.value,
    ),
}


def _allowed_acls(requester_acl: str | AccessLevel | None) -> tuple[str, ...]:
    if isinstance(requester_acl, AccessLevel):
        return _ROLE_ACLS[requester_acl.value]
    if isinstance(requester_acl, str):
        key = requester_acl.strip().lower()
        if key in _ROLE_ACLS:
            return _ROLE_ACLS[key]
    return _ROLE_ACLS[AccessLevel.PUBLIC.value]


def _pack_vector(vec: Sequence[float]) -> bytes:
    arr = array.array("f", (float(v) for v in vec))
    return arr.tobytes()


def _unpack_vector(blob: bytes | None) -> list[float]:
    if not blob:
        return []
    arr = array.array("f")
    arr.frombytes(blob)
    return list(arr)


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _chunk_searchable_text(chunk: DocumentChunk) -> str:
    meta = chunk.metadata
    parts = [chunk.text, meta.title, meta.heading_path, meta.clause_id, meta.symbol]
    return " ".join(part for part in parts if part)


def _row_to_chunk(row: sqlite3.Row) -> DocumentChunk:
    extra = json.loads(row["extra_json"]) if row["extra_json"] else {}
    if row["updated_at"] and "updated_at" not in extra:
        extra["updated_at"] = row["updated_at"]
    return DocumentChunk(
        chunk_id=row["chunk_id"],
        text=row["text"],
        metadata=ChunkMetadata(
            source_id=row["source_id"],
            source_type=row["source_type"],
            sensitivity=row["sensitivity"],
            acl=row["acl"],
            namespace=row["namespace"],
            file_path=row["file_path"],
            title=row["title"],
            edition=row["edition"],
            heading_path=row["heading_path"],
            symbol=row["symbol"],
            clause_id=row["clause_id"],
            page_number=row["page_number"],
            updated_at=row["updated_at"],
            doc_sha256=row["doc_sha256"],
            chunk_index=row["chunk_index"],
            parent_id=row["parent_id"],
            author_relay_id=row["author_relay_id"],
            extra=extra,
        ),
    )


class SqliteHybridChunkStore:
    """Zero-Docker trackside hybrid store: SQLite FTS5 BM25 + stored vectors + SQL ACLs."""

    def __init__(
        self,
        path: Path,
        *,
        vector_size: int = 128,
        embedder: VectorEmbedder | None = None,
    ) -> None:
        self.path = path
        self.vector_size = vector_size
        self.embedder: VectorEmbedder = embedder or HashedNgramEmbedder(dims=vector_size)
        self._lock = threading.Lock()
        self._fts_enabled = False
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path))
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    source_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    sensitivity TEXT NOT NULL,
                    acl TEXT NOT NULL,
                    namespace TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    edition TEXT NOT NULL DEFAULT '',
                    heading_path TEXT NOT NULL DEFAULT '',
                    symbol TEXT NOT NULL DEFAULT '',
                    clause_id TEXT NOT NULL DEFAULT '',
                    page_number INTEGER,
                    updated_at TEXT NOT NULL DEFAULT '',
                    doc_sha256 TEXT NOT NULL DEFAULT '',
                    chunk_index INTEGER NOT NULL DEFAULT 0,
                    parent_id TEXT NOT NULL DEFAULT '',
                    author_relay_id TEXT NOT NULL DEFAULT '',
                    extra_json TEXT NOT NULL DEFAULT '{}',
                    text TEXT NOT NULL,
                    embedding BLOB
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_acl_ns "
                "ON chunks (acl, sensitivity, namespace, source_id)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_file "
                "ON chunks (source_id, file_path)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS file_manifest (
                    source_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    doc_sha256 TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (source_id, file_path)
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                        chunk_id UNINDEXED,
                        searchable_text,
                        tokenize = 'unicode61'
                    )
                    """
                )
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False
            conn.commit()

    def upsert(
        self,
        chunks: list[DocumentChunk],
        *,
        vectors: list[list[float]] | None = None,
    ) -> int:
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

        now_iso = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock, self._connect() as conn:
            for chunk, vec in zip(chunks, point_vectors, strict=True):
                meta = chunk.metadata
                updated_at = meta.updated_at or str(meta.extra.get("updated_at") or now_iso)
                searchable = _chunk_searchable_text(chunk)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO chunks (
                        chunk_id, source_id, source_type, sensitivity, acl, namespace,
                        file_path, title, edition, heading_path, symbol, clause_id,
                        page_number, updated_at, doc_sha256, chunk_index, parent_id,
                        author_relay_id, extra_json, text, embedding
                    ) VALUES (
                        ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    )
                    """,
                    (
                        chunk.chunk_id,
                        meta.source_id,
                        meta.source_type,
                        meta.sensitivity,
                        meta.acl,
                        meta.namespace,
                        meta.file_path,
                        meta.title,
                        meta.edition,
                        meta.heading_path,
                        meta.symbol,
                        meta.clause_id,
                        meta.page_number,
                        updated_at,
                        meta.doc_sha256,
                        meta.chunk_index,
                        meta.parent_id,
                        meta.author_relay_id,
                        json.dumps(meta.extra, ensure_ascii=False),
                        chunk.text,
                        _pack_vector(vec),
                    ),
                )
                if self._fts_enabled:
                    conn.execute(
                        "DELETE FROM chunks_fts WHERE chunk_id = ?",
                        (chunk.chunk_id,),
                    )
                    conn.execute(
                        "INSERT INTO chunks_fts (chunk_id, searchable_text) VALUES (?, ?)",
                        (chunk.chunk_id, searchable),
                    )
                if meta.doc_sha256:
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO file_manifest (
                            source_id, file_path, doc_sha256, updated_at
                        ) VALUES (?, ?, ?, ?)
                        """,
                        (meta.source_id, meta.file_path, meta.doc_sha256, updated_at),
                    )
            conn.commit()
        return len(chunks)

    def delete_by_file(self, source_id: str, file_path: str) -> int:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id FROM chunks WHERE source_id = ? AND file_path = ?",
                (source_id, file_path),
            ).fetchall()
            chunk_ids = [r["chunk_id"] for r in rows]
            if chunk_ids:
                placeholders = ",".join("?" for _ in chunk_ids)
                conn.execute(
                    f"DELETE FROM chunks WHERE chunk_id IN ({placeholders})",
                    chunk_ids,
                )
                if self._fts_enabled:
                    conn.execute(
                        f"DELETE FROM chunks_fts WHERE chunk_id IN ({placeholders})",
                        chunk_ids,
                    )
            conn.execute(
                "DELETE FROM file_manifest WHERE source_id = ? AND file_path = ?",
                (source_id, file_path),
            )
            conn.commit()
        return len(chunk_ids)

    def get_file_hashes(self, source_id: str) -> dict[str, str]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT file_path, doc_sha256 FROM file_manifest WHERE source_id = ?",
                (source_id,),
            ).fetchall()
        return {row["file_path"]: row["doc_sha256"] for row in rows}

    def _build_where(
        self,
        *,
        requester_acl: str | AccessLevel | None,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        table_alias: str = "c",
    ) -> tuple[str, list[Any]]:
        allowed = _allowed_acls(requester_acl)
        placeholders = ",".join("?" for _ in allowed)
        clauses = [
            f"{table_alias}.acl IN ({placeholders})",
            f"{table_alias}.sensitivity != ?",
        ]
        params: list[Any] = [*allowed, SensitivityTag.EXCLUDED.value]

        if namespace is not None:
            if isinstance(namespace, str):
                if namespace:
                    clauses.append(f"{table_alias}.namespace = ?")
                    params.append(namespace)
            else:
                ns_vals = [ns for ns in namespace if ns]
                if ns_vals:
                    ns_ph = ",".join("?" for _ in ns_vals)
                    clauses.append(f"{table_alias}.namespace IN ({ns_ph})")
                    params.extend(ns_vals)
        if edition is not None:
            clauses.append(f"{table_alias}.edition = ?")
            params.append(edition)
        if sensitivity is not None:
            clauses.append(f"{table_alias}.sensitivity = ?")
            params.append(sensitivity)
        if source_id is not None:
            clauses.append(f"{table_alias}.source_id = ?")
            params.append(source_id)

        return " AND ".join(clauses), params

    def list_chunks(
        self,
        *,
        sensitivity: str | None = None,
        source_id: str | None = None,
        requester_acl: str | AccessLevel | None = None,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
    ) -> list[DocumentChunk]:
        role = requester_acl if requester_acl is not None else AccessLevel.MAINTAINER_ONLY.value
        where_sql, params = self._build_where(
            requester_acl=role,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT c.* FROM chunks c WHERE {where_sql}",
                params,
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def search_lexical(
        self,
        query: str,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        limit: int = 30,
    ) -> list[tuple[DocumentChunk, float]]:
        """Pre-retrieval ACL-filtered SQLite FTS5 BM25 lexical search."""
        tokens = [tok.lower() for tok in _FTS_TOKEN_RE.findall(query) if len(tok) >= 2]
        if not tokens or not self._fts_enabled:
            return []
        unique_tokens = list(dict.fromkeys(tokens))[:16]
        fts_query = " OR ".join(f'"{tok}"' for tok in unique_tokens)
        where_sql, params = self._build_where(
            requester_acl=requester_acl,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
            table_alias="c",
        )
        sql = (
            "SELECT c.*, bm25(chunks_fts) AS bm25_rank "
            "FROM chunks_fts "
            "JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id "
            f"WHERE chunks_fts MATCH ? AND {where_sql} "
            "ORDER BY bm25_rank ASC LIMIT ?"
        )
        with self._lock, self._connect() as conn:
            try:
                rows = conn.execute(sql, [fts_query, *params, max(1, limit)]).fetchall()
            except sqlite3.OperationalError:
                return []
        # SQLite bm25() is negative (more negative = better match); convert to positive score.
        return [(_row_to_chunk(row), max(0.0, -float(row["bm25_rank"]))) for row in rows]

    def search_dense(
        self,
        query: str | list[float],
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
        namespace: str | Sequence[str] | None = None,
        edition: str | None = None,
        sensitivity: str | None = None,
        source_id: str | None = None,
        limit: int = 30,
    ) -> list[tuple[DocumentChunk, float]]:
        """Pre-retrieval ACL-filtered cosine similarity search over stored chunk vectors."""
        query_vec = self.embedder.embed_query(query) if isinstance(query, str) else list(query)
        where_sql, params = self._build_where(
            requester_acl=requester_acl,
            namespace=namespace,
            edition=edition,
            sensitivity=sensitivity,
            source_id=source_id,
            table_alias="c",
        )
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                f"SELECT c.* FROM chunks c WHERE {where_sql}",
                params,
            ).fetchall()
        scored: list[tuple[DocumentChunk, float]] = []
        for row in rows:
            vec = _unpack_vector(row["embedding"])
            if not vec:
                continue
            scored.append((_row_to_chunk(row), _cosine(query_vec, vec)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[: max(1, limit)]

    def stats(
        self,
        *,
        requester_acl: str | AccessLevel | None = AccessLevel.PUBLIC.value,
    ) -> dict[str, Any]:
        """Return ACL-filtered corpus counts grouped by namespace and source_id."""
        where_sql, params = self._build_where(requester_acl=requester_acl, table_alias="c")
        with self._lock, self._connect() as conn:
            total = conn.execute(
                f"SELECT COUNT(*) AS cnt FROM chunks c WHERE {where_sql}",
                params,
            ).fetchone()["cnt"]
            ns_rows = conn.execute(
                f"SELECT namespace, COUNT(*) AS cnt FROM chunks c WHERE {where_sql} "
                "GROUP BY namespace ORDER BY namespace",
                params,
            ).fetchall()
            src_rows = conn.execute(
                f"SELECT source_id, title, source_type, sensitivity, acl, edition, "
                f"COUNT(*) AS cnt FROM chunks c WHERE {where_sql} "
                "GROUP BY source_id, title, source_type, sensitivity, acl, edition "
                "ORDER BY source_id",
                params,
            ).fetchall()
        return {
            "backend": "sqlite_fts5_hybrid",
            "fts5_enabled": self._fts_enabled,
            "total_chunks": int(total),
            "namespaces": {row["namespace"]: int(row["cnt"]) for row in ns_rows},
            "sources": [
                {
                    "source_id": row["source_id"],
                    "title": row["title"],
                    "source_type": row["source_type"],
                    "sensitivity": row["sensitivity"],
                    "acl": row["acl"],
                    "edition": row["edition"],
                    "chunk_count": int(row["cnt"]),
                }
                for row in src_rows
            ],
        }
