from __future__ import annotations

import json
import mimetypes
import os
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fsai_agents.core.memory.ingest import ingest_manifest
from fsai_agents.core.memory.qdrant_store import normalize_requester_acl
from fsai_agents.core.policy.author_privacy import AuthorPrivacyDirectory, SqliteAuditLogStore
from fsai_agents.core.policy.sensitivity import AccessLevel
from fsai_agents.modules.rag_chatbot.feedback import FeedbackRecord, JsonlFeedbackStore
from fsai_agents.modules.rag_chatbot.graph import RagPipeline
from fsai_agents.modules.rag_chatbot.router import FSAI_NAMESPACES

STATIC_DIR = Path(__file__).resolve().parent / "static"


def parse_role_tokens(raw: str | None) -> dict[str, str]:
    """Parse 'team-internal:tok1,maintainer-only:tok2' into token -> role mapping."""
    token_to_role: dict[str, str] = {}
    if not raw:
        return token_to_role
    for pair in raw.split(","):
        cleaned = pair.strip()
        if ":" not in cleaned:
            continue
        role, token = cleaned.split(":", 1)
        norm_role = normalize_requester_acl(role)
        tok = token.strip()
        if tok:
            token_to_role[tok] = norm_role
    return token_to_role


class RagGuiService:
    """Shared backend controller for both FastAPI (Docker/CI) and stdlib HTTP (local) GUI."""

    def __init__(
        self,
        pipeline: RagPipeline,
        *,
        feedback_store: JsonlFeedbackStore | None = None,
        privacy_directory: AuthorPrivacyDirectory | None = None,
        audit_store: SqliteAuditLogStore | None = None,
        manifest_path: Path | None = None,
        base_dir: Path = Path("."),
        dev_role_switcher: bool = False,
        role_tokens: dict[str, str] | None = None,
        backend_label: str = "sqlite",
        use_llm: bool = False,
    ) -> None:
        self.pipeline = pipeline
        self.feedback_store = feedback_store or JsonlFeedbackStore(Path("data/rag_feedback.jsonl"))
        self.privacy_directory = (
            privacy_directory
            or pipeline.privacy_directory
            or AuthorPrivacyDirectory(inventory_path=pipeline.inventory_path)
        )
        self.audit_store = audit_store or pipeline.audit_store
        self.manifest_path = manifest_path
        self.base_dir = base_dir
        self.dev_role_switcher = dev_role_switcher
        self.role_tokens = dict(
            role_tokens
            if role_tokens is not None
            else parse_role_tokens(os.environ.get("FSAI_ROLE_TOKENS"))
        )
        self.backend_label = backend_label
        self.use_llm = use_llm

    def resolve_role(
        self,
        requested_role: str | None,
        *,
        auth_token: str | None = None,
    ) -> str:
        """Fail-closed role resolver: defaults to public unless dev mode or valid token."""
        if self.dev_role_switcher:
            return normalize_requester_acl(requested_role)
        if auth_token:
            cleaned = auth_token.strip()
            if cleaned.lower().startswith("bearer "):
                cleaned = cleaned[7:].strip()
            mapped = self.role_tokens.get(cleaned)
            if mapped is not None:
                return mapped
        return AccessLevel.PUBLIC.value

    def health(self, *, requester_acl: str = AccessLevel.PUBLIC.value) -> dict[str, Any]:
        corpus = self.corpus_summary(requester_acl=requester_acl)
        return {
            "status": "ok",
            "version": "2.0",
            "backend": self.backend_label,
            "use_llm": self.use_llm,
            "dev_role_switcher": self.dev_role_switcher,
            "namespaces": list(FSAI_NAMESPACES),
            "total_chunks_visible": corpus["total_chunks"],
        }

    def corpus_summary(self, *, requester_acl: str = AccessLevel.PUBLIC.value) -> dict[str, Any]:
        role = normalize_requester_acl(requester_acl)
        stats_fn = getattr(self.pipeline.store, "stats", None)
        if callable(stats_fn):
            data = dict(stats_fn(requester_acl=role))
            data["requester_acl"] = role
            return data

        # Fallback summary for JsonlChunkStore or QdrantChunkStore.
        from fsai_agents.modules.rag_chatbot.retrieval import filter_chunks_for_role

        all_chunks = self.pipeline.store.list_chunks()
        permitted = filter_chunks_for_role(all_chunks, requester_acl=role)
        ns_counts: dict[str, int] = {}
        src_map: dict[str, dict[str, Any]] = {}
        for chunk in permitted:
            meta = chunk.metadata
            ns_counts[meta.namespace] = ns_counts.get(meta.namespace, 0) + 1
            if meta.source_id not in src_map:
                src_map[meta.source_id] = {
                    "source_id": meta.source_id,
                    "title": meta.title,
                    "source_type": meta.source_type,
                    "sensitivity": meta.sensitivity,
                    "acl": meta.acl,
                    "edition": meta.edition,
                    "chunk_count": 0,
                }
            src_map[meta.source_id]["chunk_count"] += 1
        return {
            "backend": self.backend_label,
            "requester_acl": role,
            "total_chunks": len(permitted),
            "namespaces": dict(sorted(ns_counts.items())),
            "sources": [src_map[k] for k in sorted(src_map)],
        }

    def handle_query(
        self,
        payload: dict[str, Any],
        *,
        auth_token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        query = str(payload.get("query", "")).strip()
        if not query:
            return HTTPStatus.BAD_REQUEST, {"error": "query must not be empty"}
        effective_role = self.resolve_role(payload.get("role"), auth_token=auth_token)
        offline = bool(payload.get("offline", False))
        edition = payload.get("edition") or None
        top_k = max(1, min(12, int(payload.get("top_k", 5))))
        raw_history = payload.get("history")
        history = raw_history if isinstance(raw_history, list) else []
        resp = self.pipeline.invoke(
            query,
            requester_acl=effective_role,
            edition=edition,
            offline=offline,
            top_k=top_k,
            history=history,
        )
        return HTTPStatus.OK, resp.to_dict()

    def handle_feedback(
        self,
        payload: dict[str, Any],
        *,
        auth_token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        effective_role = self.resolve_role(payload.get("role"), auth_token=auth_token)
        record = FeedbackRecord.create(
            query=str(payload.get("query", "")),
            helpful=bool(payload.get("helpful", True)),
            requester_acl=effective_role,
            primary_namespace=str(payload.get("primary_namespace", "ns_rules_ops")),
            refused=bool(payload.get("refused", False)),
            cited_sources=list(payload.get("cited_sources", [])),
            comment=str(payload.get("comment", "")),
            response_id=str(payload.get("response_id", "")),
            category=str(payload.get("category", "general")),
        )
        self.feedback_store.append(record)
        return HTTPStatus.OK, {"ok": True, "record": record.to_dict()}

    def handle_contact_relay(
        self,
        payload: dict[str, Any],
        *,
        auth_token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        topic = str(payload.get("topic", "")).strip()
        message = str(payload.get("message", "")).strip()
        if not topic or not message:
            return HTTPStatus.BAD_REQUEST, {"error": "topic and message are required"}
        effective_role = self.resolve_role(payload.get("role"), auth_token=auth_token)
        req = self.privacy_directory.submit_relay_request(
            relay_id=str(payload.get("relay_id", "")),
            subteam=str(payload.get("subteam", "FS-AI Team")),
            topic=topic,
            message=message,
            requester_acl=effective_role,
        )
        return HTTPStatus.OK, {"ok": True, "relay_request": req.to_dict()}

    def handle_audit_list(
        self,
        *,
        requested_role: str | None = None,
        auth_token: str | None = None,
        limit: int = 40,
    ) -> tuple[int, dict[str, Any]]:
        effective_role = self.resolve_role(requested_role, auth_token=auth_token)
        if effective_role != AccessLevel.MAINTAINER_ONLY.value:
            return HTTPStatus.FORBIDDEN, {"error": "maintainer-only role required for audit logs"}
        if self.audit_store is None:
            return HTTPStatus.OK, {"events": []}
        events = [e.to_dict() for e in self.audit_store.list_recent(limit=limit)]
        return HTTPStatus.OK, {"events": events}

    def handle_ingest_reload(
        self,
        *,
        requested_role: str | None = None,
        auth_token: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        effective_role = self.resolve_role(requested_role, auth_token=auth_token)
        if effective_role != AccessLevel.MAINTAINER_ONLY.value:
            return HTTPStatus.FORBIDDEN, {"error": "maintainer-only role required to re-index"}
        if self.manifest_path is None or not self.manifest_path.exists():
            return HTTPStatus.BAD_REQUEST, {"error": "no manifest configured for reload"}
        summary = ingest_manifest(
            self.manifest_path,
            self.pipeline.store,
            base_dir=self.base_dir,
            incremental=True,
        )
        return HTTPStatus.OK, {
            "ok": True,
            "indexed_sources": summary.indexed_sources,
            "skipped_excluded": summary.skipped_excluded,
            "skipped_missing": summary.skipped_missing,
            "skipped_sensitive_content": summary.skipped_sensitive_content,
            "unchanged_files": summary.unchanged_files,
            "purged_stale_chunks": summary.purged_stale_chunks,
            "total_chunks": summary.total_chunks,
        }


def _safe_static_file(rel_name: str, static_dir: Path = STATIC_DIR) -> Path | None:
    clean = rel_name.lstrip("/")
    if not clean or ".." in clean or "\\" in clean:
        return None
    candidate = (static_dir / clean).resolve()
    root = static_dir.resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        return None
    if candidate.is_file():
        return candidate
    return None


def create_stdlib_server(
    service: RagGuiService,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    static_dir: Path = STATIC_DIR,
) -> ThreadingHTTPServer:
    """Create a zero-install threaded stdlib HTTP server hosting the Web GUI + REST API."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(int(status))
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path) -> None:
            ctype, _ = mimetypes.guess_type(str(path))
            data = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype or "application/octet-stream")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)

        def _auth_token(self) -> str | None:
            return self.headers.get("Authorization") or self.headers.get("X-FSAI-Role-Token")

        def _read_json_body(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8")) if raw.strip() else {}

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            role_hdr = self.headers.get("X-FSAI-Role")
            auth_tok = self._auth_token()

            if path in {"/", "/index.html"}:
                index_file = _safe_static_file("index.html", static_dir)
                if index_file is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "GUI index.html missing"})
                    return
                self._send_file(index_file)
                return

            if path.startswith("/static/"):
                asset = _safe_static_file(path.removeprefix("/static/"), static_dir)
                if asset is None:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": "asset not found"})
                    return
                self._send_file(asset)
                return

            if path == "/api/health":
                eff = service.resolve_role(role_hdr, auth_token=auth_tok)
                self._send_json(HTTPStatus.OK, service.health(requester_acl=eff))
                return

            if path == "/api/corpus":
                eff = service.resolve_role(role_hdr, auth_token=auth_tok)
                self._send_json(HTTPStatus.OK, service.corpus_summary(requester_acl=eff))
                return

            if path == "/api/audit":
                status, data = service.handle_audit_list(
                    requested_role=role_hdr,
                    auth_token=auth_tok,
                )
                self._send_json(status, data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            role_hdr = self.headers.get("X-FSAI-Role")
            auth_tok = self._auth_token()
            try:
                body = self._read_json_body()
            except json.JSONDecodeError as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON: {exc}"})
                return

            if path == "/api/query":
                status, data = service.handle_query(body, auth_token=auth_tok)
                self._send_json(status, data)
                return
            if path == "/api/feedback":
                status, data = service.handle_feedback(body, auth_token=auth_tok)
                self._send_json(status, data)
                return
            if path == "/api/contact-relay":
                status, data = service.handle_contact_relay(body, auth_token=auth_tok)
                self._send_json(status, data)
                return
            if path == "/api/ingest/reload":
                status, data = service.handle_ingest_reload(
                    requested_role=body.get("role") or role_hdr,
                    auth_token=auth_tok,
                )
                self._send_json(status, data)
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    return ThreadingHTTPServer((host, port), Handler)


def create_fastapi_app(service: RagGuiService, *, static_dir: Path = STATIC_DIR) -> Any:
    """Create a FastAPI ASGI application (for Docker/CI runtimes where FastAPI is installed)."""
    from fastapi import FastAPI, Request
    from fastapi.responses import FileResponse, JSONResponse
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="ASURT FS-AI RAG v2 API & GUI", version="2.0.0")
    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

    @app.get("/")
    def root() -> FileResponse:
        return FileResponse(str(static_dir / "index.html"))

    @app.get("/api/health")
    def health(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        eff = service.resolve_role(request.headers.get("X-FSAI-Role"), auth_token=tok)
        return JSONResponse(service.health(requester_acl=eff))

    @app.get("/api/corpus")
    def corpus(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        eff = service.resolve_role(request.headers.get("X-FSAI-Role"), auth_token=tok)
        return JSONResponse(service.corpus_summary(requester_acl=eff))

    @app.post("/api/query")
    async def query(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        body = await request.json()
        status, data = service.handle_query(body, auth_token=tok)
        return JSONResponse(data, status_code=int(status))

    @app.post("/api/feedback")
    async def feedback(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        body = await request.json()
        status, data = service.handle_feedback(body, auth_token=tok)
        return JSONResponse(data, status_code=int(status))

    @app.post("/api/contact-relay")
    async def contact_relay(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        body = await request.json()
        status, data = service.handle_contact_relay(body, auth_token=tok)
        return JSONResponse(data, status_code=int(status))

    @app.get("/api/audit")
    def audit(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        status, data = service.handle_audit_list(
            requested_role=request.headers.get("X-FSAI-Role"),
            auth_token=tok,
        )
        return JSONResponse(data, status_code=int(status))

    @app.post("/api/ingest/reload")
    async def reload_corpus(request: Request) -> JSONResponse:
        tok = request.headers.get("Authorization") or request.headers.get("X-FSAI-Role-Token")
        body = await request.json()
        status, data = service.handle_ingest_reload(
            requested_role=body.get("role") or request.headers.get("X-FSAI-Role"),
            auth_token=tok,
        )
        return JSONResponse(data, status_code=int(status))

    return app
