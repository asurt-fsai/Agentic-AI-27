"""Single-shot CLI and JSON-stdio interface for the ASURT FS-AI RAG v2 Chatbot."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory import (  # noqa: E402
    JsonlChunkStore,
    QdrantChunkStore,
    SqliteHybridChunkStore,
)
from fsai_agents.core.policy.sensitivity import AccessLevel  # noqa: E402
from fsai_agents.modules.rag_chatbot import (  # noqa: E402
    FeedbackRecord,
    GroundedExtractiveGenerator,
    JsonlFeedbackStore,
    ModelGatewayGenerator,
    RagPipeline,
)


def _build_pipeline(args: argparse.Namespace) -> RagPipeline:
    if args.backend == "qdrant":
        store = QdrantChunkStore(base_url=args.qdrant_url, collection_name=args.collection)
    elif args.backend == "sqlite":
        store = SqliteHybridChunkStore(Path(args.index))
    else:
        store = JsonlChunkStore(Path(args.index))

    generator = ModelGatewayGenerator() if args.use_llm else GroundedExtractiveGenerator()
    inv_path = Path(args.inventory) if args.inventory else None
    return RagPipeline(store, generator=generator, inventory_path=inv_path)


def _handle_stdio_request(
    raw: dict[str, Any],
    pipeline: RagPipeline,
    feedback_store: JsonlFeedbackStore,
    default_role: str,
    default_offline: bool,
) -> dict[str, Any]:
    req_type = str(raw.get("type", "query"))
    if req_type == "feedback":
        record = FeedbackRecord.create(
            query=str(raw.get("query", "")),
            helpful=bool(raw.get("helpful", True)),
            requester_acl=str(raw.get("role", default_role)),
            primary_namespace=str(raw.get("primary_namespace", "ns_rules_ops")),
            refused=bool(raw.get("refused", False)),
            cited_sources=list(raw.get("cited_sources", [])),
            comment=str(raw.get("comment", "")),
            response_id=str(raw.get("response_id", "")),
            category=str(raw.get("category", "general")),
        )
        feedback_store.append(record)
        return {"type": "feedback_ack", "ok": True, "query_hash": record.query_hash}

    query = str(raw.get("query", "")).strip()
    role = str(raw.get("role", default_role))
    offline = bool(raw.get("offline", default_offline))
    edition = raw.get("edition")
    top_k = int(raw.get("top_k", 5))
    history = raw.get("history") if isinstance(raw.get("history"), list) else None
    resp = pipeline.invoke(
        query,
        requester_acl=role,
        edition=edition,
        offline=offline,
        top_k=top_k,
        history=history,
    )
    payload = resp.to_dict()
    payload["type"] = "answer"
    return payload


def _run_json_stdio(
    pipeline: RagPipeline,
    feedback_store: JsonlFeedbackStore,
    default_role: str,
    default_offline: bool,
) -> int:
    if hasattr(sys.stdin, "reconfigure"):
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    while True:
        line = sys.stdin.readline()
        if not line:
            break
        stripped = line.strip()
        if not stripped:
            continue
        try:
            req = json.loads(stripped)
            out = _handle_stdio_request(
                req,
                pipeline,
                feedback_store,
                default_role,
                default_offline,
            )
        except Exception as exc:
            out = {"type": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(out, ensure_ascii=True) + "\n")
        sys.stdout.flush()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="ASURT FS-AI RAG v2 CLI.")
    parser.add_argument("--query", default=None, help="Single-shot question to answer.")
    parser.add_argument(
        "--json-stdio",
        action="store_true",
        help="Run NDJSON stdin/stdout automation mode.",
    )
    parser.add_argument(
        "--backend",
        choices=("sqlite", "jsonl", "qdrant"),
        default="sqlite",
        help="Chunk store backend.",
    )
    parser.add_argument(
        "--index",
        default="data/rag_index.sqlite",
        help="SQLite DB or JSONL chunk store path.",
    )
    parser.add_argument("--qdrant-url", default=None, help="Qdrant URL override.")
    parser.add_argument("--collection", default="fsai_knowledge", help="Qdrant collection name.")
    parser.add_argument(
        "--role",
        default=AccessLevel.PUBLIC.value,
        choices=(
            AccessLevel.PUBLIC.value,
            AccessLevel.TEAM_INTERNAL.value,
            AccessLevel.MAINTAINER_ONLY.value,
        ),
        help="Requester ACL role.",
    )
    parser.add_argument("--edition", default=None, help="Optional edition filter (e.g. FS2026-v1).")
    parser.add_argument("--offline", action="store_true", help="Force offline local-only mode.")
    parser.add_argument("--use-llm", action="store_true", help="Enable ModelGatewayGenerator.")
    parser.add_argument("--json", action="store_true", help="Print JSON output in single-shot.")
    parser.add_argument(
        "--inventory",
        default="configs/module_inventory.json",
        help="Module inventory path for escalation owners.",
    )
    parser.add_argument(
        "--feedback-log",
        default="data/rag_feedback.jsonl",
        help="JSONL path for R23 feedback logging.",
    )
    args = parser.parse_args()

    pipeline = _build_pipeline(args)
    feedback_store = JsonlFeedbackStore(Path(args.feedback_log))

    if args.json_stdio:
        return _run_json_stdio(pipeline, feedback_store, args.role, args.offline)

    if not args.query:
        parser.error("Provide --query for single-shot mode or --json-stdio for automation mode.")

    resp = pipeline.invoke(
        args.query,
        requester_acl=args.role,
        edition=args.edition,
        offline=args.offline,
    )
    if args.json:
        print(json.dumps(resp.to_dict(), indent=2, ensure_ascii=False))
        return 0

    ns = resp.routing_decision.primary_namespace
    role = resp.routing_decision.requester_acl
    print(f"[{ns} | intent={resp.query_intent} | role={role} | route={resp.egress_route}]")
    if resp.edition_warning:
        print(f"WARNING: {resp.edition_warning}")
    print(resp.answer)
    if resp.citations:
        print("\nCitations:")
        for idx, cit in enumerate(resp.citations, start=1):
            clause = f" ({cit.clause_id})" if cit.clause_id else ""
            meta = f"{cit.file_path} | {cit.edition} | updated {cit.updated_at}"
            print(f"  [{idx}] {cit.source_id}{clause} | {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
