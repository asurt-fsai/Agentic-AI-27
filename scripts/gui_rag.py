"""Launch the ASURT FS-AI RAG v2 Web GUI (FastAPI if installed, stdlib HTTP fallback)."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory import (  # noqa: E402
    JsonlChunkStore,
    QdrantChunkStore,
    SqliteHybridChunkStore,
)
from fsai_agents.core.policy.author_privacy import (  # noqa: E402
    AuthorPrivacyDirectory,
    SqliteAuditLogStore,
)
from fsai_agents.modules.rag_chatbot import (  # noqa: E402
    GroundedExtractiveGenerator,
    JsonlFeedbackStore,
    ModelGatewayGenerator,
    RagPipeline,
)
from fsai_agents.modules.rag_chatbot.gui.server import (  # noqa: E402
    RagGuiService,
    create_stdlib_server,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="ASURT FS-AI RAG v2 Web GUI Server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host address.")
    parser.add_argument("--port", type=int, default=8765, help="Bind HTTP port.")
    parser.add_argument(
        "--backend",
        choices=("sqlite", "jsonl", "qdrant"),
        default="sqlite",
        help="Chunk store backend.",
    )
    parser.add_argument(
        "--db",
        default="data/rag_index.sqlite",
        help="Path to SQLite DB or JSONL chunk store.",
    )
    parser.add_argument("--qdrant-url", default=None, help="Qdrant URL override.")
    parser.add_argument("--collection", default="fsai_knowledge", help="Qdrant collection name.")
    parser.add_argument(
        "--manifest",
        default="configs/sources.json",
        help="Manifest path for maintainer-only live reloads.",
    )
    parser.add_argument(
        "--inventory",
        default="configs/module_inventory.json",
        help="Subteam inventory JSON for privacy-safe escalation.",
    )
    parser.add_argument(
        "--feedback-log",
        default="data/rag_feedback.jsonl",
        help="JSONL path for structured R23 feedback.",
    )
    parser.add_argument(
        "--audit-db",
        default="data/rag_audit.sqlite",
        help="SQLite path for immutable security/ACL audit logs.",
    )
    parser.add_argument(
        "--relay-log",
        default="data/contact_relay.jsonl",
        help="JSONL path for anonymized contact relay requests.",
    )
    parser.add_argument("--use-llm", action="store_true", help="Enable ModelGatewayGenerator.")
    parser.add_argument(
        "--dev-role-switcher",
        action="store_true",
        help="Allow switching ACL roles in local dev mode (disabled by default for security).",
    )
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the GUI automatically in the default web browser.",
    )
    args = parser.parse_args()

    if args.backend == "qdrant":
        store = QdrantChunkStore(base_url=args.qdrant_url, collection_name=args.collection)
    elif args.backend == "jsonl":
        store = JsonlChunkStore(Path(args.db))
    else:
        store = SqliteHybridChunkStore(Path(args.db))

    inv_path = Path(args.inventory) if args.inventory else None
    privacy_dir = AuthorPrivacyDirectory(
        inventory_path=inv_path,
        relay_store_path=Path(args.relay_log),
    )
    audit_store = SqliteAuditLogStore(Path(args.audit_db))
    generator = ModelGatewayGenerator() if args.use_llm else GroundedExtractiveGenerator()

    pipeline = RagPipeline(
        store,
        generator=generator,
        inventory_path=inv_path,
        privacy_directory=privacy_dir,
        audit_store=audit_store,
    )
    service = RagGuiService(
        pipeline,
        feedback_store=JsonlFeedbackStore(Path(args.feedback_log)),
        privacy_directory=privacy_dir,
        audit_store=audit_store,
        manifest_path=Path(args.manifest),
        base_dir=Path("."),
        dev_role_switcher=args.dev_role_switcher,
        backend_label=args.backend,
        use_llm=args.use_llm,
    )

    url = f"http://{args.host}:{args.port}"
    print(f"ASURT FS-AI RAG v2 Web GUI running at {url} (backend={args.backend})")
    if args.open_browser:
        webbrowser.open(url)

    server = create_stdlib_server(service, host=args.host, port=args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down ASURT FS-AI RAG v2 GUI server...")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
