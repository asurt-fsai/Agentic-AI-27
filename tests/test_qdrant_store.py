import math
import sys
import unittest
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk  # noqa: E402
from fsai_agents.core.memory.qdrant_store import (  # noqa: E402
    QDRANT_PAYLOAD_INDEX_FIELDS,
    QdrantChunkStore,
    build_qdrant_acl_filter,
    chunk_point_id,
)
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag  # noqa: E402
from fsai_agents.modules.rag_chatbot.citations import build_citations_from_chunks  # noqa: E402
from fsai_agents.modules.rag_chatbot.retrieval import ScoredChunk  # noqa: E402


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _match_condition(payload: dict[str, Any], cond: dict[str, Any]) -> bool:
    key = cond["key"]
    match = cond["match"]
    value = payload.get(key)
    if "value" in match:
        return value == match["value"]
    if "any" in match:
        return value in match["any"]
    return False


def _matches_filter(payload: dict[str, Any], qdrant_filter: dict[str, Any] | None) -> bool:
    if not qdrant_filter:
        return True
    for cond in qdrant_filter.get("must", []):
        if not _match_condition(payload, cond):
            return False
    for cond in qdrant_filter.get("must_not", []):
        if _match_condition(payload, cond):
            return False
    return True


class FakeQdrantServer:
    """In-memory Qdrant REST transport for deterministic offline & CI testing."""

    def __init__(self) -> None:
        self.collections: dict[str, dict[str, Any]] = {}
        self.payload_indexes: dict[str, dict[str, str]] = {}
        self.points: dict[str, dict[str, dict[str, Any]]] = {}
        self.requests: list[tuple[str, str, dict[str, Any] | None]] = []

    def __call__(
        self,
        method: str,
        url: str,
        payload: dict[str, Any] | None,
    ) -> dict[str, Any]:
        self.requests.append((method, url, payload))
        path = urlparse(url).path.strip("/")
        parts = path.split("/")
        assert parts[0] == "collections"
        collection = parts[1]

        if len(parts) == 2 and method == "PUT":
            self.collections[collection] = dict(payload or {})
            self.payload_indexes.setdefault(collection, {})
            self.points.setdefault(collection, {})
            return {"status": "ok", "result": True}

        if len(parts) == 3 and parts[2] == "index" and method == "PUT":
            assert payload is not None
            self.payload_indexes.setdefault(collection, {})[payload["field_name"]] = payload[
                "field_schema"
            ]
            return {"status": "ok", "result": {"status": "acknowledged"}}

        if len(parts) == 3 and parts[2] == "points" and method == "PUT":
            assert payload is not None
            col_points = self.points.setdefault(collection, {})
            for pt in payload["points"]:
                col_points[pt["id"]] = pt
            return {"status": "ok", "result": {"status": "completed"}}

        if len(parts) == 4 and parts[2] == "points" and parts[3] == "scroll" and method == "POST":
            assert payload is not None
            qdrant_filter = payload.get("filter")
            limit = int(payload.get("limit", 100))
            matched = [
                {"id": pt["id"], "payload": pt["payload"]}
                for pt in self.points.get(collection, {}).values()
                if _matches_filter(pt["payload"], qdrant_filter)
            ]
            return {"status": "ok", "result": {"points": matched[:limit], "next_page_offset": None}}

        if len(parts) == 4 and parts[2] == "points" and parts[3] == "search" and method == "POST":
            assert payload is not None
            qdrant_filter = payload.get("filter")
            q_vec = payload["vector"]
            limit = int(payload.get("limit", 10))
            threshold = payload.get("score_threshold")
            scored = []
            for pt in self.points.get(collection, {}).values():
                if not _matches_filter(pt["payload"], qdrant_filter):
                    continue
                score = _cosine(q_vec, pt["vector"])
                if threshold is not None and score < float(threshold):
                    continue
                scored.append({"id": pt["id"], "score": score, "payload": pt["payload"]})
            scored.sort(key=lambda item: (-item["score"], item["id"]))
            return {"status": "ok", "result": scored[:limit]}

        raise AssertionError(f"Unhandled fake Qdrant request: {method} {url}")


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    acl: str = AccessLevel.PUBLIC.value,
    sensitivity: str = SensitivityTag.API_OK.value,
    namespace: str = "ns_rules_ops",
    edition: str = "FS2026-v1",
    source_id: str = "fs-ai-2026-rules-v1",
    clause_id: str = "",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_id=source_id,
            source_type="rulebook",
            sensitivity=sensitivity,
            acl=acl,
            namespace=namespace,
            file_path=f"data/{source_id}.md",
            title=f"Doc {source_id}",
            edition=edition,
            clause_id=clause_id,
            extra={"updated_at": "2026-12-01"},
        ),
    )


class TestQdrantChunkStore(unittest.TestCase):
    def test_ensure_collection_and_payload_indexes(self) -> None:
        server = FakeQdrantServer()
        store = QdrantChunkStore(
            base_url="http://fake-qdrant:6333",
            collection_name="fsai_test",
            vector_size=64,
            transport=server,
        )
        summary = store.ensure_collection()
        self.assertEqual(summary["collection"], "fsai_test")
        self.assertEqual(summary["vector_size"], 64)
        self.assertEqual(server.collections["fsai_test"]["vectors"]["distance"], "Cosine")
        self.assertEqual(server.collections["fsai_test"]["vectors"]["size"], 64)
        for field_name in QDRANT_PAYLOAD_INDEX_FIELDS:
            self.assertEqual(server.payload_indexes["fsai_test"][field_name], "keyword")

    def test_upsert_rejects_excluded_and_is_idempotent(self) -> None:
        server = FakeQdrantServer()
        store = QdrantChunkStore(
            base_url="http://fake-qdrant:6333",
            collection_name="fsai_test",
            vector_size=64,
            transport=server,
        )
        store.ensure_collection()

        excluded_chunk = _make_chunk(
            "c_excluded",
            "Private phone numbers and survey data.",
            sensitivity=SensitivityTag.EXCLUDED.value,
            acl=AccessLevel.MAINTAINER_ONLY.value,
        )
        with self.assertRaises(PermissionError):
            store.upsert([excluded_chunk])
        self.assertEqual(len(server.points["fsai_test"]), 0)

        chunk_v1 = _make_chunk(
            "c_rule_1",
            "IN2.2.2 Static Inspection A version 1",
            clause_id="IN2.2.2",
        )
        chunk_v2 = _make_chunk(
            "c_rule_1",
            "IN2.2.2 Static Inspection A version 2",
            clause_id="IN2.2.2",
        )
        self.assertEqual(store.upsert([chunk_v1]), 1)
        self.assertEqual(store.upsert([chunk_v2]), 1)

        point_id = chunk_point_id("c_rule_1")
        self.assertEqual(list(server.points["fsai_test"].keys()), [point_id])
        stored_payload = server.points["fsai_test"][point_id]["payload"]
        self.assertEqual(stored_payload["text"], "IN2.2.2 Static Inspection A version 2")
        self.assertEqual(stored_payload["clause_id"], "IN2.2.2")
        self.assertEqual(stored_payload["updated_at"], "2026-12-01")

    def test_three_role_pre_retrieval_acl_leakage(self) -> None:
        server = FakeQdrantServer()
        store = QdrantChunkStore(
            base_url="http://fake-qdrant:6333",
            collection_name="fsai_acl",
            vector_size=64,
            transport=server,
        )
        store.ensure_collection()
        store.upsert(
            [
                _make_chunk(
                    "c_public",
                    "FS-AI EBS brake test specification and calibration baseline.",
                    acl=AccessLevel.PUBLIC.value,
                    namespace="ns_rules_ops",
                ),
                _make_chunk(
                    "c_team",
                    "Internal ADS-DV EBS calibration CAN heartbeat specification.",
                    acl=AccessLevel.TEAM_INTERNAL.value,
                    namespace="ns_psi",
                ),
                _make_chunk(
                    "c_maint",
                    "Maintainer-only EBS calibration signing key rotation procedure.",
                    acl=AccessLevel.MAINTAINER_ONLY.value,
                    namespace="ns_agentic_ai",
                ),
            ]
        )

        # Public role sees ONLY public chunks before retrieval & citations
        pub_hits = store.search_dense("EBS calibration", requester_acl=AccessLevel.PUBLIC.value)
        self.assertEqual({c.chunk_id for c, _ in pub_hits}, {"c_public"})
        pub_citations = build_citations_from_chunks([ScoredChunk(chunk=c) for c, _ in pub_hits])
        self.assertEqual(len(pub_citations), 1)
        self.assertIn("calibration baseline", pub_citations[0].quoted_span)
        self.assertNotIn("signing key", pub_citations[0].quoted_span)

        # Team-internal sees public + team-internal, NEVER maintainer-only
        team_hits = store.search_dense(
            "EBS calibration", requester_acl=AccessLevel.TEAM_INTERNAL.value
        )
        self.assertEqual({c.chunk_id for c, _ in team_hits}, {"c_public", "c_team"})

        # Maintainer-only sees all non-excluded chunks
        maint_hits = store.search_dense(
            "EBS calibration", requester_acl=AccessLevel.MAINTAINER_ONLY.value
        )
        self.assertEqual({c.chunk_id for c, _ in maint_hits}, {"c_public", "c_team", "c_maint"})

        # Unknown/invalid role fails closed to public
        unknown_hits = store.search_dense("EBS calibration", requester_acl="superadmin")
        self.assertEqual({c.chunk_id for c, _ in unknown_hits}, {"c_public"})

    def test_namespace_and_edition_pre_retrieval_filters(self) -> None:
        server = FakeQdrantServer()
        store = QdrantChunkStore(
            base_url="http://fake-qdrant:6333",
            collection_name="fsai_ns",
            vector_size=64,
            transport=server,
        )
        store.ensure_collection()
        store.upsert(
            [
                _make_chunk(
                    "c_2025",
                    "FS-AI rules 2025 skidpad specification.",
                    namespace="ns_rules_ops",
                    edition="FS2025-v1",
                ),
                _make_chunk(
                    "c_2026",
                    "FS-AI rules 2026 skidpad specification.",
                    namespace="ns_rules_ops",
                    edition="FS2026-v1",
                ),
                _make_chunk(
                    "c_plan",
                    "Skidpad path planning Delaunay centerline.",
                    namespace="ns_planning",
                    edition="FS2026-v1",
                ),
            ]
        )

        scrolled = store.query_for_role(
            requester_acl=AccessLevel.PUBLIC.value,
            namespace="ns_rules_ops",
            edition="FS2026-v1",
        )
        self.assertEqual([c.chunk_id for c in scrolled], ["c_2026"])

        dense_hits = store.search_dense(
            "skidpad specification",
            requester_acl=AccessLevel.PUBLIC.value,
            namespace="ns_planning",
            edition="FS2026-v1",
        )
        self.assertEqual([c.chunk_id for c, _ in dense_hits], ["c_plan"])

        flt = build_qdrant_acl_filter(
            "invalid-role",
            namespace=["ns_perception", "ns_control"],
            edition="FS2026-v1",
        )
        self.assertEqual(flt["must"][0], {"key": "acl", "match": {"any": ["public"]}})
        self.assertIn(
            {"key": "namespace", "match": {"any": ["ns_perception", "ns_control"]}},
            flt["must"],
        )
        self.assertEqual(
            flt["must_not"],
            [{"key": "sensitivity", "match": {"value": "excluded"}}],
        )


if __name__ == "__main__":
    unittest.main()
