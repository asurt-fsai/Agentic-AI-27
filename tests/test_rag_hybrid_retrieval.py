import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk  # noqa: E402
from fsai_agents.core.memory.store import JsonlChunkStore  # noqa: E402
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag  # noqa: E402
from fsai_agents.modules.rag_chatbot.retrieval import (  # noqa: E402
    HybridRetriever,
    ScoredChunk,
    expand_fsai_query,
    reciprocal_rank_fusion,
    u_shape_order,
)


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    acl: str = AccessLevel.PUBLIC.value,
    sensitivity: str = SensitivityTag.API_OK.value,
    namespace: str = "ns_rules_ops",
    edition: str = "FS2026-v1",
    clause_id: str = "",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_id="fs-ai-2026-rules-v1",
            source_type="rulebook",
            sensitivity=sensitivity,
            acl=acl,
            namespace=namespace,
            file_path="data/fs-ai-2026-rules-v1.md",
            title="FS-AI 2026 Rules",
            edition=edition,
            clause_id=clause_id,
            extra={"updated_at": "2026-11-17"},
        ),
    )


class TestRagHybridRetrieval(unittest.TestCase):
    def test_query_expansion_expands_domain_acronyms(self) -> None:
        expanded = expand_fsai_query("What is the VCU EBS handshake?")
        self.assertIn("vehicle control unit", expanded)
        self.assertIn("emergency braking system", expanded)

    def test_reciprocal_rank_fusion_combines_ranked_lists(self) -> None:
        fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
        self.assertAlmostEqual(fused["a"], fused["b"])
        self.assertGreater(fused["a"], fused["c"])
        self.assertGreater(fused["a"], fused["d"])

    def test_u_shape_order_places_top_items_at_ends(self) -> None:
        items = [ScoredChunk(chunk=_make_chunk(f"c{i}", f"text {i}")) for i in range(5)]
        ordered = u_shape_order(items)
        ids = [item.chunk.chunk_id for item in ordered]
        self.assertEqual(ids, ["c0", "c2", "c4", "c3", "c1"])

    def test_hybrid_retriever_enforces_pre_retrieval_acl_and_ranks_match(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonlChunkStore(Path(tmp) / "index.jsonl")
            store.upsert(
                [
                    _make_chunk(
                        "c_pub",
                        "IN2.2.2 Static Inspection A: ramp drivetrain to 200 rpm in 10 s.",
                        acl=AccessLevel.PUBLIC.value,
                        clause_id="IN2.2.2",
                    ),
                    _make_chunk(
                        "c_team",
                        "CAN heartbeat runs at 50 ms handshake on ADS-DV.",
                        acl=AccessLevel.TEAM_INTERNAL.value,
                        namespace="ns_psi",
                    ),
                    _make_chunk(
                        "c_maint",
                        "Maintainer secret token rotation and 200 rpm calibration note.",
                        acl=AccessLevel.MAINTAINER_ONLY.value,
                        namespace="ns_agentic_ai",
                    ),
                ]
            )

            retriever = HybridRetriever(store)
            public_res = retriever.retrieve(
                "IN2.2.2 200 rpm calibration",
                requester_acl=AccessLevel.PUBLIC.value,
                top_k=5,
            )
            public_ids = {item.chunk.chunk_id for item in public_res.chunks}
            self.assertEqual(public_ids, {"c_pub"})
            self.assertEqual(public_res.total_candidates_after_acl, 1)

            team_res = retriever.retrieve(
                "VCU heartbeat",
                requester_acl=AccessLevel.TEAM_INTERNAL.value,
                top_k=5,
            )
            team_ids = {item.chunk.chunk_id for item in team_res.chunks}
            self.assertIn("c_team", team_ids)
            self.assertNotIn("c_maint", team_ids)


if __name__ == "__main__":
    unittest.main()
