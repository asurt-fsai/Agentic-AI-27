import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory.models import ChunkMetadata, DocumentChunk  # noqa: E402
from fsai_agents.core.memory.store import JsonlChunkStore  # noqa: E402
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag  # noqa: E402
from fsai_agents.modules.rag_chatbot.citations import build_citations_from_chunks  # noqa: E402
from fsai_agents.modules.rag_chatbot.retrieval import HybridRetriever  # noqa: E402
from fsai_agents.modules.rag_chatbot.router import (  # noqa: E402
    FSAI_NAMESPACES,
    AccessGuard,
    IntentRouter,
)


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    acl: str = AccessLevel.PUBLIC.value,
    sensitivity: str = SensitivityTag.API_OK.value,
    namespace: str = "ns_rules_ops",
    clause_id: str = "",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_id=f"src-{namespace}",
            source_type="repo",
            sensitivity=sensitivity,
            acl=acl,
            namespace=namespace,
            file_path=f"docs/{namespace}.md",
            title=f"{namespace} guide",
            edition="FS2026-v1",
            clause_id=clause_id,
            extra={"updated_at": "2026-12-01"},
        ),
    )


class _StubClassifier:
    def __init__(self, result: list[tuple[str, float]]) -> None:
        self.result = result
        self.calls: list[str] = []

    def classify(self, query: str, namespaces: tuple[str, ...]) -> list[tuple[str, float]]:
        self.calls.append(query)
        return self.result


class TestRagRouterAndAccessGuard(unittest.TestCase):
    def test_single_module_routing_across_all_nine_namespaces(self) -> None:
        router = IntentRouter()
        cases = [
            ("How does VLP-32C LiDAR cone detection work?", "ns_perception"),
            ("How is FastSLAM odometry fused for localization?", "ns_localization"),
            ("How does Delaunay triangulation compute the centerline path?", "ns_planning"),
            ("What MPC steering and throttle weights are tuned?", "ns_control"),
            ("How do we run a Scenic scenario in CARLA simulator?", "ns_simulation"),
            ("What is the Jetson Orin to VCU CAN-bus handshake?", "ns_psi"),
            ("Why did the GitHub Actions colcon ruff workflow fail?", "ns_ci"),
            ("How does LangGraph hybrid retrieval query Qdrant?", "ns_agentic_ai"),
            ("What does clause IN2.2.2 require for static inspection?", "ns_rules_ops"),
        ]
        self.assertEqual(len(FSAI_NAMESPACES), 9)
        for query, expected_ns in cases:
            with self.subTest(expected_ns=expected_ns):
                decision = router.route(query, requester_acl=AccessLevel.TEAM_INTERNAL.value)
                self.assertEqual(decision.primary_namespace, expected_ns)
                self.assertFalse(decision.cross_module)
                self.assertGreaterEqual(decision.confidence, 0.5)

    def test_clause_id_routes_to_rules_ops(self) -> None:
        router = IntentRouter()
        for clause_query in ("Explain D6.1", "What is T4.5?", "Check IN2.2.2"):
            decision = router.route(clause_query)
            self.assertEqual(decision.primary_namespace, "ns_rules_ops")
            self.assertIn("ns_rules_ops", decision.matched_signals)

    def test_cross_module_query_detection(self) -> None:
        router = IntentRouter()
        decision = router.route(
            "How does LiDAR perception latency affect SLAM localization and MPC steering?",
            requester_acl=AccessLevel.TEAM_INTERNAL.value,
        )
        self.assertTrue(decision.cross_module)
        self.assertIn("ns_perception", decision.candidate_namespaces)
        self.assertIn("ns_localization", decision.candidate_namespaces)
        self.assertIn("ns_control", decision.candidate_namespaces)

    def test_access_guard_downgrades_unknown_role_fail_closed(self) -> None:
        guard = AccessGuard(namespace_min_acl={"ns_agentic_ai": AccessLevel.MAINTAINER_ONLY})
        self.assertEqual(guard.validate_role("root"), AccessLevel.PUBLIC.value)
        self.assertEqual(guard.validate_role(None), AccessLevel.PUBLIC.value)
        self.assertEqual(guard.allowed_acls("unknown-role"), frozenset({AccessLevel.PUBLIC.value}))
        self.assertFalse(guard.is_namespace_permitted("ns_agentic_ai", AccessLevel.PUBLIC.value))
        self.assertTrue(
            guard.is_namespace_permitted("ns_agentic_ai", AccessLevel.MAINTAINER_ONLY.value)
        )
        with self.assertRaises(PermissionError):
            guard.build_filter("public", namespace="ns_agentic_ai")

        router = IntentRouter(access_guard=guard)
        decision = router.route(
            "How does LangGraph query Qdrant?",
            requester_acl="invalid-admin-role",
        )
        self.assertEqual(decision.requester_acl, AccessLevel.PUBLIC.value)
        self.assertEqual(decision.allowed_acls, frozenset({AccessLevel.PUBLIC.value}))
        self.assertEqual(decision.primary_namespace, "ns_rules_ops")
        self.assertEqual(
            decision.qdrant_filter["must"][0],
            {"key": "acl", "match": {"any": ["public"]}},
        )

    def test_optional_classifier_hook_used_only_on_low_confidence(self) -> None:
        stub = _StubClassifier([("ns_simulation", 0.88)])
        router = IntentRouter(classifier=stub, classifier_threshold=0.45)

        low_conf = router.route("Why did the overnight run hang?")
        self.assertEqual(low_conf.primary_namespace, "ns_simulation")
        self.assertEqual(len(stub.calls), 1)

        high_conf = router.route("Explain clause IN2.2.2 in the FS2026 rulebook")
        self.assertEqual(high_conf.primary_namespace, "ns_rules_ops")
        self.assertEqual(len(stub.calls), 1)

    def test_route_and_retrieve_enforces_pre_retrieval_acl_and_citations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = JsonlChunkStore(Path(tmp) / "index.jsonl")
            store.upsert(
                [
                    _make_chunk(
                        "c_psi_pub",
                        "Public ADS-DV VCU CAN-bus overview and heartbeat timing.",
                        acl=AccessLevel.PUBLIC.value,
                        namespace="ns_psi",
                    ),
                    _make_chunk(
                        "c_psi_team",
                        "Internal VCU CAN-bus heartbeat 50 ms handshake thresholds.",
                        acl=AccessLevel.TEAM_INTERNAL.value,
                        namespace="ns_psi",
                    ),
                    _make_chunk(
                        "c_psi_maint",
                        "Maintainer-only VCU CAN-bus debug credentials and unlock sequence.",
                        acl=AccessLevel.MAINTAINER_ONLY.value,
                        namespace="ns_psi",
                    ),
                    _make_chunk(
                        "c_psi_excluded",
                        "Excluded VCU raw phone contact sheet.",
                        acl=AccessLevel.PUBLIC.value,
                        sensitivity=SensitivityTag.EXCLUDED.value,
                        namespace="ns_psi",
                    ),
                ]
            )
            retriever = HybridRetriever(store)
            router = IntentRouter()

            decision, pub_res = router.route_and_retrieve(
                "What is the VCU CAN-bus heartbeat handshake?",
                retriever,
                requester_acl="untrusted-guest",
            )
            self.assertEqual(decision.primary_namespace, "ns_psi")
            self.assertEqual(decision.requester_acl, AccessLevel.PUBLIC.value)
            self.assertEqual(pub_res.total_candidates_after_acl, 1)
            self.assertEqual({item.chunk.chunk_id for item in pub_res.chunks}, {"c_psi_pub"})
            pub_citations = build_citations_from_chunks(pub_res.chunks)
            self.assertEqual(len(pub_citations), 1)
            self.assertIn("Public ADS-DV VCU", pub_citations[0].quoted_span)
            self.assertNotIn("debug credentials", pub_citations[0].quoted_span)

            _, team_res = router.route_and_retrieve(
                "What is the VCU CAN-bus heartbeat handshake?",
                retriever,
                requester_acl=AccessLevel.TEAM_INTERNAL.value,
            )
            self.assertEqual(team_res.total_candidates_after_acl, 2)
            self.assertEqual(
                {item.chunk.chunk_id for item in team_res.chunks},
                {"c_psi_pub", "c_psi_team"},
            )


if __name__ == "__main__":
    unittest.main()
