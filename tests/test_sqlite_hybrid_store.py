import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory import (  # noqa: E402
    ChunkMetadata,
    DocumentChunk,
    SourceRecord,
    SqliteHybridChunkStore,
    chunk_document,
    chunk_python_ast,
    ingest_source,
)
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag  # noqa: E402


def _make_chunk(
    chunk_id: str,
    text: str,
    *,
    acl: str = AccessLevel.PUBLIC.value,
    sensitivity: str = SensitivityTag.API_OK.value,
    namespace: str = "ns_rules_ops",
    source_id: str = "src-test",
    file_path: str = "doc.md",
    doc_sha256: str = "",
) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        text=text,
        metadata=ChunkMetadata(
            source_id=source_id,
            source_type="rulebook" if namespace == "ns_rules_ops" else "notion",
            sensitivity=sensitivity,
            acl=acl,
            namespace=namespace,
            file_path=file_path,
            title="Test Doc",
            edition="FS2026-v1",
            doc_sha256=doc_sha256,
        ),
    )


class TestSqliteHybridStoreAndIngestionV2(unittest.TestCase):
    def test_pre_retrieval_sql_acl_and_excluded_rejection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = SqliteHybridChunkStore(Path(tmp) / "rag.sqlite")
            excluded = _make_chunk(
                "c_excl",
                "Alumni phone sheet",
                sensitivity=SensitivityTag.EXCLUDED.value,
            )
            with self.assertRaises(PermissionError):
                store.upsert([excluded])

            store.upsert(
                [
                    _make_chunk(
                        "c_pub",
                        "IN2.2.2 Static Inspection A requires 200 rpm in 10s.",
                        acl=AccessLevel.PUBLIC.value,
                    ),
                    _make_chunk(
                        "c_team",
                        "Control MPCC steering curvature formulation for CARLA.",
                        acl=AccessLevel.TEAM_INTERNAL.value,
                        namespace="ns_control",
                    ),
                    _make_chunk(
                        "c_maint",
                        "Maintainer deployment rotation checklist for Langfuse.",
                        acl=AccessLevel.MAINTAINER_ONLY.value,
                        namespace="ns_agentic_ai",
                    ),
                ]
            )

            pub_lex = store.search_lexical("IN2.2.2 MPCC Langfuse", requester_acl="public")
            pub_ids = {c.chunk_id for c, _ in pub_lex}
            self.assertEqual(pub_ids, {"c_pub"})

            # Unknown role must fail-closed to public.
            bad_dense = store.search_dense("Langfuse MPCC IN2.2.2", requester_acl="superadmin")
            self.assertEqual({c.chunk_id for c, _ in bad_dense}, {"c_pub"})

            team_dense = store.search_dense("MPCC Langfuse", requester_acl="team-internal")
            self.assertEqual({c.chunk_id for c, _ in team_dense}, {"c_pub", "c_team"})

            maint_stats = store.stats(requester_acl="maintainer-only")
            self.assertEqual(maint_stats["total_chunks"], 3)

    def test_incremental_sha256_skip_and_stale_chunk_purge(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            notes_dir = root / "notion"
            notes_dir.mkdir()
            doc_path = notes_dir / "control_mpcc.md"
            doc_path.write_text(
                "---\nnamespace: ns_control\ntitle: MPCC Guide\n---\n\n# MPCC\nInitial v1 text.\n",
                encoding="utf-8",
            )
            store = SqliteHybridChunkStore(root / "rag.sqlite")
            src = SourceRecord(
                source_id="notion-export",
                title="Notion Export",
                source_type="notion",
                path="notion",
                sensitivity=SensitivityTag.LOCAL_ONLY,
                acl=AccessLevel.TEAM_INTERNAL,
                namespace="ns_rules_ops",
                include_globs=("**/*.md",),
            )

            count1, err1 = ingest_source(src, store, base_dir=root)
            self.assertIsNone(err1)
            self.assertEqual(count1, 1)
            chunks1 = store.list_chunks(requester_acl="maintainer-only")
            self.assertEqual(chunks1[0].metadata.namespace, "ns_control")
            self.assertEqual(chunks1[0].metadata.title, "MPCC Guide")

            # Second run without changes skips unchanged file.
            count2, _ = ingest_source(src, store, base_dir=root)
            self.assertEqual(count2, 0)

            # Modifying file purges old v1 chunk and inserts v2 only (no zombie chunks).
            doc_path.write_text(
                "---\nnamespace: ns_control\ntitle: MPCC Guide\n---\n\n# MPCC\nUpdated v2 text.\n",
                encoding="utf-8",
            )
            count3, _ = ingest_source(src, store, base_dir=root)
            self.assertEqual(count3, 1)
            chunks3 = store.list_chunks(requester_acl="maintainer-only")
            self.assertEqual(len(chunks3), 1)
            self.assertIn("Updated v2 text", chunks3[0].text)

    def test_python_ast_retains_decorators_and_ros2_cpp_chunker(self) -> None:
        src = SourceRecord(
            source_id="ros2-repo",
            title="ROS2 Repo",
            source_type="repo",
            path=".",
            sensitivity=SensitivityTag.LOCAL_ONLY,
            namespace="ns_perception",
        )
        py_code = "@dataclass(frozen=True)\nclass Cone:\n    x: float\n"
        py_chunks = chunk_python_ast(py_code, src, "cone.py")
        self.assertEqual(len(py_chunks), 1)
        self.assertIn("@dataclass(frozen=True)", py_chunks[0].text)

        cpp_code = (
            "namespace perception {\n"
            "void remove_ground(const PointCloud& in) {\n"
            "  // RANSAC plane fit\n"
            "}\n"
            "}\n"
        )
        cpp_chunks = chunk_document(cpp_code, src, "src/ground_removal.cpp")
        self.assertEqual(len(cpp_chunks), 1)
        self.assertIn("remove_ground", cpp_chunks[0].text)


if __name__ == "__main__":
    unittest.main()
