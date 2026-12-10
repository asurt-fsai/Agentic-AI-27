import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory import (  # noqa: E402
    ChunkMetadata,
    DocumentChunk,
    SqliteHybridChunkStore,
)
from fsai_agents.core.policy.author_privacy import (  # noqa: E402
    AuthorPrivacyDirectory,
    SqliteAuditLogStore,
)
from fsai_agents.core.policy.sensitivity import AccessLevel, SensitivityTag  # noqa: E402
from fsai_agents.modules.rag_chatbot import JsonlFeedbackStore, RagPipeline  # noqa: E402
from fsai_agents.modules.rag_chatbot.gui import RagGuiService, create_stdlib_server  # noqa: E402


def _http_req(
    url: str,
    *,
    method: str = "GET",
    body: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, bytes, str]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req_headers = dict(headers or {})
    if data is not None:
        req_headers.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, resp.read(), resp.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get("Content-Type", "")


class TestRagGuiServer(unittest.TestCase):
    def test_gui_static_assets_query_feedback_relay_and_role_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            store = SqliteHybridChunkStore(root / "rag.sqlite")
            store.upsert(
                [
                    DocumentChunk(
                        chunk_id="c_in2",
                        text="IN2.2.2 Static Inspection A: ramp to 200 rpm in 10s, stop in <= 5s.",
                        metadata=ChunkMetadata(
                            source_id="fs-ai-2026-rules-v1",
                            source_type="rulebook",
                            sensitivity=SensitivityTag.API_OK.value,
                            acl=AccessLevel.PUBLIC.value,
                            namespace="ns_rules_ops",
                            file_path="data/fs-ai-2026-rules-v1.md",
                            title="FS-AI 2026 Rules",
                            edition="FS2026-v1",
                            clause_id="IN2.2.2",
                        ),
                    ),
                    DocumentChunk(
                        chunk_id="c_ctrl",
                        text="Control MPCC internal curvature calibration notes.",
                        metadata=ChunkMetadata(
                            source_id="notion-export",
                            source_type="notion",
                            sensitivity=SensitivityTag.LOCAL_ONLY.value,
                            acl=AccessLevel.TEAM_INTERNAL.value,
                            namespace="ns_control",
                            file_path="data/notion_export/ns_control/mpcc.md",
                            title="MPCC Guide",
                            edition="2026-12",
                        ),
                    ),
                ]
            )
            audit = SqliteAuditLogStore(root / "audit.sqlite")
            privacy = AuthorPrivacyDirectory(relay_store_path=root / "relay.jsonl")
            pipe = RagPipeline(store, privacy_directory=privacy, audit_store=audit)
            service = RagGuiService(
                pipe,
                feedback_store=JsonlFeedbackStore(root / "fb.jsonl"),
                privacy_directory=privacy,
                audit_store=audit,
                dev_role_switcher=False,
                role_tokens={"maint-secret": "maintainer-only", "team-secret": "team-internal"},
            )
            server = create_stdlib_server(service, host="127.0.0.1", port=0)
            port = server.server_address[1]
            base = f"http://127.0.0.1:{port}"
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()

            try:
                # 1. GUI HTML & ASURLOGO.png served cleanly
                st_idx, html_bytes, ctype = _http_req(f"{base}/")
                self.assertEqual(st_idx, 200)
                self.assertIn("text/html", ctype)
                self.assertIn(b"ASURT FS-AI", html_bytes)

                st_logo, logo_bytes, logo_ctype = _http_req(f"{base}/static/asurlogo.png")
                self.assertEqual(st_logo, 200)
                self.assertIn("image/png", logo_ctype)
                self.assertTrue(logo_bytes.startswith(b"\x89PNG"))

                # 2. Fail-closed role enforcement on /api/corpus & /api/audit
                st_corp, corp_raw, _ = _http_req(
                    f"{base}/api/corpus",
                    headers={"X-FSAI-Role": "maintainer-only"},
                )
                self.assertEqual(st_corp, 200)
                corp_data = json.loads(corp_raw.decode("utf-8"))
                self.assertEqual(corp_data["requester_acl"], "public")
                self.assertEqual(corp_data["total_chunks"], 1)

                st_aud_deny, _, _ = _http_req(
                    f"{base}/api/audit",
                    headers={"X-FSAI-Role": "maintainer-only"},
                )
                self.assertEqual(st_aud_deny, 403)

                # 3. Query endpoint with grounded citation & FS2026 edition warning
                st_q, q_raw, _ = _http_req(
                    f"{base}/api/query",
                    method="POST",
                    body={"query": "What is Static Inspection A IN2.2.2?", "role": "public"},
                )
                self.assertEqual(st_q, 200)
                q_data = json.loads(q_raw.decode("utf-8"))
                self.assertFalse(q_data["refused"])
                self.assertGreaterEqual(len(q_data["citations"]), 1)
                self.assertIn("FS2026", q_data["edition_warning"])

                # 4. Authenticated maintainer-only token unlocks /api/audit
                st_aud_ok, aud_raw, _ = _http_req(
                    f"{base}/api/audit",
                    headers={"Authorization": "Bearer maint-secret"},
                )
                self.assertEqual(st_aud_ok, 200)
                aud_data = json.loads(aud_raw.decode("utf-8"))
                self.assertGreaterEqual(len(aud_data["events"]), 1)

                # 5. Feedback & Contact Relay endpoints
                st_fb, fb_raw, _ = _http_req(
                    f"{base}/api/feedback",
                    method="POST",
                    body={
                        "query": "What is IN2.2.2?",
                        "helpful": True,
                        "category": "accurate",
                        "comment": "Great answer",
                    },
                )
                self.assertEqual(st_fb, 200)
                self.assertTrue(json.loads(fb_raw.decode("utf-8"))["ok"])

                st_rel, rel_raw, _ = _http_req(
                    f"{base}/api/contact-relay",
                    method="POST",
                    body={
                        "relay_id": "relay-test",
                        "subteam": "Control MPC",
                        "topic": "MPCC gains",
                        "message": "Need latest steering gain table.",
                    },
                )
                self.assertEqual(st_rel, 200)
                self.assertTrue(json.loads(rel_raw.decode("utf-8"))["ok"])
            finally:
                server.shutdown()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
