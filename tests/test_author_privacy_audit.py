import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.policy import (  # noqa: E402
    POSTGRES_AUDIT_AND_PRIVACY_RLS_SQL,
    AccessLevel,
    AuditEvent,
    AuthorPrivacyDirectory,
    SqliteAuditLogStore,
    find_pii_and_secrets,
    is_query_sensitive,
    scrub_sensitive_text,
)


class TestAuthorPrivacyAndAudit(unittest.TestCase):
    def test_public_role_masks_personal_names_and_queues_scrubbed_relay(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            inv = Path(tmp) / "inventory.json"
            inv.write_text(
                json.dumps(
                    {
                        "modules": [
                            {
                                "id": "control_mpc",
                                "name": "Control MPC",
                                "lead_or_owner": "George Wanis",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            relay_log = Path(tmp) / "relay.jsonl"
            directory = AuthorPrivacyDirectory(inventory_path=inv, relay_store_path=relay_log)

            pub_profile = directory.resolve_profile(
                namespace="ns_control",
                requester_acl=AccessLevel.PUBLIC,
            )
            self.assertNotIn("George Wanis", pub_profile.display_label)
            self.assertTrue(pub_profile.relay_id.startswith("relay-"))

            team_profile = directory.resolve_profile(
                namespace="ns_control",
                requester_acl=AccessLevel.TEAM_INTERNAL,
            )
            self.assertIn("George Wanis", team_profile.display_label)

            req = directory.submit_relay_request(
                relay_id=pub_profile.relay_id,
                subteam=pub_profile.subteam,
                topic="Need MPCC gain table",
                message="Call me at +201001234567 or test@example.com with sk-ant-1234567890abcdef",
                requester_acl=AccessLevel.PUBLIC,
            )
            self.assertNotIn("+201001234567", req.message)
            self.assertNotIn("test@example.com", req.message)
            self.assertNotIn("sk-ant-", req.message)
            self.assertEqual(len(directory.list_relay_requests()), 1)

    def test_audit_log_store_and_expanded_dlp_scrubbing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audit = SqliteAuditLogStore(Path(tmp) / "audit.sqlite")
            ev = AuditEvent.create(
                requester_acl="invalid-role",
                action="rag.query",
                query="What is IN2.2.2?",
                namespaces=("ns_rules_ops",),
                egress_route="local",
                refused=False,
                injection_flags=1,
            )
            audit.record(ev)
            recent = audit.list_recent(limit=5)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0].requester_acl, "public")
            self.assertEqual(recent[0].injection_flags, 1)

        sample = (
            "AKIA1234567890ABCDEF and "
            "-----BEGIN PRIVATE KEY----- and +201001234567 and user@team.org"
        )
        findings = find_pii_and_secrets(sample)
        self.assertIn("aws_access_key", findings)
        self.assertIn("private_key_block", findings)
        self.assertIn("phone_number", findings)
        self.assertIn("personal_email", findings)

        scrubbed = scrub_sensitive_text(sample, scrub_emails=True)
        self.assertNotIn("AKIA1234567890ABCDEF", scrubbed)
        self.assertNotIn("PRIVATE KEY", scrubbed)
        self.assertNotIn("user@team.org", scrubbed)
        self.assertTrue(is_query_sensitive("Please inspect sk-ant-1234567890abcdef1234"))
        self.assertIn("ENABLE ROW LEVEL SECURITY", POSTGRES_AUDIT_AND_PRIVACY_RLS_SQL)


if __name__ == "__main__":
    unittest.main()
