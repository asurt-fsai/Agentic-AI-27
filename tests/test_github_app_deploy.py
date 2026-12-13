"""Offline unit tests for T101 GitHub App short-lived token manager and deploy manifest."""

from __future__ import annotations

import json
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.integrations.github_app import (  # noqa: E402
    ALLOWED_APP_PERMISSIONS,
    GitHubAppCommentClient,
    GitHubAppTokenManager,
    validate_app_permissions,
)


class _FakeHttpTransport:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        self.calls.append({"method": method, "url": url, "headers": headers, "payload": payload})
        return self.responses.pop(0)


class TestGitHubAppDeploy(unittest.TestCase):
    def test_validate_app_permissions_enforces_least_privilege(self) -> None:
        validate_app_permissions(ALLOWED_APP_PERMISSIONS)

        for bad in (
            {},
            {"contents": "write", "metadata": "read"},
            {"administration": "write", "metadata": "read"},
            {"workflows": "write", "metadata": "read"},
            {"unknown_scope": "read"},
            {"metadata": "admin"},
        ):
            with self.assertRaises(PermissionError, msg=str(bad)):
                validate_app_permissions(bad)

    def test_token_manager_caches_and_refreshes_short_lived_tokens(self) -> None:
        now = datetime(2026, 12, 9, 5, 0, 0, tzinfo=timezone.utc)
        current_time = [now]

        responses = [
            {
                "token": "ghs_first_token",
                "expires_at": (now + timedelta(minutes=30)).isoformat(),
                "permissions": dict(ALLOWED_APP_PERMISSIONS),
            },
            {
                "token": "ghs_refreshed_token",
                "expires_at": (now + timedelta(minutes=90)).isoformat(),
                "permissions": dict(ALLOWED_APP_PERMISSIONS),
            },
        ]
        transport = _FakeHttpTransport(responses)
        manager = GitHubAppTokenManager(
            app_id="12345",
            installation_id="999",
            repository_id=51,
            jwt_signer=lambda app_id, ts: f"jwt-{app_id}-{int(ts.timestamp())}",
            transport=transport,
            clock=lambda: current_time[0],
            skew_seconds=60,
        )

        tok1 = manager.get_token()
        self.assertEqual(tok1.token, "ghs_first_token")
        # Second call within TTL uses cache (zero extra HTTP calls).
        tok1_cached = manager.get_token()
        self.assertEqual(tok1_cached.token, "ghs_first_token")
        self.assertEqual(len(transport.calls), 1)

        # Advance clock inside skew window -> forces refresh.
        current_time[0] = now + timedelta(minutes=29, seconds=30)
        tok2 = manager.get_token()
        self.assertEqual(tok2.token, "ghs_refreshed_token")
        self.assertEqual(len(transport.calls), 2)
        for call in transport.calls:
            self.assertEqual(call["payload"]["repository_ids"], [51])

    def test_token_manager_rejects_a_token_for_a_different_repository(self) -> None:
        now = datetime(2026, 12, 9, 5, 0, 0, tzinfo=timezone.utc)
        transport = _FakeHttpTransport([
            {
                "token": "ghs_wrong_repository",
                "expires_at": (now + timedelta(minutes=30)).isoformat(),
                "permissions": dict(ALLOWED_APP_PERMISSIONS),
                "repositories": [{"id": 52}],
            }
        ])
        manager = GitHubAppTokenManager(
            app_id="12345",
            installation_id="999",
            repository_id=51,
            jwt_signer=lambda *_: "jwt",
            transport=transport,
            clock=lambda: now,
        )
        with self.assertRaisesRegex(PermissionError, "outside the requested repository"):
            manager.get_token()

    def test_token_manager_rejects_elevated_token_response(self) -> None:
        now = datetime(2026, 12, 9, 5, 0, 0, tzinfo=timezone.utc)
        responses = [
            {
                "token": "ghs_overprivileged",
                "expires_at": (now + timedelta(minutes=30)).isoformat(),
                "permissions": {"contents": "write", "metadata": "read"},
            },
        ]
        transport = _FakeHttpTransport(responses)
        manager = GitHubAppTokenManager(
            app_id="12345",
            installation_id="999",
            jwt_signer=lambda app_id, ts: "jwt",
            transport=transport,
            clock=lambda: now,
        )
        with self.assertRaises(PermissionError):
            manager.get_token()

    def test_comment_client_posts_comment_only_with_bearer_token(self) -> None:
        now = datetime(2026, 12, 9, 5, 0, 0, tzinfo=timezone.utc)
        responses = [
            {
                "token": "ghs_short_lived",
                "expires_at": (now + timedelta(minutes=30)).isoformat(),
                "permissions": dict(ALLOWED_APP_PERMISSIONS),
            },
            {"id": 101, "body": "Summary posted"},
        ]
        transport = _FakeHttpTransport(responses)
        manager = GitHubAppTokenManager(
            app_id="12345",
            installation_id="999",
            jwt_signer=lambda app_id, ts: "jwt",
            transport=transport,
            clock=lambda: now,
        )
        client = GitHubAppCommentClient(
            token_manager=manager,
            owner="asurt-fsai",
            repo="Agentic-AI-27",
            transport=transport,
        )
        resp = client.post_pr_comment(42, "Summary posted")
        self.assertEqual(resp["id"], 101)
        self.assertEqual(
            transport.calls[1]["headers"]["Authorization"],
            "Bearer ghs_short_lived",
        )
        self.assertFalse(hasattr(client, "merge_pull_request"))
        self.assertFalse(hasattr(client, "delete_branch"))
        self.assertFalse(hasattr(client, "push"))

    def test_deploy_app_manifest_matches_least_privilege_policy(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        manifest_path = repo_root / "deploy" / "github-assistant" / "app-manifest.json"
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        validate_app_permissions(data["default_permissions"])
        self.assertFalse(data["public"])


if __name__ == "__main__":
    unittest.main()
