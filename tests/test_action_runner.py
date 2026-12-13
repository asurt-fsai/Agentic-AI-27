"""The repository assistant as a one-shot GitHub Actions job (no server needed)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fsai_agents.integrations.github_app import validate_app_permissions
from fsai_agents.modules.github_automation.action_runner import (
    StaticTokenManager,
    run,
)

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "repo-assistant.yml"


class FakeReader:
    def get_pull_request(self, number: int) -> dict[str, Any]:
        return {"state": "open", "head": {"sha": "abc"}}

    def list_pr_files(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
        return [{"filename": "src/tool.py", "additions": 5, "deletions": 1, "status": "modified"}]

    def list_pr_commits(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
        return [{"commit": {"message": "feat: add tool"}}]


class FakeComments:
    def __init__(self) -> None:
        self.calls: list[tuple[int, str, str]] = []

    def upsert_pr_comment(self, pr_number: int, body: str, marker: str) -> dict[str, Any]:
        self.calls.append((pr_number, body, marker))
        return {"id": 1}


def write_event(
    tmp_path: Path, *, action: str = "opened", draft: bool = False, repo: str = "o/r"
) -> Path:
    payload = {
        "action": action,
        "repository": {"full_name": repo},
        "pull_request": {
            "number": 7,
            "title": "feat: add tool",
            "body": "",
            "draft": draft,
            "head": {"ref": "feature/tool", "sha": "abc"},
            "base": {"ref": "main"},
            "user": {"login": "omar"},
        },
    }
    path = tmp_path / "event.json"
    path.write_text(json.dumps(payload))
    return path


def make_env(event_path: Path) -> dict[str, str]:
    return {
        "GITHUB_EVENT_NAME": "pull_request_target",
        "GITHUB_EVENT_PATH": str(event_path),
        "GITHUB_REPOSITORY": "o/r",
        "GITHUB_TOKEN": "t",
    }


def test_an_opened_pr_gets_one_marked_comment_with_summary_and_review(tmp_path: Path) -> None:
    comments = FakeComments()
    code = run(make_env(write_event(tmp_path)), reader=FakeReader(), comments=comments)
    assert code == 0
    assert len(comments.calls) == 1
    number, body, marker = comments.calls[0]
    assert number == 7
    assert marker in body
    assert "PR Summary" in body
    assert "Review (comment-only)" in body
    assert "Changelog Draft" in body


def test_other_actions_are_ignored(tmp_path: Path) -> None:
    comments = FakeComments()
    event = write_event(tmp_path, action="closed")
    assert run(make_env(event), reader=FakeReader(), comments=comments) == 0
    assert comments.calls == []


def test_draft_prs_are_ignored(tmp_path: Path) -> None:
    comments = FakeComments()
    event = write_event(tmp_path, draft=True)
    assert run(make_env(event), reader=FakeReader(), comments=comments) == 0
    assert comments.calls == []


def test_an_event_from_another_repository_is_ignored(tmp_path: Path) -> None:
    comments = FakeComments()
    event = write_event(tmp_path, repo="someone/else")
    assert run(make_env(event), reader=FakeReader(), comments=comments) == 0
    assert comments.calls == []


def test_missing_settings_fail_with_exit_code_2(tmp_path: Path, capsys) -> None:
    comments = FakeComments()
    env = make_env(write_event(tmp_path))
    del env["GITHUB_TOKEN"]
    assert run(env, reader=FakeReader(), comments=comments) == 2
    assert "GITHUB_TOKEN" in capsys.readouterr().err
    assert comments.calls == []


def test_the_built_in_token_is_held_to_the_same_permission_limits() -> None:
    token = StaticTokenManager("abc").get_token()
    validate_app_permissions(token.permissions)
    assert token.token == "abc"
    assert not token.is_expired()
    assert token.permissions.get("pull_requests") == "write"
    assert token.permissions.get("contents") == "read"


def workflow_text() -> str:
    return WORKFLOW.read_text()


def test_workflow_uses_pull_request_and_skips_pull_requests_from_forks() -> None:
    text = workflow_text()
    # `pull_request_target` now always reads the workflow from the default branch,
    # and it would give a write token to code from a fork: never use it here.
    assert "pull_request_target" not in text
    assert re.search(r"^\s+pull_request:", text, re.MULTILINE)
    assert "github.event.pull_request.head.repo.full_name == github.repository" in text


def test_workflow_has_only_the_minimum_permissions() -> None:
    text = workflow_text()
    perms = re.findall(r"^\s+([a-z-]+): (read|write|none)\s*$", text, re.MULTILINE)
    assert sorted(perms) == [
        ("contents", "read"),
        ("issues", "write"),
        ("pull-requests", "write"),
    ]


def test_workflow_uses_no_secret_except_the_built_in_token() -> None:
    uses = re.findall(r"secrets\.([A-Za-z_]+)", workflow_text())
    assert uses
    assert set(uses) == {"GITHUB_TOKEN"}


def test_workflow_runs_one_job_per_pr_at_a_time() -> None:
    text = workflow_text()
    assert "concurrency:" in text
    assert "github.event.pull_request.number" in text
