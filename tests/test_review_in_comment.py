"""The comment-only review shows up inside the one PR comment (T097)."""

from __future__ import annotations

from typing import Any

from fsai_agents.modules.github_automation.graph import GitHubSwarmGraph
from fsai_agents.modules.github_automation.pr_summary_agent import (
    ChangedFile,
    PRSummaryAgent,
    PullRequestContext,
)


class FakeTransport:
    def __init__(self) -> None:
        self.posted: list[tuple[int, str]] = []

    def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
        self.posted.append((pr_number, body))
        return {"id": len(self.posted)}


def risky_pr() -> PullRequestContext:
    return PullRequestContext(
        pr_number=9,
        title="fix: quick tweak",
        head_branch="fix/tweak",
        base_branch="main",
        files=(ChangedFile("src/fsai_agents/tool.py", 5, 1),),
    )


def clean_pr() -> PullRequestContext:
    return PullRequestContext(
        pr_number=10,
        title="feat: add tool",
        head_branch="feature/tool",
        base_branch="staging",
        files=(
            ChangedFile("src/fsai_agents/tool.py", 5, 1),
            ChangedFile("tests/test_tool.py", 9, 0),
        ),
    )


def test_review_findings_are_in_the_single_posted_comment() -> None:
    transport = FakeTransport()
    swarm = GitHubSwarmGraph(transport=transport)
    swarm.run_pr_workflow(risky_pr(), commit_messages=["fix: quick tweak"], post_summary=True)
    assert len(transport.posted) == 1
    body = transport.posted[0][1]
    assert "Review" in body
    assert "branch_policy" in body
    assert "missing_tests" in body
    assert "cannot approve, merge, push, or delete" in body.lower()


def test_a_clean_pr_says_the_review_found_nothing() -> None:
    transport = FakeTransport()
    swarm = GitHubSwarmGraph(transport=transport)
    swarm.run_pr_workflow(clean_pr(), commit_messages=["feat: add tool"], post_summary=True)
    body = transport.posted[0][1]
    assert "No policy, secret, or test-coverage issues detected." in body


def test_the_summary_alone_has_no_review_section() -> None:
    transport = FakeTransport()
    result = PRSummaryAgent(transport=transport).summarize_and_comment(risky_pr(), post=True)
    assert "#### Review" not in result.summary_markdown


def test_a_secret_in_the_pr_never_appears_in_the_comment() -> None:
    fake_key = "sk-ant-" + "X" * 24
    pr = PullRequestContext(
        pr_number=11,
        title="feat: add tool",
        head_branch="feature/tool",
        base_branch="staging",
        body=f"leaked {fake_key}",
        files=(ChangedFile("src/fsai_agents/tool.py", 5, 1),),
    )
    transport = FakeTransport()
    GitHubSwarmGraph(transport=transport).run_pr_workflow(pr, post_summary=True)
    body = transport.posted[0][1]
    assert fake_key not in body
    assert "secret_leak" in body
