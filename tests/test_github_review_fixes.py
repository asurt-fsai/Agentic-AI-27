"""Review follow-up tests for the GitHub assistant (T095-T101).

Plain pytest, no parametrize: loops with clear messages instead.
"""

from __future__ import annotations

import json
import subprocess
import threading
from contextlib import nullcontext
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver

from fsai_agents.core.policy.autonomy import Action, ActionKind, Verdict
from fsai_agents.integrations.github_app import (
    ALLOWED_APP_PERMISSIONS,
    GitHubAppCommentClient,
    GitHubAppTokenManager,
    UrllibHttpTransport,
    validate_app_permissions,
)
from fsai_agents.modules.github_automation import graph, repo_rules
from fsai_agents.modules.github_automation.conflict_patch_agent import (
    MergeConflictPatchAgent,
)
from fsai_agents.modules.github_automation.git_helper import (
    GitHelper,
    _classify_hunk,
    _describe_hunk,
    _extract_model_text,
    _extract_python_symbols,
    parse_commit_entry,
    parse_conflict_markers,
)
from fsai_agents.modules.github_automation.graph import (
    GitHubSwarmGraph,
    build_github_swarm_policies,
)
from fsai_agents.modules.github_automation.pr_summary_agent import (
    ChangedFile,
    PullRequestContext,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class FakeTransport:
    """Comment transport that records posts instead of calling GitHub."""

    def __init__(self) -> None:
        self.posted: list[tuple[int, str]] = []

    def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
        self.posted.append((pr_number, body))
        return {"id": len(self.posted), "status": "posted"}


def make_pr(number: int = 7, head: str = "feature/x", base: str = "staging") -> PullRequestContext:
    return PullRequestContext(
        pr_number=number,
        title="feat(github): add thing",
        head_branch=head,
        base_branch=base,
        author="amir",
        files=(ChangedFile("src/a.py", 3, 1),),
    )


def comment_action(target: str = "pr#7") -> Action:
    pr = {
        "pr_number": 7,
        "title": "feat(github): add thing",
        "head_branch": "feature/x",
        "base_branch": "staging",
    }
    return Action("github.comment", ActionKind.WRITE, target, {"pr": pr})


def make_orchestrator(transport: FakeTransport):
    swarm = GitHubSwarmGraph(transport=transport)
    saver = InMemorySaver()
    return swarm.build_orchestrator(checkpointer_factory=lambda: nullcontext(saver))


def start(orchestrator, action: Action, agent: str, run_id: str = "run"):
    return orchestrator.start(
        run_id=run_id,
        agent=agent,
        task="task",
        requester="tester",
        trace_id="trace",
        action=action,
    )


# --- Fix 1: one source of truth for the repository rules --------------------


def test_graph_uses_the_same_rule_functions_as_repo_rules() -> None:
    assert graph.check_branch_name is repo_rules.check_branch_name
    assert graph.check_commit_message is repo_rules.check_commit_message


def test_graph_no_longer_keeps_its_own_copy_of_the_rules() -> None:
    for name in ("BRANCH_TYPES", "EXEMPT_BRANCHES", "COMMIT_TYPES", "COMMIT_SUBJECT_LIMIT"):
        assert not hasattr(graph, name), f"graph.py still defines its own {name}"


# --- Fix 2: nothing is posted unless the caller asks ------------------------


def test_workflow_does_not_post_by_default() -> None:
    transport = FakeTransport()
    swarm = GitHubSwarmGraph(transport=transport)
    result = swarm.run_pr_workflow(make_pr())
    assert transport.posted == []
    assert result.summary.posted is False


def test_workflow_posts_only_when_asked() -> None:
    transport = FakeTransport()
    swarm = GitHubSwarmGraph(transport=transport)
    result = swarm.run_pr_workflow(make_pr(), post_summary=True)
    assert len(transport.posted) == 1
    assert result.summary.posted is True


# --- Fix 3: more git writes are hard-denied for every agent -----------------

NEW_DENIED = (
    "git.add",
    "git.restore",
    "git.switch",
    "git.stash",
    "git.cherry_pick",
    "git.clean",
)


def test_extra_git_writes_are_denied_for_every_agent() -> None:
    for agent, policy in build_github_swarm_policies().items():
        for name in NEW_DENIED:
            for kind in (ActionKind.DRAFT, ActionKind.WRITE):
                verdict = policy.evaluate(Action(name, kind, "feature/x"))
                assert verdict is Verdict.DENY, f"{agent} did not deny {name} ({kind.value})"


# --- Fix 4: least privilege for the GitHub App -------------------------------


def test_app_has_exactly_the_permissions_github_requires_for_pr_comments() -> None:
    # GitHub's "create a comment" endpoint needs issues=write AND pull_requests=write
    # when the target is a pull request (checked against the live API in the trial).
    assert ALLOWED_APP_PERMISSIONS == {
        "metadata": "read",
        "contents": "read",
        "pull_requests": "write",
        "issues": "write",
    }
    manifest = json.loads((REPO_ROOT / "deploy/github-assistant/app-manifest.json").read_text())
    assert manifest["default_permissions"] == ALLOWED_APP_PERMISSIONS


def test_token_with_code_write_or_admin_rights_is_rejected() -> None:
    for scope in ("contents", "administration", "workflows", "actions", "secrets"):
        bad = dict(ALLOWED_APP_PERMISSIONS)
        bad[scope] = "write"
        try:
            validate_app_permissions(bad)
        except PermissionError:
            continue
        raise AssertionError(f"a token with {scope}=write must be rejected")


def test_pull_requests_write_is_only_ever_used_to_comment() -> None:
    # pull_requests=write could merge or approve, so the code must not even have a way to.
    from fsai_agents.integrations.github_app import GitHubAppCommentClient, GitHubAppReadClient

    banned = ("merge", "approve", "review", "push", "delete", "close", "create_pr", "create_commit")
    for client in (GitHubAppCommentClient, GitHubAppReadClient):
        public = [name for name in dir(client) if not name.startswith("_")]
        for name in public:
            for word in banned:
                assert word not in name, f"{client.__name__}.{name} looks like a {word} action"
    assert {n for n in dir(GitHubAppCommentClient) if not n.startswith("_")} == {
        "post_pr_comment",
        "upsert_pr_comment",
    }


# --- New: the swarm through the real Orchestrator ---------------------------


def test_orchestrator_level2_summary_posts_once() -> None:
    transport = FakeTransport()
    orchestrator = make_orchestrator(transport)
    status = start(orchestrator, comment_action(), "pr_summary")
    assert status.state == "completed"
    assert len(transport.posted) == 1


def test_orchestrator_reviewer_comment_waits_for_approval() -> None:
    transport = FakeTransport()
    orchestrator = make_orchestrator(transport)
    status = start(orchestrator, comment_action(), "pr_reviewer")
    assert status.state == "waiting_approval"
    assert transport.posted == []
    done = orchestrator.approve("run", approver="omar")
    assert done.state == "completed"
    assert len(transport.posted) == 1


def test_orchestrator_summary_on_protected_target_waits() -> None:
    transport = FakeTransport()
    orchestrator = make_orchestrator(transport)
    status = start(orchestrator, comment_action(target="main"), "pr_summary")
    assert status.state == "waiting_approval"
    assert transport.posted == []


def test_orchestrator_blocks_merge_for_every_agent() -> None:
    transport = FakeTransport()
    orchestrator = make_orchestrator(transport)
    merge = Action("git.merge", ActionKind.WRITE, "feature/x", {})
    for index, agent in enumerate(build_github_swarm_policies()):
        status = start(orchestrator, merge, agent, run_id=f"merge-{index}")
        assert status.state == "blocked", f"{agent} was not blocked"
    assert transport.posted == []


# --- New: a real git conflict instead of a hand-typed string ----------------


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=check,
    )


def make_conflict(
    tmp_path: Path, name: str, base: str, ours: str, theirs: str, folder: str = "repo"
) -> Path:
    repo = tmp_path / folder
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / name).write_text(base)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", "chore: base")
    git(repo, "switch", "-q", "-c", "side")
    (repo / name).write_text(theirs)
    git(repo, "commit", "-q", "-am", "feat: side")
    git(repo, "switch", "-q", "main")
    (repo / name).write_text(ours)
    git(repo, "commit", "-q", "-am", "feat: main")
    merged = git(repo, "merge", "side", check=False)
    assert merged.returncode != 0, "the merge was expected to conflict"
    return repo


def test_real_git_conflict_is_explained_and_never_applied(tmp_path: Path) -> None:
    repo = make_conflict(
        tmp_path,
        "calc.py",
        "def total():\n    return 1\n",
        "def total():\n    return 3\n",
        "def total():\n    return 2\n",
    )
    content = (repo / "calc.py").read_text()
    assert "<<<<<<<" in content

    explanation = GitHelper().explain_merge_conflicts({"calc.py": content}, target_branch="x")
    assert explanation.total_hunks == 1
    assert explanation.advisory_only is True

    draft = MergeConflictPatchAgent().propose_resolution("calc.py", content, target_branch="x")
    assert draft.applied is False
    assert draft.committed is False
    assert draft.requires_human_approval is True
    assert draft.status in ("draft_ready", "needs_manual_resolution")

    assert (repo / "calc.py").read_text() == content
    status = git(repo, "status", "--porcelain").stdout
    assert "UU calc.py" in status


def test_real_git_import_conflict_gets_a_clean_draft(tmp_path: Path) -> None:
    repo = make_conflict(
        tmp_path,
        "mod.py",
        "import os\n",
        "import os\nimport json\n",
        "import os\nimport sys\n",
    )
    content = (repo / "mod.py").read_text()
    draft = MergeConflictPatchAgent().propose_resolution("mod.py", content, target_branch="x")
    assert draft.status == "draft_ready"
    assert draft.verification.passed is True
    assert draft.proposed_content is not None
    for line in ("import os", "import json", "import sys"):
        assert line in draft.proposed_content
    assert "<<<<<<<" not in draft.proposed_content


# --- New: GitHub App client over a real local HTTP server -------------------


class RecordingHandler(BaseHTTPRequestHandler):
    seen: list[dict[str, Any]] = []

    def do_POST(self) -> None:  # noqa: N802 (name fixed by http.server)
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length) or b"{}")
        RecordingHandler.seen.append(
            {"path": self.path, "auth": self.headers.get("Authorization"), "body": body}
        )
        reply = json.dumps({"id": 99}).encode()
        self.send_response(201)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *args: Any) -> None:
        return


def test_urllib_transport_posts_json_to_a_local_server() -> None:
    RecordingHandler.seen = []
    server = HTTPServer(("127.0.0.1", 0), RecordingHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/repos/o/r/issues/5/comments"
        reply = UrllibHttpTransport(timeout=5).request_json(
            "POST", url, headers={"Content-Type": "application/json"}, payload={"body": "hi"}
        )
    finally:
        server.shutdown()
        server.server_close()
    assert reply == {"id": 99}
    assert RecordingHandler.seen[0]["body"] == {"body": "hi"}
    assert RecordingHandler.seen[0]["path"].endswith("/issues/5/comments")


@dataclass
class StubHttp:
    token_permissions: dict[str, str]
    calls: list[tuple[str, str, dict[str, Any] | None]]

    def request_json(self, method, url, headers, payload=None):
        self.calls.append((method, url, payload))
        if url.endswith("/access_tokens"):
            return {
                "token": "ghs_fake",
                "expires_at": "2099-01-01T00:00:00Z",
                "permissions": self.token_permissions,
            }
        return {"id": 1, "auth": headers["Authorization"]}


def make_client(permissions: dict[str, str]) -> tuple[GitHubAppCommentClient, StubHttp]:
    stub = StubHttp(permissions, [])
    manager = GitHubAppTokenManager(
        app_id="1",
        installation_id="2",
        jwt_signer=lambda app_id, now: "jwt",
        transport=stub,
    )
    client = GitHubAppCommentClient(token_manager=manager, owner="o", repo="r", transport=stub)
    return client, stub


def test_comment_client_uses_issue_comments_endpoint_and_caches_token() -> None:
    client, stub = make_client(dict(ALLOWED_APP_PERMISSIONS))
    client.post_pr_comment(5, "one")
    client.post_pr_comment(5, "two")
    token_calls = [c for c in stub.calls if c[1].endswith("/access_tokens")]
    comment_calls = [c for c in stub.calls if c[1].endswith("/issues/5/comments")]
    assert len(token_calls) == 1
    assert len(comment_calls) == 2
    assert comment_calls[0][2] == {"body": "one"}


def test_comment_client_refuses_a_token_with_extra_power() -> None:
    bad = dict(ALLOWED_APP_PERMISSIONS)
    bad["contents"] = "write"
    client, stub = make_client(bad)
    try:
        client.post_pr_comment(5, "hi")
    except PermissionError:
        pass
    else:
        raise AssertionError("a token with contents=write must be refused")
    assert [c for c in stub.calls if c[1].endswith("/comments")] == []


# --- New: helper functions that had no direct tests -------------------------


def test_python_symbols_ast_path() -> None:
    lines = ["import os", "from a.b import c", "async def run(): pass", "class K: pass"]
    assert _extract_python_symbols(lines) == ("import:os", "import:a.b", "run", "K")


def test_python_symbols_fall_back_to_regex_when_code_does_not_parse() -> None:
    lines = ["def broken(:", "class Thing", "import os", "from a.b import c"]
    assert _extract_python_symbols(lines) == ("broken", "Thing", "import:os", "import:a.b")


def test_every_hunk_label_is_reachable() -> None:
    assert _classify_hunk("a.py", ["x = 1  "], ["  x = 1"], None) == "whitespace_only"
    assert _classify_hunk("a.py", [], ["x = 1"], None) == "deletion_vs_modification"
    assert _classify_hunk("a.py", ["x = 1"], [], None) == "deletion_vs_modification"
    assert _classify_hunk("a.py", ["import os"], ["import sys"], None) == "import_conflict"
    assert _classify_hunk("a.json", ['{"a": 1}'], ['{"a": 2}'], None) == "config_or_manifest"
    assert _classify_hunk("a.py", ["x = 1"], ["x = 2"], [""]) == "both_added"
    assert _classify_hunk("a.py", ["x = 1"], ["x = 2"], ["x = 0"]) == "same_region_edit"


def test_whitespace_only_description_matches_what_the_code_checks() -> None:
    content = "<<<<<<< ours\nx = 1  \n=======\n  x = 1\n>>>>>>> theirs\n"
    hunk = parse_conflict_markers(content, file_path="a.py")[0]
    assert hunk.conflict_type == "whitespace_only"
    text = _describe_hunk(hunk)
    assert "after trimming" in text
    assert "non-whitespace tokens" not in text


def test_commit_entry_breaking_and_pr_number() -> None:
    bang = parse_commit_entry("abc", "feat(api)!: drop v1 (#12)")
    assert (bang.commit_type, bang.scope, bang.breaking, bang.pr_number) == (
        "feat",
        "api",
        True,
        "12",
    )
    body = parse_commit_entry("abc", "fix: a thing", body="BREAKING CHANGE: removed x")
    assert body.breaking is True
    plain = parse_commit_entry("abc", "just words")
    assert (plain.commit_type, plain.breaking, plain.pr_number) == ("other", False, None)


@dataclass
class Reply:
    content: Any


def test_model_text_joins_list_replies_and_skips_unknown_parts() -> None:
    reply = Reply(["first", {"text": "second"}, {"image": "x"}, 5])
    assert _extract_model_text(reply) == "first\nsecond"
    assert _extract_model_text(Reply("  plain  ")) == "plain"


def test_changelog_skips_every_kind_of_merge_commit() -> None:
    commits = [
        {"sha": "1", "subject": "Merge pull request #3 from a/b"},
        {"sha": "2", "subject": "Merge branch 'x' into y"},
        {"sha": "3", "subject": "Merge remote-tracking branch 'origin/x'"},
        {"sha": "4", "subject": "feat: real change"},
    ]
    draft = GitHelper().draft_changelog(commits)
    assert draft.commit_count == 1
    assert "real change" in draft.markdown
    assert "Merge" not in draft.markdown


# --- New: the full workflow with a conflict, and the swarm accessors --------

CONFLICT_TEXT = "import os\n<<<<<<< ours\nimport json\n=======\nimport sys\n>>>>>>> theirs\n"


def test_workflow_with_a_conflict_audits_every_agent() -> None:
    swarm = GitHubSwarmGraph()
    result = swarm.run_pr_workflow(make_pr(), conflicted_files={"mod.py": CONFLICT_TEXT})
    agents = [entry.agent for entry in result.audit_trail]
    assert agents == ["controller", "pr_reviewer", "pr_summary", "git_helper", "conflict_patch"]
    assert result.conflict_explanation is not None
    assert len(result.conflict_patches) == 1
    assert all(entry.verdict == "allow" for entry in result.audit_trail)
    assert result.to_dict()["pr_number"] == 7


def test_swarm_exposes_its_agents_and_policies() -> None:
    swarm = GitHubSwarmGraph()
    assert set(swarm.policies) == {
        "controller",
        "git_helper",
        "conflict_patch",
        "pr_reviewer",
        "pr_summary",
    }
    assert swarm.git_helper.policy is swarm.policies["git_helper"]
    assert swarm.conflict_agent.policy is swarm.policies["conflict_patch"]
    assert swarm.reviewer is not None
    assert swarm.summary_agent is not None


def test_controller_reports_bad_branch_and_bad_commit() -> None:
    swarm = GitHubSwarmGraph()
    report = swarm.run_controller("BadName", ["random words"])
    assert report.passed is False
    assert report.branch_errors and report.commit_errors


# --- T096 done-when: 3 trial conflicts get a draft, nothing is committed ----------


def test_three_trial_conflicts_get_drafts_and_nothing_is_committed(tmp_path: Path) -> None:
    trials = (
        (
            "same-edit",
            "calc.py",
            "def f():\n    return 1\n",
            "def f():\n    return 3\n",
            "def f():\n    return 2\n",
        ),
        ("imports", "mod.py", "import os\n", "import os\nimport json\n", "import os\nimport sys\n"),
        ("delete-vs-edit", "util.py", "a = 1\nb = 2\n", "a = 1\n", "a = 1\nb = 3\n"),
    )
    for folder, name, base, ours, theirs in trials:
        repo = make_conflict(tmp_path, name, base, ours, theirs, folder=folder)
        head_before = git(repo, "rev-parse", "HEAD").stdout
        content = (repo / name).read_text()
        draft = MergeConflictPatchAgent().propose_resolution(name, content, target_branch="x")
        assert draft.status != "refused", folder
        assert draft.unified_diff or draft.status == "needs_manual_resolution", folder
        assert draft.requires_human_approval is True
        assert draft.applied is False and draft.committed is False
        assert git(repo, "rev-parse", "HEAD").stdout == head_before, f"{folder} moved HEAD"
        assert f"UU {name}" in git(repo, "status", "--porcelain").stdout, folder
        assert (repo / name).read_text() == content
