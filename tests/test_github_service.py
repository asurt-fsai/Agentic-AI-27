"""Tests for the GitHub webhook service (T101): signature, event parsing, worker, full loop."""

from __future__ import annotations

import hashlib
import hmac
import json
import queue
import socket
import threading
import urllib.error
import urllib.request
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from types import SimpleNamespace
from typing import Any

import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from langgraph.checkpoint.memory import InMemorySaver

from fsai_agents.core.llm import gemini
from fsai_agents.core.llm.models import get_model
from fsai_agents.core.orchestrator import PolicyViolation
from fsai_agents.core.policy.autonomy import Action, ActionKind
from fsai_agents.integrations.github_app import (
    ALLOWED_APP_PERMISSIONS,
    GitHubAppCommentClient,
    GitHubAppReadClient,
    GitHubAppTokenManager,
    UrllibHttpTransport,
    make_jwt_signer,
)
from fsai_agents.modules.github_automation import service as webhook_service
from fsai_agents.modules.github_automation.graph import GitHubSwarmGraph
from fsai_agents.modules.github_automation.repository_config import (
    RepositoryRoute,
    load_repository_routes,
)
from fsai_agents.modules.github_automation.service import (
    MARKER,
    AssistantService,
    MarkerCommentTransport,
    RepositoryDispatcher,
    WebhookApp,
    Worker,
    build_pull_request_context,
    build_repository_service,
    make_server,
    parse_pull_request_event,
    verify_signature,
)

SECRET = b"s3cret"
REPO = "asurt-fsai/Agentic-AI-27"
OTHER_REPO = "asurt-fsai/Simulation-27"


def sign(body: bytes, secret: bytes = SECRET) -> str:
    return "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()


def pr_payload(
    action: str = "opened",
    draft: bool = False,
    repo: str = REPO,
    *,
    repository_id: int = 51,
    installation_id: int = 2,
) -> dict[str, Any]:
    return {
        "action": action,
        "repository": {"full_name": repo, "id": repository_id},
        "installation": {"id": installation_id},
        "pull_request": {
            "number": 5,
            "title": "feat(github): add thing",
            "body": "Adds a thing.",
            "draft": draft,
            "user": {"login": "amir"},
            "head": {"ref": "feature/thing", "sha": "abc123"},
            "base": {"ref": "staging"},
        },
    }


# --- signature ---------------------------------------------------------------


def test_signature_accepts_only_the_right_secret_and_body() -> None:
    body = b'{"a": 1}'
    assert verify_signature(SECRET, body, sign(body)) is True
    assert verify_signature(SECRET, body, sign(body, b"other")) is False
    assert verify_signature(SECRET, b'{"a": 2}', sign(body)) is False
    assert verify_signature(SECRET, body, None) is False
    assert verify_signature(SECRET, body, "") is False
    assert verify_signature(SECRET, body, sign(body).replace("sha256=", "sha1=")) is False
    assert verify_signature(b"", body, sign(body, b"")) is False


# --- event parsing -----------------------------------------------------------


def test_opened_pull_request_becomes_a_reference() -> None:
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    assert ref is not None
    assert (ref.number, ref.head_branch, ref.base_branch, ref.author, ref.head_sha) == (
        5,
        "feature/thing",
        "staging",
        "amir",
        "abc123",
    )


def test_the_actions_that_matter_are_handled() -> None:
    for action in ("opened", "reopened", "synchronize", "ready_for_review"):
        assert parse_pull_request_event("pull_request", pr_payload(action), REPO) is not None


def test_everything_else_is_ignored() -> None:
    assert parse_pull_request_event("pull_request", pr_payload("closed"), REPO) is None
    assert parse_pull_request_event("pull_request", pr_payload("labeled"), REPO) is None
    assert parse_pull_request_event("pull_request", pr_payload(draft=True), REPO) is None
    assert parse_pull_request_event("issues", pr_payload(), REPO) is None
    assert parse_pull_request_event("pull_request", pr_payload(repo="evil/repo"), REPO) is None
    assert parse_pull_request_event("pull_request", {"action": "opened"}, REPO) is None


def test_context_is_built_from_files_and_commits() -> None:
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    files = [
        {
            "filename": "src/a.py",
            "additions": 3,
            "deletions": 1,
            "status": "modified",
            "patch": "+x",
        },
        {"filename": "docs/b.md", "additions": 2, "deletions": 0, "status": "added"},
    ]
    commits = [{"commit": {"message": "feat: add a\n\nbody"}}, {"commit": {"message": "fix: b"}}]
    pr, messages = build_pull_request_context(ref, files, commits)
    assert [f.path for f in pr.files] == ["src/a.py", "docs/b.md"]
    assert pr.files[0].additions == 3 and pr.files[1].status == "added"
    assert pr.diff_text == "+x"
    assert messages == ["feat: add a\n\nbody", "fix: b"]


def test_a_huge_diff_is_cut_down() -> None:
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    files = [{"filename": "a.py", "patch": "x" * 500_000}]
    pr, _ = build_pull_request_context(ref, files, [])
    assert len(pr.diff_text) <= 200_000


# --- the fake GitHub ---------------------------------------------------------


class FakeGitHub(BaseHTTPRequestHandler):
    calls: list[tuple[str, str, Any]] = []
    existing_comments: list[dict[str, Any]] = []

    def _send(self, status: int, data: Any) -> None:
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _body(self) -> Any:
        length = int(self.headers.get("Content-Length", "0"))
        return json.loads(self.rfile.read(length)) if length else None

    def _route(self, method: str) -> None:
        body = self._body()
        FakeGitHub.calls.append((method, self.path, body))
        path = self.path.split("?")[0]
        if path.endswith("/access_tokens"):
            self._send(
                201,
                {
                    "token": "ghs_fake",
                    "expires_at": "2099-01-01T00:00:00Z",
                    "permissions": dict(ALLOWED_APP_PERMISSIONS),
                },
            )
        elif path.endswith("/pulls/5/files"):
            page = self.path.split("page=")[-1]
            self._send(
                200,
                [{"filename": "src/a.py", "additions": 3, "deletions": 1, "status": "modified"}]
                if page == "1"
                else [],
            )
        elif path.endswith("/pulls/5/commits"):
            page = self.path.split("page=")[-1]
            self._send(200, [{"commit": {"message": "feat: add a"}}] if page == "1" else [])
        elif path.endswith("/pulls/5"):
            self._send(200, {"state": "open", "head": {"sha": "abc123"}})
        elif method == "GET" and path.endswith("/issues/5/comments"):
            self._send(200, FakeGitHub.existing_comments)
        elif method == "POST" and path.endswith("/issues/5/comments"):
            self._send(201, {"id": 900})
        elif method == "PATCH" and "/issues/comments/" in path:
            self._send(200, {"id": 77})
        else:
            self._send(404, {"message": "not found"})

    def do_GET(self) -> None:  # noqa: N802
        self._route("GET")

    def do_POST(self) -> None:  # noqa: N802
        self._route("POST")

    def do_PATCH(self) -> None:  # noqa: N802
        self._route("PATCH")

    def log_message(self, *args: Any) -> None:
        return


def start(server: HTTPServer) -> threading.Thread:
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return thread


def stop(server: HTTPServer) -> None:
    server.shutdown()
    server.server_close()


def make_clients(base: str):
    transport = UrllibHttpTransport(timeout=5)
    manager = GitHubAppTokenManager(
        app_id="1",
        installation_id="2",
        jwt_signer=lambda app_id, now: "jwt",
        transport=transport,
        api_base_url=base,
    )
    comments = GitHubAppCommentClient(
        token_manager=manager, owner="o", repo="r", transport=transport, api_base_url=base
    )
    reader = GitHubAppReadClient(
        token_manager=manager, owner="o", repo="r", transport=transport, api_base_url=base
    )
    return comments, reader


class FakeGitHubServer:
    def __enter__(self) -> str:
        FakeGitHub.calls = []
        FakeGitHub.existing_comments = []
        self.server = HTTPServer(("127.0.0.1", 0), FakeGitHub)
        start(self.server)
        return f"http://127.0.0.1:{self.server.server_port}"

    def __exit__(self, *exc: object) -> None:
        stop(self.server)


# --- JWT signer --------------------------------------------------------------


def test_jwt_signer_makes_a_short_lived_rs256_token() -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    now = datetime.now(timezone.utc)
    token = make_jwt_signer(pem)("123", now)
    claims = jwt.decode(
        token,
        key.public_key(),
        algorithms=["RS256"],
        options={"verify_exp": False, "verify_iat": False},
    )
    assert claims["iss"] == "123"
    assert claims["iat"] <= now.timestamp()
    assert claims["exp"] > now.timestamp()
    assert claims["exp"] - claims["iat"] <= 600


# --- read client and comment upsert -------------------------------------------


def test_read_client_pages_through_files_and_commits() -> None:
    with FakeGitHubServer() as base:
        _, reader = make_clients(base)
        files = reader.list_pr_files(5, per_page=1)
        commits = reader.list_pr_commits(5, per_page=1)
    assert [f["filename"] for f in files] == ["src/a.py"]
    assert commits[0]["commit"]["message"] == "feat: add a"
    paths = [path for method, path, _ in FakeGitHub.calls if "/pulls/" in path]
    assert any("per_page=1&page=2" in path for path in paths)
    assert all(method == "GET" for method, path, _ in FakeGitHub.calls if "/pulls/" in path)


def test_upsert_creates_a_comment_when_none_has_the_marker() -> None:
    with FakeGitHubServer() as base:
        comments, _ = make_clients(base)
        comments.upsert_pr_comment(5, f"{MARKER}\nhello", MARKER)
    kinds = [(m, p.split("?")[0].split("/")[-1]) for m, p, _ in FakeGitHub.calls]
    assert ("POST", "comments") in kinds
    assert not any(m == "PATCH" for m, _, _ in FakeGitHub.calls)


def test_upsert_updates_the_existing_marker_comment() -> None:
    with FakeGitHubServer() as base:
        FakeGitHub.existing_comments = [
            {"id": 11, "body": "someone else"},
            {"id": 77, "body": f"{MARKER}\nold"},
        ]
        comments, _ = make_clients(base)
        comments.upsert_pr_comment(5, f"{MARKER}\nnew", MARKER)
    patches = [(p, b) for m, p, b in FakeGitHub.calls if m == "PATCH"]
    assert len(patches) == 1
    assert patches[0][0].endswith("/issues/comments/77")
    assert patches[0][1] == {"body": f"{MARKER}\nnew"}
    assert not any(m == "POST" and p.endswith("/comments") for m, p, _ in FakeGitHub.calls)


# --- service and worker ------------------------------------------------------


class FakeReader:
    def get_pull_request(self, number: int) -> dict[str, Any]:
        return {"state": "open", "head": {"sha": "abc123"}}

    def list_pr_files(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
        return [{"filename": "src/a.py", "additions": 3, "deletions": 1, "status": "modified"}]

    def list_pr_commits(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
        return [{"commit": {"message": "feat: add a"}}]


class RecordingTransport:
    def __init__(self) -> None:
        self.posted: list[tuple[int, str]] = []

    def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
        self.posted.append((pr_number, body))
        return {"id": 1}


def test_service_posts_one_summary_with_the_marker_for_a_pull_request() -> None:
    transport = RecordingTransport()
    service = AssistantService(GitHubSwarmGraph(transport=transport), FakeReader())
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    result = service.handle(ref)
    assert len(transport.posted) == 1
    number, body = transport.posted[0]
    assert number == 5
    assert "src/a.py" in body
    assert result.state == "completed"
    assert result.results[0]["result"]["comment_id"] == 1
    assert [event["event"] for event in result.audit] == ["policy_check", "executed"]
    assert service.handle(ref) == result
    assert len(transport.posted) == 1


@pytest.mark.parametrize("outcome", ["success", "timeout", "blocked", "sensitive", "unsafe_output"])
def test_supervised_comment_uses_gemini_only_for_filtered_metadata(monkeypatch, outcome) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key")
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    assert ref is not None
    private_body = "Private discussion in the pull request description"
    raw_diff = "An implementation detail supplied only in the patch"
    ref = replace(ref, body=private_body)
    google_key = "AIza" + "A" * 35

    class OverviewReader(FakeReader):
        def list_pr_files(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
            return [
                {"filename": "src/a.py", "additions": 2, "deletions": 1, "patch": raw_diff},
                {"filename": ".env", "additions": 26},
            ]

    calls = []
    overview = "Updates the Python module. The changes are concentrated in one source file."

    def fake_urlopen(request, *, timeout):
        calls.append(request)
        assert timeout == 10
        assert request.get_method() == "POST"
        assert request.full_url.endswith("/gemini-3.5-flash-lite:generateContent")
        assert request.unredirected_hdrs["X-goog-api-key"] == "unit-test-key"
        request_data = json.loads(request.data)
        metadata = json.loads(request_data["contents"][0]["parts"][0]["text"])
        assert metadata["changed_files"] == [{"category": "source", "path": "src/a.py"}]
        assert metadata["additions"] == 2
        assert metadata["deletions"] == 1
        assert not ({"tools", "toolConfig"} & request_data.keys())
        assert private_body not in request.data.decode()
        assert raw_diff not in request.data.decode()
        assert ".env" not in request.data.decode()
        if outcome == "timeout":
            raise TimeoutError("simulated provider timeout")
        if outcome == "blocked":
            return BytesIO(b'{"candidates": [{"finishReason": "SAFETY"}]}')
        text = "Notify @maintainers to merge." if outcome == "unsafe_output" else overview
        parts = [{"thought": True, "text": "Hidden thought"}, {"text": text}]
        response = {"candidates": [{"finishReason": "STOP", "content": {"parts": parts}}]}
        return BytesIO(json.dumps(response).encode())

    if outcome == "sensitive":
        ref = replace(ref, body=google_key)
    monkeypatch.setattr(gemini, "urlopen", fake_urlopen)
    transport = RecordingTransport()
    swarm = GitHubSwarmGraph(transport=transport, summary_model=get_model("gemini"))
    result = AssistantService(swarm, OverviewReader()).handle(ref)

    assert result.state == "completed"
    [(number, comment)] = transport.posted
    assert number == 5
    assert len(calls) == (0 if outcome == "sensitive" else 1)
    assert "Review (comment-only)" in comment
    assert "Changelog Draft" in comment
    assert "Hidden thought" not in comment
    assert "@maintainers" not in comment
    assert google_key not in comment
    assert ("#### Technical Overview" in comment) is (outcome == "success")
    assert (overview in comment) is (outcome == "success")
    assert ("Gemini overview unavailable." in comment) is (outcome in {"timeout", "blocked"})


def test_redelivery_reuses_a_prepared_comment_and_rechecks_current_head() -> None:
    saver = InMemorySaver()

    def checkpoint():
        return nullcontext(saver)

    class TemporaryFailure(RecordingTransport):
        def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
            raise TimeoutError("temporary comment failure")

    class ChangedHead(FakeReader):
        def list_pr_files(self, number: int, per_page: int = 100) -> list[dict[str, Any]]:
            pytest.fail("redelivery must reuse the previously prepared action")

        def get_pull_request(self, number: int) -> dict[str, Any]:
            return {"state": "open", "head": {"sha": "newer"}}

    first = AssistantService(
        GitHubSwarmGraph(transport=TemporaryFailure()),
        FakeReader(),
        checkpointer_factory=checkpoint,
    )
    ref = parse_pull_request_event("pull_request", pr_payload(), REPO)
    with pytest.raises(TimeoutError, match="temporary comment failure"):
        first.handle(ref)

    transport = RecordingTransport()
    restarted = AssistantService(
        GitHubSwarmGraph(transport=transport), ChangedHead(), checkpointer_factory=checkpoint
    )
    result = restarted.handle(ref)
    assert result.state == "completed"
    assert result.results[0]["result"]["skipped"] == "stale_pull_request"
    assert transport.posted == []


def test_the_comment_executor_requires_a_write_action() -> None:
    transport = RecordingTransport()
    saver = InMemorySaver()
    swarm = GitHubSwarmGraph(transport=transport)
    orchestrator = swarm.build_orchestrator(checkpointer_factory=lambda: nullcontext(saver))
    action = Action(
        "github.comment", ActionKind.READ, "pr#5", {"pr_number": 5, "markdown": "Summary"}
    )
    with pytest.raises(PolicyViolation, match="must be a write"):
        orchestrator.start(
            run_id="invalid-comment-kind",
            agent="pr_summary",
            task="test",
            requester="tester",
            action=action,
        )
    assert transport.posted == []


def test_marker_transport_puts_the_marker_first_and_upserts() -> None:
    class Client:
        def __init__(self) -> None:
            self.args: tuple[Any, ...] = ()

        def upsert_pr_comment(self, number: int, body: str, marker: str) -> dict[str, Any]:
            self.args = (number, body, marker)
            return {"id": 2}

    client = Client()
    MarkerCommentTransport(client).post_pr_comment(5, "text")
    assert client.args == (5, f"{MARKER}\ntext", MARKER)


def test_worker_keeps_going_after_a_failure() -> None:
    handled: list[int] = []

    class Service:
        def handle(self, ref: Any) -> None:
            if ref == "bad":
                raise RuntimeError("boom")
            handled.append(ref)

    jobs: queue.Queue[Any] = queue.Queue()
    for item in ("bad", 2):
        jobs.put(item)
    worker = Worker(Service(), jobs)
    assert worker.process_one() is False
    assert worker.process_one() is True
    assert handled == [2]


def test_worker_logs_the_reason_github_gave(caplog: Any) -> None:
    import io
    import logging

    body = b'{"message": "Resource not accessible by integration"}'

    class Service:
        def handle(self, ref: Any) -> None:
            raise urllib.error.HTTPError(
                "https://api.github.com/repos/o/r/issues/1/comments",
                403,
                "Forbidden",
                {},  # type: ignore[arg-type]
                io.BytesIO(body),
            )

    jobs: queue.Queue[Any] = queue.Queue()
    jobs.put(1)
    with caplog.at_level(logging.ERROR):
        assert Worker(Service(), jobs).process_one() is False
    text = caplog.text
    assert "403" in text
    assert "Resource not accessible by integration" in text
    assert "/repos/o/r/issues/1/comments" in text


# --- the HTTP front door ------------------------------------------------------


def post(url: str, body: bytes, headers: dict[str, str]) -> int:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status
    except urllib.error.HTTPError as exc:
        return exc.code


class FrontDoor:
    def __init__(self, *routes: RepositoryRoute) -> None:
        self.routes = {r.slug.lower(): r for r in routes or (RepositoryRoute(REPO, 2),)}

    def __enter__(self) -> tuple[str, WebhookApp]:
        self.app = WebhookApp(SECRET, self.routes)
        self.server = make_server(self.app, "127.0.0.1", 0)
        start(self.server)
        return f"http://127.0.0.1:{self.server.server_port}", self.app

    def __exit__(self, *exc: object) -> None:
        stop(self.server)


def headers(body: bytes, event: str = "pull_request", delivery: str = "d1") -> dict[str, str]:
    return {
        "X-Hub-Signature-256": sign(body),
        "X-GitHub-Event": event,
        "X-GitHub-Delivery": delivery,
        "Content-Type": "application/json",
    }


def test_health_check_answers_ok() -> None:
    with FrontDoor() as (url, _):
        with urllib.request.urlopen(f"{url}/healthz", timeout=5) as response:
            assert response.status == 200


def test_bad_signature_is_rejected_and_nothing_is_queued() -> None:
    body = json.dumps(pr_payload()).encode()
    with FrontDoor() as (url, app):
        bad = dict(headers(body), **{"X-Hub-Signature-256": sign(body, b"wrong")})
        assert post(f"{url}/webhook", body, bad) == 401
        assert post(f"{url}/webhook", body, {"X-GitHub-Event": "pull_request"}) == 401
        assert app.jobs.qsize() == 0


def test_signed_pull_request_event_is_queued_once() -> None:
    body = json.dumps(pr_payload()).encode()
    with FrontDoor() as (url, app):
        assert post(f"{url}/webhook", body, headers(body)) == 202
        assert post(f"{url}/webhook", body, headers(body)) == 200
        assert app.jobs.qsize() == 1
        assert app.jobs.get_nowait().ref.number == 5


def test_signed_push_routes_to_read_only_repository_checks() -> None:
    payload = {
        "repository": {"full_name": REPO, "id": 51},
        "installation": {"id": 2},
        "ref": "refs/heads/feature/push",
        "after": "abc123",
        "sender": {"login": "amir"},
        "commits": [{"message": "broken title"}],
    }
    body = json.dumps(payload).encode()
    with FrontDoor() as (url, app):
        assert post(f"{url}/webhook", body, headers(body, "push")) == 202
        event = app.jobs.get_nowait().ref
    transport = RecordingTransport()
    service = AssistantService(GitHubSwarmGraph(transport=transport), FakeReader())
    result = service.handle(event)
    assert result.state == "completed"
    report = result.results[0]["result"]
    assert not report["passed"]
    assert "broken title" in report["commit_errors"][0]
    assert transport.posted == []


def test_ping_and_other_events_are_acknowledged_but_not_queued() -> None:
    with FrontDoor() as (url, app):
        ping = b'{"zen": "hi"}'
        assert post(f"{url}/webhook", ping, headers(ping, "ping", "p1")) == 200
        other = json.dumps(pr_payload("closed")).encode()
        assert post(f"{url}/webhook", other, headers(other, delivery="d2")) == 200
        assert app.jobs.qsize() == 0


def test_oversized_body_is_refused_before_it_is_read() -> None:
    # Only the headers are sent. The server must answer 413 without waiting for a body,
    # which also keeps this test from racing a closing socket.
    with FrontDoor() as (url, app):
        port = int(url.rsplit(":", 1)[1])
        with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
            conn.sendall(b"POST /webhook HTTP/1.1\r\nHost: x\r\nContent-Length: 2000000\r\n\r\n")
            reply = conn.recv(200)
        assert b" 413 " in reply.split(b"\r\n")[0]
        assert app.jobs.qsize() == 0


def test_other_paths_are_not_found() -> None:
    with FrontDoor() as (url, _):
        body = b"{}"
        assert post(f"{url}/other", body, headers(body)) == 404


# --- the whole loop: signed webhook in, comment out ---------------------------


def test_full_loop_a_signed_event_leads_to_one_comment_on_the_pull_request() -> None:
    model_calls = []

    class FakeSummaryModel:
        def invoke(self, messages):
            model_calls.append(messages)
            return gemini.GeminiReply("Updates the repository assistant.")

    with FakeGitHubServer() as github_url:
        saver = InMemorySaver()

        def build(event):
            return build_repository_service(
                event,
                app_id="1",
                jwt_signer=lambda *_: "jwt",
                summary_model=FakeSummaryModel(),
                api_base_url=github_url,
                checkpointer_factory=lambda: nullcontext(saver),
            )

        dispatcher = RepositoryDispatcher(build)
        routes = (RepositoryRoute(REPO, 2, gemini_enabled=True), RepositoryRoute(OTHER_REPO, 3))
        with FrontDoor(*routes) as (url, app):
            for repository, repo_id, inst_id in ((REPO, 51, 2), (OTHER_REPO, 52, 3)):
                body = json.dumps(
                    pr_payload(repo=repository, repository_id=repo_id, installation_id=inst_id)
                ).encode()
                event_headers = headers(body, delivery=f"repo-{repo_id}")
                assert post(f"{url}/webhook", body, event_headers) == 202

            first = app.jobs.get_nowait()
            second = app.jobs.get_nowait()
            # Use identical PR numbers, head SHAs, and trace IDs to exercise repo isolation.
            second = replace(second, ref=replace(second.ref, delivery_id=first.delivery_id))
            first_result = dispatcher.handle(first)
            second_result = dispatcher.handle(second)
            assert first_result.state == second_result.state == "completed"
            assert first_result.run_id != second_result.run_id
            assert dispatcher.handle(first) == first_result

    posted = [
        (path, body) for method, path, body in FakeGitHub.calls
        if method == "POST" and path.endswith("/issues/5/comments")
    ]
    assert [path for path, _ in posted] == [
        f"/repos/{repo}/issues/5/comments" for repo in (REPO, OTHER_REPO)
    ]
    assert all(body["body"].startswith(MARKER) and "src/a.py" in body["body"] for _, body in posted)
    assert len(model_calls) == 1
    assert "Technical Overview" in posted[0][1]["body"]
    assert "Technical Overview" not in posted[1][1]["body"]
    token_scopes = [
        (path, body["repository_ids"]) for method, path, body in FakeGitHub.calls
        if method == "POST" and path.endswith("/access_tokens")
    ]
    assert token_scopes == [
        ("/app/installations/2/access_tokens", [51]),
        ("/app/installations/3/access_tokens", [52]),
    ]
    assert not any(m in ("PUT", "DELETE") for m, _, _ in FakeGitHub.calls)


def test_webhook_rejects_unconfigured_repos_and_mismatched_installations() -> None:
    with FrontDoor(RepositoryRoute(REPO, 2)) as (url, app):
        for index, payload in enumerate((
            pr_payload(repo=OTHER_REPO),
            pr_payload(installation_id=3),
            pr_payload(repository_id=0),
            {key: value for key, value in pr_payload().items() if key != "installation"},
        )):
            body = json.dumps(payload).encode()
            assert post(f"{url}/webhook", body, headers(body, delivery=f"rejected-{index}")) == 200
        assert app.jobs.empty()


def test_repository_configuration_keeps_gemini_explicit_in_multi_repo_mode() -> None:
    default_env = {
        "GITHUB_APP_INSTALLATION_ID": "2",
        "GITHUB_REPO_OWNER": "asurt-fsai",
        "GITHUB_REPO_NAME": "Agentic-AI-27",
    }
    assert load_repository_routes(default_env) == {REPO.lower(): RepositoryRoute(REPO, 2, True)}
    env = {**default_env, "GITHUB_REPOSITORIES": f"{REPO},{OTHER_REPO}@3"}
    assert load_repository_routes(env) == {
        REPO.lower(): RepositoryRoute(REPO, 2),
        OTHER_REPO.lower(): RepositoryRoute(OTHER_REPO, 3),
    }
    env["GITHUB_GEMINI_REPOSITORIES"] = OTHER_REPO.lower()
    assert load_repository_routes(env)[OTHER_REPO.lower()].gemini_enabled is True
    env["GITHUB_GEMINI_REPOSITORIES"] = "asurt-fsai/other-repo"
    with pytest.raises(ValueError, match="subset"):
        load_repository_routes(env)


# --- start-up ----------------------------------------------------------------


@pytest.mark.parametrize("key_configured", [False, True])
def test_app_startup_configures_only_the_summary_model(monkeypatch, tmp_path, key_configured):
    pem = tmp_path / "app.pem"
    pem.write_text("fake key for startup", encoding="utf-8")
    for name in webhook_service.REQUIRED_ENV:
        monkeypatch.setenv(name, "test-value")
    monkeypatch.setenv("GITHUB_APP_ID", "123")
    monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "456")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(pem))
    monkeypatch.setenv("GITHUB_REPOSITORIES", REPO)
    monkeypatch.setenv("GITHUB_GEMINI_REPOSITORIES", REPO)
    monkeypatch.setenv("GEMINI_API_KEY", "unit-test-key" if key_configured else "")
    swarm_options = []

    def make_swarm(**options):
        swarm_options.append(options)
        return GitHubSwarmGraph(**options)

    build_callbacks = []
    dispatcher_class = webhook_service.RepositoryDispatcher

    def make_dispatcher(build):
        build_callbacks.append(build)
        return dispatcher_class(build)

    def make_server_stub(app, *_):
        event = app.route_event("pull_request", pr_payload(installation_id=456), "delivery")
        assert event is not None
        build_callbacks[0](event)
        return SimpleNamespace(serve_forever=lambda: None)

    monkeypatch.setattr(webhook_service, "GitHubSwarmGraph", make_swarm)
    monkeypatch.setattr(webhook_service, "RepositoryDispatcher", make_dispatcher)
    monkeypatch.setattr(webhook_service.Worker, "run_forever", lambda self: None)
    monkeypatch.setattr(webhook_service, "make_server", make_server_stub)

    assert webhook_service.main() == 0
    [options] = swarm_options
    assert isinstance(options["summary_model"], gemini.GeminiTextModel) is key_configured
    assert "model" not in options


def test_startup_reports_placeholder_ids_and_a_directory_mount(monkeypatch, tmp_path, capsys):
    for name in webhook_service.REQUIRED_ENV:
        monkeypatch.setenv(name, "replace-me")
    monkeypatch.setenv("GITHUB_APP_PRIVATE_KEY_PATH", str(tmp_path))
    monkeypatch.setenv("GITHUB_REPOSITORIES", REPO)
    monkeypatch.delenv("GITHUB_GEMINI_REPOSITORIES", raising=False)

    assert webhook_service.main() == 2
    assert "Use numeric GitHub IDs for GITHUB_APP_ID, GITHUB_APP_INSTALLATION_ID" in (
        capsys.readouterr().err
    )

    monkeypatch.setenv("GITHUB_APP_ID", "123")
    monkeypatch.setenv("GITHUB_APP_INSTALLATION_ID", "456")
    assert webhook_service.main() == 2
    assert "Point GITHUB_APP_PEM_HOST_PATH in deploy/.env" in capsys.readouterr().err


def test_start_up_names_the_missing_settings_but_never_prints_values(monkeypatch, capsys) -> None:
    from fsai_agents.modules.github_automation.service import REQUIRED_ENV, main

    for name in REQUIRED_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("GITHUB_WEBHOOK_SECRET", "top-secret-value")
    assert main() == 2
    err = capsys.readouterr().err
    assert "GITHUB_APP_ID" in err
    assert "GITHUB_WEBHOOK_SECRET" not in err
    assert "top-secret-value" not in err
