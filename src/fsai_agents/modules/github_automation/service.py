"""Route signed GitHub events to supervised PR comments or read-only push reports."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import queue
import sys
import threading
import urllib.error
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Protocol

from langgraph.checkpoint.memory import InMemorySaver

from fsai_agents.core.orchestrator import RunStatus
from fsai_agents.core.orchestrator.checkpoint import get_checkpointer
from fsai_agents.core.policy.autonomy import Action, ActionKind
from fsai_agents.core.policy.sensitivity import find_sensitive_content
from fsai_agents.integrations.github_app import (
    GitHubAppCommentClient,
    GitHubAppReadClient,
    GitHubAppTokenManager,
    make_jwt_signer,
)
from fsai_agents.modules.github_automation.graph import GitHubSwarmGraph
from fsai_agents.modules.github_automation.pr_summary_agent import (
    ChangedFile,
    PullRequestContext,
)

log = logging.getLogger("github_assistant")

MARKER = "<!-- fsai-repo-assistant:summary -->"
HANDLED_ACTIONS = frozenset({"opened", "reopened", "synchronize", "ready_for_review"})
MAX_BODY_BYTES = 1_000_000
MAX_DIFF_CHARS = 200_000
MAX_COMMENT_CHARS = 60_000
SEEN_DELIVERIES = 1000

REQUIRED_ENV = (
    "GITHUB_APP_ID",
    "GITHUB_APP_INSTALLATION_ID",
    "GITHUB_APP_PRIVATE_KEY_PATH",
    "GITHUB_WEBHOOK_SECRET",
    "GITHUB_REPO_OWNER",
    "GITHUB_REPO_NAME",
    "DATABASE_URL",
)


@dataclass(frozen=True)
class PullRequestRef:
    """The few fields of a webhook event that the worker needs."""

    number: int
    title: str
    body: str
    head_branch: str
    base_branch: str
    author: str
    head_sha: str
    delivery_id: str = ""


@dataclass(frozen=True)
class PushRef:
    branch: str
    head_sha: str
    author: str
    commit_titles: tuple[str, ...]
    delivery_id: str = ""


def verify_signature(secret: bytes, body: bytes, header: str | None) -> bool:
    """Check GitHub's `X-Hub-Signature-256` header in constant time."""
    if not secret or not header or not header.startswith("sha256="):
        return False
    expected = "sha256=" + hmac.new(secret, body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header)


def parse_pull_request_event(
    event: str, payload: dict[str, Any], expected_repo: str
) -> PullRequestRef | None:
    """Return a reference for the events we act on, otherwise None."""
    if event != "pull_request" or payload.get("action") not in HANDLED_ACTIONS:
        return None
    if payload.get("repository", {}).get("full_name") != expected_repo:
        return None
    pr = payload.get("pull_request")
    if not isinstance(pr, dict) or pr.get("draft"):
        return None
    try:
        return PullRequestRef(
            number=int(pr["number"]),
            title=str(pr.get("title", "")),
            body=str(pr.get("body") or ""),
            head_branch=str(pr["head"]["ref"]),
            base_branch=str(pr["base"]["ref"]),
            author=str(pr.get("user", {}).get("login", "")),
            head_sha=str(pr["head"].get("sha", "")),
        )
    except (KeyError, TypeError, ValueError):
        return None


def parse_push_event(payload: dict[str, Any], expected_repo: str) -> PushRef | None:
    repository = payload.get("repository")
    if not isinstance(repository, dict) or repository.get("full_name") != expected_repo:
        return None
    ref, head_sha = payload.get("ref"), payload.get("after")
    commits = payload.get("commits")
    if payload.get("deleted") or not isinstance(ref, str) or not ref.startswith("refs/heads/"):
        return None
    if not isinstance(head_sha, str) or not head_sha or not isinstance(commits, list):
        return None
    titles = []
    for commit in commits:
        if not isinstance(commit, dict) or not isinstance(commit.get("message"), str):
            return None
        line = commit["message"].partition("\n")[0].strip()
        titles.append("[sensitive commit title withheld]" if find_sensitive_content(line) else line)
    sender = payload.get("sender")
    author = str(sender.get("login", "")) if isinstance(sender, dict) else ""
    return PushRef(ref.removeprefix("refs/heads/"), head_sha, author, tuple(titles))


def build_pull_request_context(
    ref: PullRequestRef,
    files: list[dict[str, Any]],
    commits: list[dict[str, Any]],
) -> tuple[PullRequestContext, list[str]]:
    """Turn GitHub API data into the swarm's input and the commit messages."""
    changed = tuple(
        ChangedFile(
            path=str(item["filename"]),
            additions=int(item.get("additions", 0)),
            deletions=int(item.get("deletions", 0)),
            status=str(item.get("status", "modified")),
        )
        for item in files
    )
    diff_text = "\n".join(str(item.get("patch", "")) for item in files if item.get("patch"))
    pr = PullRequestContext(
        pr_number=ref.number,
        title=ref.title,
        head_branch=ref.head_branch,
        base_branch=ref.base_branch,
        author=ref.author,
        body=ref.body,
        files=changed,
        diff_text=diff_text[:MAX_DIFF_CHARS],
    )
    messages = [str(item.get("commit", {}).get("message", "")) for item in commits]
    return pr, messages


class UpsertClient(Protocol):
    def upsert_pr_comment(self, pr_number: int, body: str, marker: str) -> dict[str, Any]: ...


class MarkerCommentTransport:
    """Comment transport that keeps one marked comment per PR instead of adding new ones."""

    def __init__(self, client: UpsertClient) -> None:
        self._client = client

    def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
        return self._client.upsert_pr_comment(pr_number, f"{MARKER}\n{body}", MARKER)


class PullRequestReader(Protocol):
    def get_pull_request(self, number: int) -> dict[str, Any]: ...

    def list_pr_files(self, number: int, per_page: int = 100) -> list[dict[str, Any]]: ...

    def list_pr_commits(self, number: int, per_page: int = 100) -> list[dict[str, Any]]: ...


class AssistantService:
    """Run PR analysis and comment publication through the shared supervisor."""

    def __init__(
        self,
        swarm: GitHubSwarmGraph,
        reader: PullRequestReader,
        *,
        repository: str = "",
        checkpointer_factory=None,
    ) -> None:
        self._swarm = swarm
        self._reader = reader
        self._repository = repository
        if checkpointer_factory is None:
            checkpointer_factory = partial(nullcontext, InMemorySaver())
        self._orchestrator = swarm.build_orchestrator(
            checkpointer_factory=checkpointer_factory, current_pr=self._current_pr
        )

    def _current_pr(self, number: int, head_sha: str) -> bool:
        current = self._reader.get_pull_request(number)
        return (
            bool(head_sha)
            and current.get("state") == "open"
            and not current.get("draft")
            and current.get("head", {}).get("sha") == head_sha
        )

    def handle(self, ref: PullRequestRef | PushRef) -> RunStatus:
        event = json.dumps([self._repository.lower(), asdict(ref)], sort_keys=True)
        if isinstance(ref, PushRef):
            run_id = f"github:push:{hashlib.sha256(event.encode()).hexdigest()}"
            return self._orchestrator.run_workflow(
                run_id=run_id,
                agent="controller",
                task="github.push",
                requester=ref.author,
                trace_id=ref.delivery_id,
                prepare=lambda: Action(
                    "git.check_repo_rules",
                    ActionKind.READ,
                    ref.branch,
                    {"commit_messages": list(ref.commit_titles), "head_sha": ref.head_sha},
                ),
            )

        def prepare() -> Action:
            metadata = self._reader.get_pull_request(ref.number)
            files = self._reader.list_pr_files(ref.number)
            commits = self._reader.list_pr_commits(ref.number)
            pr, messages = build_pull_request_context(ref, files, commits)
            analysis = self._swarm.run_pr_workflow(pr, commit_messages=messages)
            markdown = analysis.summary.summary_markdown
            if analysis.changelog is not None and analysis.changelog.commit_count:
                markdown += f"\n\n---\n\n{analysis.changelog.markdown}"
            if metadata.get("mergeable") is False:
                markdown += (
                    "\n\nGitHub reports a merge conflict. Use `python scripts/conflict_patch.py` "
                    "in a local checkout with the conflict present to draft a resolution."
                )
            if find_sensitive_content(markdown):
                markdown = (
                    f"### PR Summary — #{ref.number}\n\nSummary withheld due to sensitive text."
                )
            if len(markdown) > MAX_COMMENT_CHARS:
                markdown = markdown[:MAX_COMMENT_CHARS].rsplit("\n", 1)[0]
                markdown += "\n\n_The summary reached the comment size limit._"
            return Action(
                name="github.comment",
                kind=ActionKind.WRITE,
                target=pr.target_id,
                params={
                    "pr_number": ref.number,
                    "head_sha": ref.head_sha,
                    "markdown": markdown,
                    "checks_passed": analysis.controller.passed,
                    "analysis_audit": [entry.to_dict() for entry in analysis.audit_trail],
                },
            )

        # Hash the reference so raw PR descriptions never enter the checkpoint store.
        run_id = f"github:pr:{hashlib.sha256(event.encode()).hexdigest()}"
        return self._orchestrator.run_workflow(
            run_id=run_id,
            agent="pr_summary",
            task="github.pull_request",
            requester=ref.author,
            trace_id=ref.delivery_id,
            prepare=prepare,
        )


def _error_detail(exc: urllib.error.HTTPError) -> str:
    """Return the first part of GitHub's explanation; it holds no secrets."""
    try:
        return exc.read(500).decode("utf-8", errors="replace")
    except OSError:
        return ""


class Worker:
    """Takes PR references off the queue and handles them; one failure never stops it."""

    def __init__(self, service: Any, jobs: queue.Queue[Any], *, on_failure=None) -> None:
        self._service = service
        self._jobs = jobs
        self._on_failure = on_failure

    def process_one(self, timeout: float | None = None) -> bool:
        ref = self._jobs.get(timeout=timeout)
        try:
            result = self._service.handle(ref)
            if isinstance(result, RunStatus) and result.state != "completed":
                log.warning("GitHub run %s is %s", result.run_id, result.state)
                return False
        except urllib.error.HTTPError as exc:
            log.error(
                "GitHub refused a request for pull request %s: %s %s at %s: %s",
                getattr(ref, "number", ref),
                exc.code,
                exc.reason,
                exc.url,
                _error_detail(exc),
            )
        except Exception:  # noqa: BLE001 - a bad PR must not stop the service
            log.exception("failed to handle pull request %s", getattr(ref, "number", ref))
        else:
            return True
        if self._on_failure is not None:
            self._on_failure(ref.delivery_id)
        return False

    def run_forever(self) -> None:
        while True:
            self.process_one()


class WebhookApp:
    """State shared by the HTTP handler: the secret, the repo, the queue, and seen deliveries."""

    def __init__(self, secret: bytes, expected_repo: str) -> None:
        self.secret = secret
        self.expected_repo = expected_repo
        self.jobs: queue.Queue[PullRequestRef | PushRef] = queue.Queue()
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._lock = threading.Lock()

    def first_time(self, delivery: str) -> bool:
        if not delivery:
            return True
        with self._lock:
            if delivery in self._seen:
                return False
            self._seen[delivery] = None
            while len(self._seen) > SEEN_DELIVERIES:
                self._seen.popitem(last=False)
            return True

    def allow_redelivery(self, delivery: str) -> None:
        with self._lock:
            self._seen.pop(delivery, None)


def make_server(app: WebhookApp, host: str, port: int) -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, text: str = "") -> None:
            raw = text.encode()
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802 (name fixed by http.server)
            if self.path == "/healthz":
                self._reply(200, "ok")
            else:
                self._reply(404, "not found")

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/webhook":
                self._reply(404, "not found")
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY_BYTES:
                self._reply(413, "too large")
                return
            body = self.rfile.read(length)
            if not verify_signature(app.secret, body, self.headers.get("X-Hub-Signature-256")):
                self._reply(401, "bad signature")
                return
            event = self.headers.get("X-GitHub-Event", "")
            if event == "ping":
                self._reply(200, "pong")
                return
            try:
                payload = json.loads(body)
            except ValueError:
                self._reply(400, "bad json")
                return
            if not isinstance(payload, dict):
                self._reply(400, "bad json")
                return
            if event == "push":
                ref = parse_push_event(payload, app.expected_repo)
            else:
                ref = parse_pull_request_event(event, payload, app.expected_repo)
            if ref is None:
                self._reply(200, "ignored")
                return
            delivery = self.headers.get("X-GitHub-Delivery", "")
            if not app.first_time(delivery):
                self._reply(200, "duplicate")
                return
            app.jobs.put(replace(ref, delivery_id=delivery))
            self._reply(202, "queued")

        def log_message(self, *args: Any) -> None:
            return

    return ThreadingHTTPServer((host, port), Handler)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    missing = [name for name in REQUIRED_ENV if not os.environ.get(name)]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 2
    owner = os.environ["GITHUB_REPO_OWNER"]
    repo = os.environ["GITHUB_REPO_NAME"]
    pem = Path(os.environ["GITHUB_APP_PRIVATE_KEY_PATH"]).read_text()
    manager = GitHubAppTokenManager(
        app_id=os.environ["GITHUB_APP_ID"],
        installation_id=os.environ["GITHUB_APP_INSTALLATION_ID"],
        jwt_signer=make_jwt_signer(pem),
    )
    comments = GitHubAppCommentClient(token_manager=manager, owner=owner, repo=repo)
    reader = GitHubAppReadClient(token_manager=manager, owner=owner, repo=repo)
    swarm = GitHubSwarmGraph(transport=MarkerCommentTransport(comments))
    app = WebhookApp(os.environ["GITHUB_WEBHOOK_SECRET"].encode(), f"{owner}/{repo}")
    service = AssistantService(
        swarm, reader, repository=f"{owner}/{repo}", checkpointer_factory=get_checkpointer
    )
    worker = Worker(service, app.jobs, on_failure=app.allow_redelivery)
    threading.Thread(target=worker.run_forever, daemon=True).start()
    port = int(os.environ.get("PORT", "8080"))
    server = make_server(app, "0.0.0.0", port)  # noqa: S104 - runs inside a container
    log.info("repository assistant listening on port %s for %s/%s", port, owner, repo)
    server.serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
