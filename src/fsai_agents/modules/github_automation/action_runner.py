"""Run the repository assistant once, inside a GitHub Actions job (no server needed).

GitHub starts the job for each pull request event and gives it the event file and a
built-in token. The job reads the pull request through the API, then posts or updates
ONE marked comment. It never runs code from the pull request.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fsai_agents.integrations.github_app import (
    ALLOWED_APP_PERMISSIONS,
    GitHubAppCommentClient,
    GitHubAppReadClient,
    ShortLivedToken,
)
from fsai_agents.modules.github_automation.graph import GitHubSwarmGraph
from fsai_agents.modules.github_automation.service import (
    AssistantService,
    MarkerCommentTransport,
    PullRequestReader,
    UpsertClient,
    _error_detail,
    parse_pull_request_event,
)

REQUIRED_ENV = ("GITHUB_EVENT_NAME", "GITHUB_EVENT_PATH", "GITHUB_REPOSITORY", "GITHUB_TOKEN")
TOKEN_LIFETIME = timedelta(hours=1)


class StaticTokenManager:
    """Hands out the job's built-in token with the same permission limits as the App."""

    def __init__(self, token: str) -> None:
        self._token = token

    def get_token(self) -> ShortLivedToken:
        return ShortLivedToken(
            token=self._token,
            expires_at=datetime.now(timezone.utc) + TOKEN_LIFETIME,
            permissions=dict(ALLOWED_APP_PERMISSIONS),
        )


def run(
    env: Mapping[str, str],
    *,
    reader: PullRequestReader | None = None,
    comments: UpsertClient | None = None,
) -> int:
    """Handle the one event this job was started for. Returns the exit code."""
    missing = [name for name in REQUIRED_ENV if not env.get(name)]
    if missing:
        print(f"Missing environment variables: {', '.join(missing)}", file=sys.stderr)
        return 2
    try:
        payload = json.loads(Path(env["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        print(f"Cannot read the event file: {exc}", file=sys.stderr)
        return 2
    event = env["GITHUB_EVENT_NAME"]
    if event == "pull_request_target":
        event = "pull_request"
    ref = parse_pull_request_event(event, payload, env["GITHUB_REPOSITORY"])
    if ref is None:
        print("Nothing to do for this event.")
        return 0
    owner, _, repo = env["GITHUB_REPOSITORY"].partition("/")
    if reader is None or comments is None:
        manager = StaticTokenManager(env["GITHUB_TOKEN"])
        reader = reader or GitHubAppReadClient(token_manager=manager, owner=owner, repo=repo)
        comments = comments or GitHubAppCommentClient(token_manager=manager, owner=owner, repo=repo)
    swarm = GitHubSwarmGraph(transport=MarkerCommentTransport(comments))
    try:
        result = AssistantService(swarm, reader, repository=f"{owner}/{repo}").handle(ref)
    except urllib.error.HTTPError as exc:
        print(
            f"GitHub refused a request for pull request {ref.number}: "
            f"{exc.code} {exc.reason} at {exc.url}: {_error_detail(exc)}",
            file=sys.stderr,
        )
        return 1
    if result.state != "completed":
        print(f"PR assistant run {result.run_id} is {result.state}.", file=sys.stderr)
        return 1
    if result.results[0]["result"].get("skipped"):
        print(f"PR #{ref.number} changed or is no longer open for review. No comment posted.")
        return 0
    print(f"Posted or updated the assistant comment on pull request #{ref.number}.")
    return 0


def main() -> int:
    return run(os.environ)


if __name__ == "__main__":
    sys.exit(main())
