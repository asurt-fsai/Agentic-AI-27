"""T101 GitHub App short-lived token manager and comment-only PR client.

Enforces least-privilege installation token scopes (read contents/metadata +
PR comments only) and rejects any token or manifest with merge, push, commit,
administration, or delete permissions.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

# GitHub's "create a comment" endpoint needs issues=write AND pull_requests=write when the
# target is a pull request (confirmed against the live API: "needs: issues=write;
# pull_requests=write"). pull_requests=write could also merge or approve, so the clients in
# this module must never offer such an action; a test enforces that.
ALLOWED_APP_PERMISSIONS: dict[str, str] = {
    "metadata": "read",
    "contents": "read",
    "pull_requests": "write",
    "issues": "write",
}

_FORBIDDEN_SCOPES = {
    "contents",
    "administration",
    "actions",
    "workflows",
    "deployments",
    "members",
    "organization_administration",
    "repository_hooks",
    "secrets",
}
MAX_COMMENT_PAGES = 10
MAX_FILE_PAGES = 30
MAX_COMMIT_PAGES = 10

FORBIDDEN_WRITE_SCOPES: frozenset[str] = frozenset(_FORBIDDEN_SCOPES)


class HttpTransport(Protocol):
    """Minimal injectable HTTP JSON transport for offline testing."""

    def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None = None,
    ) -> Any: ...


class UrllibHttpTransport:
    """Zero-dependency stdlib HTTP JSON transport."""

    def __init__(self, *, timeout: float = 15.0) -> None:
        self._timeout = timeout

    def request_json(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any] | None = None,
    ) -> Any:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
        with urllib.request.urlopen(req, timeout=self._timeout) as resp:
            raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw else {}


@dataclass(frozen=True)
class ShortLivedToken:
    """GitHub App installation access token with explicit expiry and scope check."""

    token: str
    expires_at: datetime
    permissions: dict[str, str]

    def is_expired(self, *, now: datetime | None = None, skew_seconds: int = 60) -> bool:
        current = now or datetime.now(timezone.utc)
        return current + timedelta(seconds=skew_seconds) >= self.expires_at


def validate_app_permissions(permissions: Mapping[str, str]) -> None:
    """Fail closed if a GitHub App manifest or token requests elevated permissions."""
    if not permissions:
        raise PermissionError("GitHub App permissions mapping cannot be empty.")

    for scope, level in permissions.items():
        clean_scope = scope.strip().lower()
        clean_level = level.strip().lower()
        if clean_scope in FORBIDDEN_WRITE_SCOPES and clean_level != "read":
            msg = f"Forbidden elevated GitHub App scope: {clean_scope!r}={clean_level!r}."
            raise PermissionError(msg)
        allowed_level = ALLOWED_APP_PERMISSIONS.get(clean_scope)
        if allowed_level is None:
            msg = f"Unallowlisted GitHub App scope: {clean_scope!r}={clean_level!r}."
            raise PermissionError(msg)
        if allowed_level == "read" and clean_level != "read":
            msg = f"Scope {clean_scope!r} must be 'read', got {clean_level!r}."
            raise PermissionError(msg)
        if clean_level not in ("read", "write"):
            msg = f"Invalid permission level {clean_level!r} for scope {clean_scope!r}."
            raise PermissionError(msg)


def _parse_iso_utc(value: str) -> datetime:
    normalized = value.replace("Z", "+00:00")
    dt = datetime.fromisoformat(normalized)
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


class GitHubAppTokenManager:
    """Mints and caches short-lived GitHub App installation tokens."""

    def __init__(
        self,
        *,
        app_id: str,
        installation_id: str,
        jwt_signer: Callable[[str, datetime], str],
        repository_id: int | None = None,
        transport: HttpTransport | None = None,
        api_base_url: str = "https://api.github.com",
        clock: Callable[[], datetime] | None = None,
        skew_seconds: int = 60,
    ) -> None:
        self._app_id = app_id
        self._installation_id = installation_id
        self._repository_id = repository_id
        self._jwt_signer = jwt_signer
        self._transport = transport or UrllibHttpTransport()
        self._api_base_url = api_base_url.rstrip("/")
        self._clock = clock or (lambda: datetime.now(timezone.utc))
        self._skew_seconds = skew_seconds
        self._cached: ShortLivedToken | None = None

    def get_token(self) -> ShortLivedToken:
        """Return a valid short-lived installation token, refreshing if near expiry."""
        now = self._clock()
        skew = self._skew_seconds
        if self._cached is not None and not self._cached.is_expired(now=now, skew_seconds=skew):
            return self._cached

        app_jwt = self._jwt_signer(self._app_id, now)
        inst_id = self._installation_id
        url = f"{self._api_base_url}/app/installations/{inst_id}/access_tokens"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {app_jwt}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        payload: dict[str, Any] = {"permissions": dict(ALLOWED_APP_PERMISSIONS)}
        if self._repository_id is not None:
            payload["repository_ids"] = [self._repository_id]
        response = self._transport.request_json(
            "POST",
            url,
            headers=headers,
            payload=payload,
        )
        perms = response.get("permissions", {})
        validate_app_permissions(perms)
        repositories = response.get("repositories")
        if self._repository_id is not None and repositories is not None:
            if (
                not isinstance(repositories, list)
                or len(repositories) != 1
                or not isinstance(repositories[0], dict)
                or repositories[0].get("id") != self._repository_id
            ):
                raise PermissionError("GitHub returned a token outside the requested repository.")

        token_str = str(response["token"])
        expires_at = _parse_iso_utc(str(response["expires_at"]))
        token = ShortLivedToken(
            token=token_str,
            expires_at=expires_at,
            permissions=dict(perms),
        )
        self._cached = token
        return token


class GitHubAppCommentClient:
    """Comment-only GitHub PR client backed by short-lived GitHub App tokens.

    Intentionally exposes ONLY `post_pr_comment` — zero merge, push, commit,
    approve, or branch-delete methods.
    """

    def __init__(
        self,
        *,
        token_manager: GitHubAppTokenManager,
        owner: str,
        repo: str,
        transport: HttpTransport | None = None,
        api_base_url: str = "https://api.github.com",
    ) -> None:
        self._token_manager = token_manager
        self._owner = owner
        self._repo = repo
        self._transport = transport or UrllibHttpTransport()
        self._api_base_url = api_base_url.rstrip("/")

    def post_pr_comment(self, pr_number: int, body: str) -> dict[str, Any]:
        """Post a comment on a pull request via the GitHub Issues Comments API."""
        token = self._token_manager.get_token()
        validate_app_permissions(token.permissions)
        repo_slug = f"{self._owner}/{self._repo}"
        url = f"{self._api_base_url}/repos/{repo_slug}/issues/{pr_number}/comments"
        headers = {
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token.token}",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        return self._transport.request_json(
            "POST",
            url,
            headers=headers,
            payload={"body": body},
        )

    def upsert_pr_comment(self, pr_number: int, body: str, marker: str) -> dict[str, Any]:
        """Update the comment that carries `marker`, or create it if there is none."""
        token = self._token_manager.get_token()
        validate_app_permissions(token.permissions)
        headers = _api_headers(token.token)
        base = f"{self._api_base_url}/repos/{self._owner}/{self._repo}/issues"
        for page in range(1, MAX_COMMENT_PAGES + 1):
            batch = self._transport.request_json(
                "GET", f"{base}/{pr_number}/comments?per_page=100&page={page}", headers
            )
            for comment in batch:
                if marker in str(comment.get("body", "")):
                    return self._transport.request_json(
                        "PATCH",
                        f"{base}/comments/{comment['id']}",
                        headers,
                        payload={"body": body},
                    )
            if len(batch) < 100:
                break
        return self.post_pr_comment(pr_number, body)


class GitHubAppReadClient:
    """Read-only GitHub client for pull request metadata, files, and commits."""

    def __init__(
        self,
        *,
        token_manager: GitHubAppTokenManager,
        owner: str,
        repo: str,
        transport: HttpTransport | None = None,
        api_base_url: str = "https://api.github.com",
    ) -> None:
        self._token_manager = token_manager
        self._owner = owner
        self._repo = repo
        self._transport = transport or UrllibHttpTransport()
        self._api_base_url = api_base_url.rstrip("/")

    def _get_pages(self, path: str, per_page: int, max_pages: int) -> list[dict[str, Any]]:
        token = self._token_manager.get_token()
        validate_app_permissions(token.permissions)
        headers = _api_headers(token.token)
        items: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            url = (
                f"{self._api_base_url}/repos/{self._owner}/{self._repo}{path}"
                f"?per_page={per_page}&page={page}"
            )
            batch = self._transport.request_json("GET", url, headers)
            items.extend(batch)
            if len(batch) < per_page:
                break
        return items

    def list_pr_files(self, pr_number: int, per_page: int = 100) -> list[dict[str, Any]]:
        """Return the changed files of a pull request (up to 30 pages)."""
        return self._get_pages(f"/pulls/{pr_number}/files", per_page, MAX_FILE_PAGES)

    def get_pull_request(self, pr_number: int) -> dict[str, Any]:
        token = self._token_manager.get_token()
        validate_app_permissions(token.permissions)
        url = f"{self._api_base_url}/repos/{self._owner}/{self._repo}/pulls/{pr_number}"
        return self._transport.request_json("GET", url, _api_headers(token.token))

    def list_pr_commits(self, pr_number: int, per_page: int = 100) -> list[dict[str, Any]]:
        """Return the commits of a pull request (up to 10 pages)."""
        return self._get_pages(f"/pulls/{pr_number}/commits", per_page, MAX_COMMIT_PAGES)


def _api_headers(token: str) -> dict[str, str]:
    return {
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
        "X-GitHub-Api-Version": "2022-11-28",
    }


def make_jwt_signer(private_key_pem: str) -> Callable[[str, datetime], str]:
    """Return a signer that makes the 10-minute RS256 JWT GitHub asks of an App."""
    import jwt

    def sign(app_id: str, now: datetime) -> str:
        current = int(now.timestamp())
        claims = {"iat": current - 60, "exp": current + 540, "iss": app_id}
        return jwt.encode(claims, private_key_pem, algorithm="RS256")

    return sign
