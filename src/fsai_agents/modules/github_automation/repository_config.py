"""Repository allowlist and installation settings for the GitHub App webhook."""

import re
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class RepositoryRoute:
    slug: str
    installation_id: int
    gemini_enabled: bool = False


def load_repository_routes(env: Mapping[str, str]) -> dict[str, RepositoryRoute]:
    installation = env["GITHUB_APP_INSTALLATION_ID"].strip()
    if not re.fullmatch(r"[1-9][0-9]*", installation):
        raise ValueError("Use a numeric GitHub installation ID for GITHUB_APP_INSTALLATION_ID.")

    configured = env.get("GITHUB_REPOSITORIES", "").strip()
    if configured:
        entries = configured.split(",")
    else:
        owner, repo = env.get("GITHUB_REPO_OWNER", ""), env.get("GITHUB_REPO_NAME", "")
        if not owner or not repo:
            raise ValueError(
                "Set GITHUB_REPOSITORIES or both GITHUB_REPO_OWNER and GITHUB_REPO_NAME."
            )
        entries = [f"{owner}/{repo}"]

    gemini_setting = env.get("GITHUB_GEMINI_REPOSITORIES")
    if gemini_setting is None:
        gemini_setting = entries[0] if not configured else ""
    gemini_repos = {slug.strip().lower() for slug in gemini_setting.split(",") if slug.strip()}

    routes: dict[str, RepositoryRoute] = {}
    for entry in entries:
        slug, sep, override = entry.strip().partition("@")
        if not re.fullmatch(r"[A-Za-z0-9-]+/[A-Za-z0-9_.-]+", slug) or slug.endswith(("/.", "/..")):
            raise ValueError("Use owner/repo or owner/repo@installation_id in GITHUB_REPOSITORIES.")
        route_id = override if sep else installation
        if not re.fullmatch(r"[1-9][0-9]*", route_id):
            raise ValueError("Use a numeric installation ID after @ in GITHUB_REPOSITORIES.")
        key = slug.lower()
        if key in routes:
            raise ValueError(f"Duplicate repository in GITHUB_REPOSITORIES: {slug}.")
        routes[key] = RepositoryRoute(slug, int(route_id), gemini_enabled=key in gemini_repos)

    if gemini_repos - routes.keys():
        raise ValueError("GITHUB_GEMINI_REPOSITORIES must be a subset of the repository allowlist.")
    return routes
