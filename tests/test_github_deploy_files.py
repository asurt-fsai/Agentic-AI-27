"""Checks on the T101 deploy files: the container must run the service, safely."""

from __future__ import annotations

import json
from pathlib import Path

from fsai_agents.integrations.github_app import validate_app_permissions
from fsai_agents.modules.github_automation.service import REQUIRED_ENV

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "github-assistant"
COMPOSE = (DEPLOY / "docker-compose.yml").read_text()
RUNBOOK = (ROOT / "docs" / "runbooks" / "github_assistant_v1.md").read_text()
MANIFEST = json.loads((DEPLOY / "app-manifest.json").read_text())


def test_the_container_runs_the_service_instead_of_sleeping() -> None:
    assert "fsai_agents.modules.github_automation.service" in COMPOSE
    assert "command:" in COMPOSE
    assert "AGENT_MODULE" not in COMPOSE


def test_every_variable_the_service_needs_is_passed_in() -> None:
    for name in REQUIRED_ENV:
        if name == "GITHUB_APP_PRIVATE_KEY_PATH":
            assert "/run/secrets/github_app.pem" in COMPOSE
        else:
            assert name in COMPOSE, f"{name} is not passed to the container"
    assert "GITHUB_WEBHOOK_SECRET: ${GITHUB_WEBHOOK_SECRET:?" in COMPOSE


def test_paths_are_relative_to_the_base_compose_file() -> None:
    # With `-f deploy/docker-compose.yml -f deploy/github-assistant/...`, Compose resolves
    # every relative path from deploy/, so the overlay must not use ../.. or ../.env.
    assert "context: .." in COMPOSE
    assert "context: ../.." not in COMPOSE
    assert "env_file:\n      - ./.env" in COMPOSE
    assert "- path: ./github-assistant/.env\n        required: false" in COMPOSE
    assert "deploy.env" not in COMPOSE
    assert (ROOT / "deploy" / ".env.example").exists()


def test_the_port_is_only_open_on_this_machine_and_hardening_is_kept() -> None:
    assert '"127.0.0.1:${GITHUB_ASSISTANT_HOST_PORT:-8080}:8080"' in COMPOSE
    assert "read_only: true" in COMPOSE
    assert "no-new-privileges:true" in COMPOSE
    assert "/healthz" in COMPOSE
    assert "create_host_path: false" in COMPOSE


def test_the_assistant_waits_for_its_checkpoint_database() -> None:
    assert "DATABASE_URL:" in COMPOSE
    assert "depends_on:\n      app-postgres:\n        condition: service_healthy" in COMPOSE
    assert "qdrant:" not in COMPOSE


def test_the_manifest_sends_pull_request_and_push_events_to_the_webhook() -> None:
    assert set(MANIFEST["default_events"]) == {"pull_request", "push"}
    assert MANIFEST["hook_attributes"]["url"].endswith("/webhook")
    assert MANIFEST["url"].startswith("https://github.com/")
    validate_app_permissions(MANIFEST["default_permissions"])
    assert MANIFEST["public"] is False


def test_the_runbook_explains_the_webhook_and_a_real_trial() -> None:
    for needle in ("GITHUB_WEBHOOK_SECRET", "/webhook", "Redeliver", "Trial", "5 trial"):
        assert needle in RUNBOOK, f"runbook does not mention {needle!r}"


def test_the_jwt_library_is_a_declared_dependency() -> None:
    # Plain text check: tomllib only exists on Python 3.11+, and the project allows 3.10.
    assert '"PyJWT[crypto]"' in (ROOT / "pyproject.toml").read_text()


def test_the_env_example_lists_the_webhook_secret() -> None:
    assert "GITHUB_WEBHOOK_SECRET" in (ROOT / "deploy" / ".env.example").read_text()
