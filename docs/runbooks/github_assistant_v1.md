# Runbook: Repository Assistant v1 (`T101`)

> **Scope:** Deployment, operation, key rotation, and rollback for the ASURT FS-AI 2027 GitHub Repository Assistant (`modules/github_automation`).
> **Security Invariant:** Strictly short-lived GitHub App installation tokens (`<= 1 hour` TTL). Zero static PATs, zero `contents: write`, zero `administration: write`, zero merge/push/delete permissions.

---

## 1. Prerequisites

1. Base deployment stack configured in `deploy/docker-compose.yml` (`app-postgres`, `qdrant`, `langfuse-web`).
2. GitHub App registered on the `asurt-fsai` organization using `deploy/github-assistant/app-manifest.json`:
   - `metadata: read`
   - `contents: read`
   - `pull_requests: read` (read PR metadata only)
   - `issues: write` (PR comments use the issue comments endpoint, so this is the only write scope)
   - **Verify explicitly:** `contents` is NOT `write`, `administration` is NOT granted, `workflows` is NOT granted.
3. GitHub App private key (`.pem`) stored outside Git (never committed) and referenced via `GITHUB_APP_PEM_HOST_PATH` in `deploy/.env`.

---

## 2. Environment Variables (`deploy/.env`)

```dotenv
GITHUB_APP_ID=<app-id>
GITHUB_APP_INSTALLATION_ID=<installation-id>
GITHUB_APP_PEM_HOST_PATH=/secure/path/to/asurt-repo-assistant.pem
GITHUB_REPO_OWNER=asurt-fsai
GITHUB_REPO_NAME=Agentic-AI-27
```

---

## 3. Start & Verify

```bash
docker compose \
  -f deploy/docker-compose.yml \
  -f deploy/github-assistant/docker-compose.yml \
  up -d github-assistant
```

Verify health:
1. Container health status: `docker compose ps github-assistant` -> `healthy`.
2. Langfuse trace visibility: confirm traces appear at `http://localhost:3000`.
3. Permission self-check (offline):
   ```bash
   pytest tests/test_github_permissions.py tests/test_github_app_deploy.py
   ```

---

## 4. Key Rotation (Zero Downtime)

1. Generate a new private key in the GitHub App settings page.
2. Replace the `.pem` file on the host at `GITHUB_APP_PEM_HOST_PATH` with `chmod 600`.
3. Restart only the assistant container:
   ```bash
   docker compose -f deploy/docker-compose.yml -f deploy/github-assistant/docker-compose.yml restart github-assistant
   ```
4. Confirm a fresh short-lived installation token is minted and revoke the old private key in GitHub App settings.

---

## 5. Emergency Stop & Rollback Procedure

If the assistant posts noisy comments, hits unexpected errors, or fails verification:

1. **Immediate Kill Switch (< 10 seconds):**
   ```bash
   docker compose -f deploy/docker-compose.yml -f deploy/github-assistant/docker-compose.yml stop github-assistant
   ```
2. **Revoke / Suspend Delivery (if needed):**
   - In GitHub Organization Settings -> GitHub Apps -> `asurt-fsai-repo-assistant-v1` -> **Suspend** installation (immediately invalidates all active short-lived tokens).
3. **Rollback to Previous Known-Good Commit:**
   ```bash
   git checkout <last-known-good-tag-or-sha>
   docker compose -f deploy/docker-compose.yml -f deploy/github-assistant/docker-compose.yml up -d --build github-assistant
   ```
4. **Post-Incident Audit:**
   - Inspect Langfuse traces and `app-postgres` checkpoint/audit records before re-enabling.
