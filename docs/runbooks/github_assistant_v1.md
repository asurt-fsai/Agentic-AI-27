# Runbook: Repository Assistant v1 (`T101`)

> **Scope:** Deployment, operation, key rotation, and rollback for the ASURT FS-AI 2027 GitHub Repository Assistant (`modules/github_automation`).
> **Security Invariant:** Strictly short-lived GitHub App installation tokens (`<= 1 hour` TTL). Zero static PATs, zero `contents: write`, zero `administration: write`, zero merge/push/delete permissions.

---

## 1. Prerequisites

1. Base deployment stack configured in `deploy/docker-compose.yml` (`app-postgres`, `qdrant`, `langfuse-web`).
2. GitHub App registered on the `asurt-fsai` organization using `deploy/github-assistant/app-manifest.json`:
   - `metadata: read`
   - `contents: read`
   - `pull_requests: write` (GitHub requires this, together with `issues: write`, to post a comment on a pull request; confirmed on the live API in the trial. It could also merge or approve, so the code has no such function and a test keeps it that way)
   - `issues: write` (the same comment endpoint)
   - **Verify explicitly:** `contents` is NOT `write`, `administration` is NOT granted, `workflows` is NOT granted.
   - Subscribe to **`pull_request`** and **`push`**. Set the webhook URL to `https://<your-host>/webhook` and choose a long random **webhook secret** (the same value goes into `GITHUB_WEBHOOK_SECRET` below).
   - Docker publishes the service at `127.0.0.1:8080` by default. Set `GITHUB_ASSISTANT_HOST_PORT` in `deploy/.env` if that host port is in use. Point the tunnel or reverse proxy at the selected port and expose **only `/webhook`**.
3. GitHub App private key (`.pem`) stored outside Git (never committed) and referenced via `GITHUB_APP_PEM_HOST_PATH` in `deploy/.env`.

---

## 2. Environment Variables (`deploy/.env`)

```dotenv
GITHUB_APP_ID=<app-id>
GITHUB_APP_INSTALLATION_ID=<installation-id>
GITHUB_APP_PEM_HOST_PATH=/secure/path/to/asurt-repo-assistant.pem
GITHUB_WEBHOOK_SECRET=<the webhook secret you set on the GitHub App>
GITHUB_REPO_OWNER=asurt-fsai
GITHUB_REPO_NAME=Agentic-AI-27
# GITHUB_ASSISTANT_HOST_PORT=8080
```

The Compose overlay supplies `DATABASE_URL` from `APP_DB_USER`, `APP_DB_PASSWORD`,
and `APP_DB_NAME` and waits for `app-postgres`. For a service launched directly from
Python, set `DATABASE_URL` to the checkpoint database before starting it.

On Windows, quote the PEM path and use forward slashes, for example
`GITHUB_APP_PEM_HOST_PATH="D:/GitHub App Keys/repo-assistant.private-key.pem"`.

### Managing multiple repositories

Install the App on **Only select repositories** in GitHub. Use one webhook URL and
one shared App deployment. Then set a comma-separated allowlist in `deploy/.env`.

```dotenv
GITHUB_REPOSITORIES=asurt-fsai/Agentic-AI-27,asurt-fsai/fs-system-27,asurt-fsai/Simulation-27,asurt-fsai/PSI-27
GITHUB_GEMINI_REPOSITORIES=asurt-fsai/Agentic-AI-27
```

Each repository uses `GITHUB_APP_INSTALLATION_ID` by default. For a repository on a
different installation of the same App, add `owner/repo@123456` to the allowlist with its
installation ID. Use plain `owner/repo` in `GITHUB_GEMINI_REPOSITORIES`. With an allowlist,
Gemini is enabled only for listed Gemini repositories when the key is configured.
Without `GITHUB_REPOSITORIES`, the single-repository settings still apply.

The receiver checks the installation and repository in the signed event before
queuing it. The worker requests an installation token scoped to the event's repository
ID. The PostgreSQL run ID includes the repository, so PR numbers can repeat across repos.
After adding or removing a repository, recreate the service to load the config.

**Also fill in the base stack secrets.** `docker compose` reads both compose files completely, so these must be non-empty in `deploy/.env` even though the assistant does not use them: `POSTGRES_PASSWORD`, `CLICKHOUSE_PASSWORD`, `REDIS_AUTH`, `MINIO_ROOT_PASSWORD`, `NEXTAUTH_SECRET`, `SALT`, `ENCRYPTION_KEY` and `APP_DB_PASSWORD`. Generate each with `openssl rand -hex 32`. If one is empty, the start command stops with `required variable ... is missing a value` (found in the Docker test on 9 December 2026).

### Optional Gemini overview

Create `deploy/github-assistant/.env` and set `GEMINI_API_KEY` there. The optional
env file is loaded only by `github-assistant` and requires Docker Compose 2.24 or
later. For a direct Python launch, supply the same variable in the service environment.

With the key configured, the App sends the PR title, branch names, and a bounded
list of filtered file paths and change counts to Gemini 3.5 Flash-Lite. PR bodies
and diffs stay on the host. Gemini’s text appears under **Technical Overview** in
the assistant comment. On a timeout or API error, the App still posts the regular
summary. Use the App as the comment publisher when verifying this feature.

---

## 3. Start & Verify

```bash
docker compose \
  -f deploy/docker-compose.yml \
  -f deploy/github-assistant/docker-compose.yml \
  up -d github-assistant
```

Verify health:
1. Container health status: `docker compose ps github-assistant` -> `healthy` (it calls `/healthz`).
2. Logs: `docker compose logs github-assistant` shows `repository assistant listening on port 8080`.
3. Webhook delivery: in the GitHub App settings -> Advanced -> Recent Deliveries, the `ping` delivery shows a `200` response. If it fails, check the URL, the proxy, and that `GITHUB_WEBHOOK_SECRET` matches.
4. Permission self-check (offline):
   ```bash
   pytest tests/test_github_permissions.py tests/test_github_app_deploy.py tests/test_github_service.py
   ```

### Stable webhook URL without a domain

An [ngrok account](https://dashboard.ngrok.com/) includes a static development
hostname. Use a team-controlled account for a shared deployment. The free plan
allows 20,000 HTTP requests per month and 1 GB of outbound data transfer. All
repositories using this endpoint share those limits.
[Free plan limits](https://ngrok.com/docs/pricing-limits/free-plan-limits)

Put the account's [agent authtoken](https://dashboard.ngrok.com/get-started/your-authtoken)
in the ignored `deploy/github-assistant/.ngrok.env` as `NGROK_AUTHTOKEN=...`. On the
deployment host, run from the repository root:

```powershell
$composeArgs = @('--env-file', 'deploy/.env', '-f', 'deploy/docker-compose.yml', '-f', 'deploy/github-assistant/docker-compose.yml', '-f', 'deploy/github-assistant/docker-compose.ngrok.yml')
docker compose @composeArgs up -d --wait github-webhook-tunnel
docker compose @composeArgs logs --tail 30 github-webhook-tunnel
```

The connector uses the account's assigned HTTPS hostname and only forwards
`POST /webhook` to the App. Local health checks still use the App's localhost port.
The connector restarts when Docker restarts. For continuous delivery, keep the host
awake and configure Docker to start automatically.

When the connector logs its public HTTPS URL, set that address plus `/webhook` as
the GitHub App's Webhook URL. Retain the existing webhook secret. Confirm a `ping`
returns `200` and a fresh `pull_request` delivery returns `202` in **Advanced →
Recent Deliveries**. Then confirm the App posts its comment on the PR. Keep the
temporary tunnel available until the new delivery succeeds.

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
   - Read `docker compose logs github-assistant` and the App's Recent Deliveries before re-enabling. The service stores action checkpoints and audit records in `app-postgres`. Its GitHub writes are limited to one marked comment per pull request. Redeliver an interrupted event from Recent Deliveries to resume its saved run.

---

## 6. Trial (done-when for T098, T099 and T101)

Run this once after the first start, with the CI team watching.

1. Open **5 trial pull requests** from throwaway branches (different sizes: docs only, code, a rename, a branch name that breaks the rules, a PR that touches a `.env` file).
2. On each, wait for the assistant's comment. It must appear within about a minute and start with the hidden marker line; push another commit and confirm the **same comment is updated**, not a second one.
3. Confirm the `.env` PR got a warning and no diff text in its summary.
4. Ask each PR's author whether the summary is correct. Record the answers (PR number, yes/no, one sentence) in the table below.
5. Click **Redeliver** on one delivery in Recent Deliveries and confirm no duplicate comment appears.
6. Run the kill switch from section 5 once, open a PR, and confirm nothing is posted. Start it again.

Trial run on 2026-12-09 in a private scratch repo (`omarelmashat/fsai-assistant-trial`) with a throwaway GitHub App, service run directly from the project venv behind a Cloudflare quick tunnel. The author of all five PRs was Omar Elmashat.

| PR | Author | Summary correct? | Notes |
|---|---|---|---|
| 1 (docs only, `docs/trial-update-notes`) | Omar Elmashat | Yes | Comment appeared within seconds. After two more commits the **same** comment was edited (`+10` to `+12`), never duplicated. |
| 2 (code, `feature/trial-add-divide`) | Omar Elmashat | Yes | `+6 / -0`, file listed under "source". |
| 3 (rename, `refactor/trial-rename-calc`) | Omar Elmashat | Yes | Shows only the new name `src/math_utils.py`, not that it was renamed from `src/calc.py`. |
| 4 (broken branch name and commit title, `trial-bad-name`) | Omar Elmashat | Yes | Plain summary only; the assistant does not warn about the rule breaks (the `repo-rules` workflow does that). |
| 5 (`.env` file, `chore/trial-env-file`) | Omar Elmashat | Yes | "Security & Scope Warnings" shows the excluded path; none of the file text appears. The warning shows a raw pattern, and "1 file(s)" next to `+0 / -0` can confuse. |

Other checks:

- **Repeat delivery:** redelivering PR 2's `opened` event returned 200 `duplicate` and left one comment.
- **Kill switch:** with the service stopped, a new commit produced a 502 delivery and the comment did not change. After restart, redelivering that event edited the same comment (`+6` to `+8`). The Docker stop command in section 5 was not exercised, because the trial ran the service directly.
- **Permissions found in the trial:** posting a comment on a pull request needs `pull_requests: write` together with `issues: write` (the API answered `needs: issues=write; pull_requests=write`). The earlier `pull_requests: read` design failed with 403. Because that scope could also merge or approve, the clients expose no such function and a test enforces it. The team should accept this explicitly.
- **Docker (9 December 2026, one Mac with Docker Desktop, temporary tunnel):** the start command from section 3 built the image and the container reached `healthy`; the log showed `repository assistant listening on port 8080`. A new commit on PR 2 edited the same comment in place (`+9` to `+11`) and kept the Review section. The kill switch from section 5 (`docker compose ... stop github-assistant`) worked: a new commit produced no comment change. After starting the container again, redelivering the failed delivery in Recent Deliveries updated the comment. One problem found: the start command fails until the base stack secrets are filled in (see section 2).
- **Not yet done:** run on the real `asurt-fsai` repository behind a stable HTTPS address, and an install by the CI team from this runbook.

Pass = 5 comments posted, judged correct by the authors, no second comment on any PR, kill switch works. **Result: passed in the scratch repo.**

## 7. Proof for T095 to T100 (9 December 2026)

| Task | Done-when | Proof | Still open |
|---|---|---|---|
| T095 Git helper | Drafts a changelog from real commits | `docs/samples/changelog_draft_t095.md`: 8 real commits, checked against `git log`. Command: `python scripts/git_helper.py changelog --base BASE --head HEAD`. | None. |
| T096 conflict agent | 3 trial conflicts get a draft; nothing is committed | `scripts/make_trial_conflicts.sh` builds 4 real conflicts; `python scripts/conflict_patch.py` gave 3 `draft_ready` drafts and 1 `needs_manual_resolution` (two branches set the same value to 10 and 20, so the author must choose). `git log` and `git status` were unchanged. Output: `docs/samples/conflict_patch_draft_t096.md`. Tests: `tests/test_conflict_patch_cli.py`. | None. |
| T097 review bot | Comments on a real pull request | The review findings appear in the same comment as the summary, under "Review (comment-only)". On trial PR 2 it listed `branch_policy` (targets `main`) and `missing_tests`, and the comment was updated in place. Tests: `tests/test_review_in_comment.py`. | A person from the CI team should review the comment format. |
| T098 summary agent | Posted on 5 trial PRs and judged correct by the authors | Section 6 above (5 PRs, all correct). | All 5 PRs were by one author, in a scratch repo. Repeat with other authors on the real repo. |
| T099 swarm graph | A trial PR goes through the graph | The service runs `GitHubSwarmGraph` for every event; the trial PRs in section 6 went through it. Test: `tests/test_github_swarm_and_summary.py`. | None. |
| T100 permission test | Test passes | `tests/test_github_permissions.py`: the review bot, Git helper, conflict agent and summary agent can only comment or draft; merge, push, commit and delete are denied. | None. |

T101 (install by the CI team from this runbook) and T102 (one-week pilot) are not done. Docker has now been tested on one Mac (section 6), but the app is not yet installed on the real `asurt-fsai` repository, there is no stable HTTPS host yet, and the CI team has not followed this runbook.
