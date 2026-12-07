# deploy/: local stack (PostgreSQL, Qdrant, Langfuse, agent)

One Docker Compose project that starts everything the agents need on your own machine:

| Service | What it is | Address on your machine |
|---|---|---|
| langfuse-web | Langfuse UI and API (tracing) | http://localhost:3000 |
| langfuse-worker, postgres, clickhouse, redis, minio | Langfuse internals | localhost only |
| langfuse-ai-gateway | Part of the Langfuse stack, not used by this project | localhost:3031 |
| app-postgres | The project's own PostgreSQL (checkpoints, registry) | localhost:5433 |
| qdrant | Vector index | http://localhost:6333 |
| agent | The agent service (placeholder until the real entry point exists) | none |

Each developer runs their own copy. Your data lives in Docker volumes on your machine and is not shared.

## 1. Prerequisites

- **Docker Desktop** (Windows or macOS) or Docker Engine with the Compose plugin (Linux). Compose 2.20 or newer is required.
- **Git**. On Windows, run this once before cloning, otherwise the checkout can fail with "Filename too long":
  ```powershell
  git config --global core.longpaths true
  ```
- About **6 GB of free RAM** for Docker. On Windows, if containers keep restarting, create `%UserProfile%\.wslconfig` with the lines below, then run `wsl --shutdown` and restart Docker Desktop:
  ```
  [wsl2]
  memory=6GB
  ```

Check that Docker works (Docker Desktop must be running, with "Engine running" shown):

```
docker --version
docker compose version
docker info
```

## 2. Create your `.env` (generates all secrets)

The real secrets live in `deploy/.env`. This file is ignored by git and must never be committed or shared. `deploy/.env.example` lists the variable names with blank values.

Run **one** of the blocks below from the **repository root**. Each one generates fresh random secrets and writes `deploy/.env`. It refuses to overwrite an existing file.

### Windows (PowerShell)

```powershell
function New-Secret {
  $b = New-Object byte[] 32
  [Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  -join ($b | ForEach-Object { $_.ToString('x2') })
}

if (Test-Path deploy\.env) {
  Write-Host "deploy\.env already exists, not overwriting"
} else {
@"
COMPOSE_PROJECT_NAME=fsai

# Langfuse stack
POSTGRES_PASSWORD=$(New-Secret)
CLICKHOUSE_PASSWORD=$(New-Secret)
REDIS_AUTH=$(New-Secret)
MINIO_ROOT_PASSWORD=$(New-Secret)
NEXTAUTH_SECRET=$(New-Secret)
SALT=$(New-Secret)
ENCRYPTION_KEY=$(New-Secret)

# App PostgreSQL
APP_DB_USER=fsai
APP_DB_PASSWORD=$(New-Secret)
APP_DB_NAME=fsai

# Langfuse first-start account, project and API keys
# (read only when the Langfuse database is empty)
LANGFUSE_INIT_ORG_ID=fsai
LANGFUSE_INIT_ORG_NAME=FSAI
LANGFUSE_INIT_PROJECT_ID=agents
LANGFUSE_INIT_PROJECT_NAME=agents
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(New-Secret)
LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(New-Secret)
LANGFUSE_INIT_USER_EMAIL=dev@local.test
LANGFUSE_INIT_USER_NAME=dev
LANGFUSE_INIT_USER_PASSWORD=$(New-Secret)
"@ | Set-Content -Path deploy\.env -Encoding ascii
  Write-Host "deploy\.env created"
}
```

### macOS / Linux / Git Bash

```bash
gen() { openssl rand -hex 32; }

if [ -f deploy/.env ]; then
  echo "deploy/.env already exists, not overwriting"
else
cat > deploy/.env <<EOF
COMPOSE_PROJECT_NAME=fsai

# Langfuse stack
POSTGRES_PASSWORD=$(gen)
CLICKHOUSE_PASSWORD=$(gen)
REDIS_AUTH=$(gen)
MINIO_ROOT_PASSWORD=$(gen)
NEXTAUTH_SECRET=$(gen)
SALT=$(gen)
ENCRYPTION_KEY=$(gen)

# App PostgreSQL
APP_DB_USER=fsai
APP_DB_PASSWORD=$(gen)
APP_DB_NAME=fsai

# Langfuse first-start account, project and API keys
# (read only when the Langfuse database is empty)
LANGFUSE_INIT_ORG_ID=fsai
LANGFUSE_INIT_ORG_NAME=FSAI
LANGFUSE_INIT_PROJECT_ID=agents
LANGFUSE_INIT_PROJECT_NAME=agents
LANGFUSE_INIT_PROJECT_PUBLIC_KEY=pk-lf-$(gen)
LANGFUSE_INIT_PROJECT_SECRET_KEY=sk-lf-$(gen)
LANGFUSE_INIT_USER_EMAIL=dev@local.test
LANGFUSE_INIT_USER_NAME=dev
LANGFUSE_INIT_USER_PASSWORD=$(gen)
EOF
echo "deploy/.env created"
fi
```

Notes on the values:

- Every secret is **64 random hex characters** (256 bits). Hex is safe inside connection URLs. `ENCRYPTION_KEY` must be exactly 64 hex characters, which this produces.
- Keep `dev@local.test` or use your own email. Langfuse sends no mail, so it is only a login name on your machine.
- Confirm the file is ignored by git: `git check-ignore deploy/.env` must print `deploy/.env`. If it prints nothing, add `deploy/.env` to `.gitignore` before doing anything else.
- Do **not** reuse passwords from other accounts, and do not paste `deploy/.env` or the output of plain `docker compose config` anywhere. Both contain your secrets.

## 3. Start the stack

```
cd deploy
docker compose config --quiet
docker compose up -d --build --wait
docker compose ps
```

- `config --quiet` prints nothing when every required variable is set. If a variable is missing it prints `set X in deploy/.env`.
- The first start downloads several images and runs database migrations, so it can take **a few minutes**. `--wait` returns once every service is healthy, and exits with an error if one is not.
- Always run Compose commands from the `deploy/` folder, where `.env` lives.

## 4. Check that it works

1. Run the health check. Expect `ok` three times:
   ```
   docker compose exec agent python /app/healthcheck.py
   ```
   ```
   postgres: ok
   qdrant: ok
   langfuse: ok
   ```
2. Open http://localhost:3000 and log in with `LANGFUSE_INIT_USER_EMAIL` and `LANGFUSE_INIT_USER_PASSWORD` from `deploy/.env`. The project `agents` already exists.
3. Optional end-to-end check, from the repository root (see section 5 for the keys):
   ```
   python scripts/langfuse_smoke.py
   ```
   A trace named `smoke-test` should appear under Tracing in the Langfuse UI.

## 5. Using Langfuse from code outside Docker

Scripts and tests you run on your machine (not inside the `agent` container) read the **repository-root** `.env`, which is a separate file from `deploy/.env`. Add these three lines to it:

```
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=<value of LANGFUSE_INIT_PROJECT_PUBLIC_KEY in deploy/.env>
LANGFUSE_SECRET_KEY=<value of LANGFUSE_INIT_PROJECT_SECRET_KEY in deploy/.env>
```

The Langfuse SDK does not read `.env` by itself; load it with `python-dotenv` (`load_dotenv()`) before importing the SDK. The `agent` container gets the same keys automatically from the compose file.

## 6. Everyday commands

Run from `deploy/`:

```
docker compose up -d --build --wait   # start (or apply changes)
docker compose ps                      # status
docker compose logs <service> --tail 30
docker compose down                    # stop everything, keep your data
docker compose down -v                 # stop and DELETE all data (fresh start)
```

- Data (traces, vectors, database rows) survives `down` and restarts. Only `down -v` wipes it.
- The database passwords are only read when a volume is first created. If you change a secret in `.env` after a first start, run `docker compose down -v` and start again.
- The `LANGFUSE_INIT_*` values are only read when the Langfuse database is empty, so changing them later also needs `down -v`.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `failed to connect to the docker API` | Docker Desktop is not running. Start it and wait for "Engine running". |
| `set X in deploy/.env` | Variable missing or empty in `deploy/.env`, or you ran Compose outside `deploy/`. |
| `no configuration file provided: not found` | You are not in the `deploy/` folder. |
| Port already in use (3000, 5432, 5433, 6333) | Another program uses it. Stop it, or put a different host port in a local, gitignored `docker-compose.override.yml`. |
| A container keeps restarting | `docker compose logs <service> --tail 30`. Out of memory is the usual cause, see the `.wslconfig` setting above. |
| Authentication failures between services after editing `.env` | The volumes still hold the old passwords. `docker compose down -v`, then start again. |
| `up --wait` takes minutes on the very first start | Normal: Langfuse is migrating its databases. If it ends in an error, run `docker compose ps` and read the logs of the unhealthy service. |
| `Filename too long` while cloning (Windows) | `git config --global core.longpaths true`, then clone again, preferably into a short path. |

## 8. Rules

- Never commit `deploy/.env` or the repository-root `.env`. Only `.env.example` files are committed.
- Never paste secrets, `.env` contents or plain `docker compose config` output into chats, issues or screenshots. If a secret leaks, regenerate it and run `docker compose down -v`.
- These ports are bound to `127.0.0.1` so the stack is only reachable from your own machine. Do not change them to `0.0.0.0` on shared or public networks.
- The stack is for local development. A shared instance would need real secrets management, a locked-down network and backups.

## 9. Current limits

- The `agent` service is a placeholder (`sleep infinity`) until the real entry point exists. The health check on it still verifies that PostgreSQL, Qdrant and Langfuse are reachable.
- Image versions are pinned in the compose files so every machine runs the same versions. Change them deliberately, not by switching to `latest`.