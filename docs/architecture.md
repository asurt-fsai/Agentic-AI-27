# Supervisory runtime

The shared LangGraph supervisor takes a typed action from an entry point or prepares one
from an event. It checks the assigned policy, interrupts for approval when required, and
executes through a registered handler. The executor checks policy again and receives an
idempotency key tied to the action. Each run has an audit trail and checkpointed results.

## GitHub

The GitHub App accepts signed pull request and push events for an allowlist of repositories.
Each route matches a GitHub installation and receives a repository-scoped access token.
PostgreSQL checkpoints preserve prepared actions and their outcomes. Redelivering an event
reuses its run. The GitHub Actions adapter uses the same pull request workflow with
in-memory checkpoints for the lifetime of the job.

The pull request graph runs deterministic branch and commit checks, then delegates the
review, summary, and changelog draft. The supervisor authorizes the resulting comment.
The GitHub App can enrich opted-in repositories with a Gemini technical overview from
filtered PR metadata when its runtime has `GEMINI_API_KEY` configured.
The GitHub executor rechecks the PR's head SHA and open status before updating the marked
comment. The App evaluates branch pushes through a read-only rules action. Scheduled
stale-branch reporting continues through the existing Actions workflow.

When GitHub reports a merge conflict, the comment directs the author to the local conflict
workflow. `python scripts/conflict_patch.py` runs a Level 1 draft action on the files Git
reports as conflicted. It checks Python, YAML, and XML syntax before returning the draft.
The author reviews and applies any resolution. Merge and branch deletion stay human-operated.

## On-demand engineering workflows

`python -m fsai_agents.maintenance simulation-report PATH` classifies a completed run
from its `report.json` and `job.json` artifacts.

`python -m fsai_agents.maintenance knowledge-search INDEX.jsonl "QUERY"` searches public
index entries and verifies returned citation spans. `--namespace` limits the search to a
module. Both commands are read-only and use process-local checkpoints.

## Remaining integrations

The runtime still needs ROS 2 CI routing, live telemetry and diagnostic tools, simulation
execution and verification, Notion synchronization, and Qdrant/HyDE retrieval. Conflict
drafting uses the local Git checkout and the existing patch verifier. A GitHub webhook
worker can resume a checkpoint on redelivery. Events waiting to start are held in memory.
