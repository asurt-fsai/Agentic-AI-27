"""Command line front end for the conflict patch agent: drafts only, nothing is applied (T096)."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from functools import partial
from getpass import getuser
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from fsai_agents.core.policy.autonomy import Action, ActionKind
from fsai_agents.modules.github_automation.graph import GitHubSwarmGraph
from fsai_agents.modules.github_automation.tools.git_reader import (
    GitReadError,
    read_conflicted_files,
)

FOOTER = (
    "\nNothing was changed: no file was written, staged or committed. "
    "This is a draft for the author to read and approve."
)


def main(argv: Sequence[str] | None = None, repo: Path | None = None) -> int:
    """Draft a resolution for every file that git reports as conflicted."""
    del argv  # no options yet; the command only reads the current repository
    repo = repo or Path.cwd()
    try:
        files = read_conflicted_files(repo)
    except GitReadError as exc:
        print(f"ERROR: {exc}")
        return 2
    if not files:
        print("No merge conflicts found.")
        return 0
    orchestrator = GitHubSwarmGraph().build_orchestrator(
        checkpointer_factory=partial(nullcontext, InMemorySaver())
    )
    for name, text in sorted(files.items()):
        result = orchestrator.start(
            run_id=f"github:conflict:{uuid4()}",
            agent="conflict_patch",
            task="github.conflict_draft",
            requester=getuser(),
            action=Action(
                "github.draft_conflict_patch",
                ActionKind.DRAFT,
                params={"file_path": name, "content": text},
            ),
        )
        draft = result.results[0]["result"]
        print(f"## {name}: {draft['status']}\n")
        print(draft["markdown"])
        print()
    print(FOOTER)
    return 0
