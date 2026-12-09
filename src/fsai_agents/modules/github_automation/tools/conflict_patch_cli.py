"""Command line front end for the conflict patch agent: drafts only, nothing is applied (T096)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from fsai_agents.modules.github_automation.conflict_patch_agent import MergeConflictPatchAgent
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
    agent = MergeConflictPatchAgent()
    for name, text in sorted(files.items()):
        draft = agent.propose_resolution(name, text)
        print(f"## {name}: {draft.status}\n")
        print(draft.markdown)
        print()
    print(FOOTER)
    return 0
