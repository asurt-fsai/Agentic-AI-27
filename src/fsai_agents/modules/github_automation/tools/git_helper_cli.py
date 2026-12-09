"""Command line front end for the Git helper: real commits and conflicts, drafts only (T095)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from fsai_agents.modules.github_automation.git_helper import GitHelper
from fsai_agents.modules.github_automation.tools.git_reader import (
    GitReadError,
    read_conflicted_files,
    read_log,
)

FOOTER = "\nNothing was changed: this is a draft for a person to read."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Draft a changelog from real commits, or explain current merge conflicts"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    changelog = sub.add_parser("changelog", help="draft a changelog for BASE..HEAD")
    changelog.add_argument("--base", required=True)
    changelog.add_argument("--head", required=True)
    changelog.add_argument("--title", default="Unreleased")
    sub.add_parser("conflicts", help="explain the merge conflicts in the working tree")
    return parser


def main(argv: Sequence[str] | None = None, repo: Path | None = None) -> int:
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return int(exc.code or 0)
    repo = repo or Path.cwd()
    helper = GitHelper()
    try:
        if args.command == "changelog":
            commits = read_log(repo, args.base, args.head)
            if not commits:
                print(f"No commits in {args.base}..{args.head}.")
                return 0
            draft = helper.draft_changelog(commits, title=args.title)
            print(draft.markdown + FOOTER)
            return 0
        files = read_conflicted_files(repo)
        if not files:
            print("No merge conflicts found.")
            return 0
        explanation = helper.explain_merge_conflicts(files)
        print(explanation.markdown + FOOTER)
        return 0
    except GitReadError as exc:
        print(f"ERROR: {exc}")
        return 2
