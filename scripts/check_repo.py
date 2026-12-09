import argparse
import subprocess
import sys
from datetime import date

from fsai_agents.modules.github_automation.repo_rules import (
    STALE_DAYS,
    check_branch_name,
    check_commit_log,
    find_stale_branches,
    format_stale_report,
    parse_branch_list,
)


def git(*args):
    result = subprocess.run(["git", *args], capture_output=True, text=True, check=True)
    return result.stdout


def main():
    parser = argparse.ArgumentParser(
        description="Check branch names and commit titles, or print the stale-branch report"
    )
    parser.add_argument("--branch", help="the branch name to check")
    parser.add_argument(
        "--commits",
        nargs=2,
        metavar=("BASE", "HEAD"),
        help="check the commit titles in BASE..HEAD",
    )
    parser.add_argument("--stale", action="store_true", help="print the stale-branch report")
    parser.add_argument(
        "--days",
        type=int,
        default=STALE_DAYS,
        help="days without a commit before a branch counts as stale",
    )
    args = parser.parse_args()

    problems = []
    if args.branch:
        problems += check_branch_name(args.branch)
    if args.commits:
        base, head = args.commits
        problems += check_commit_log(git("log", "--format=%h%x09%s", f"{base}..{head}"))
    for problem in problems:
        print(f"FAIL: {problem}")

    if args.stale:
        refs = git(
            "for-each-ref",
            "--format=%(refname:short)%09%(committerdate:short)",
            "refs/remotes/origin",
        )
        stale = find_stale_branches(parse_branch_list(refs), date.today(), args.days)
        print(format_stale_report(stale, args.days))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
