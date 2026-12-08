import re
from datetime import date

BRANCH_TYPES = ("feature", "fix", "docs", "chore", "test", "refactor")

EXEMPT_BRANCHES = (
    "main",
    "staging",
    "simulation-testing",
    "github-automation",
    "control-tuning",
    "notion-automation",
)

BRANCH_PATTERN = re.compile(r"(" + "|".join(BRANCH_TYPES) + r")/[a-z0-9]+(-[a-z0-9]+)*")

def check_branch_name(name):
    if name in EXEMPT_BRANCHES:
        return []
    if BRANCH_PATTERN.fullmatch(name):
        return []
    return [
        f"Branch '{name}' does not match type/short-name. "
        f"The type is one of {', '.join(BRANCH_TYPES)}, "
        "then lowercase letters, digits and hyphens only"      
    ]

COMMIT_TYPES = ("feat", "fix", "docs", "style", "refactor", "test", "chore", "ci")

COMMIT_PATTERN = re.compile(r"(" + "|".join(COMMIT_TYPES) + r")(\([a-z0-9-]+\))?: \S.*")

COMMIT_LIMIT = 72

MERGE_PREFIXES = ("Merge pull request", "Merge branch", "Merge remote-tracking branch")


def check_commit_message(message):
    lines = message.strip().splitlines()
    first_line = lines[0] if lines else ""
    if first_line.startswith(MERGE_PREFIXES):
        return []
    if not COMMIT_PATTERN.fullmatch(first_line):
        return [
            f"Commit message '{first_line}' does not match type(scope): subject. "
            f"The type is one of {', '.join(COMMIT_TYPES)}"
        ]
    if len(first_line) > COMMIT_LIMIT:
        return [
            f"Commit message first line is {len(first_line)} characters, "
            f"the limit is {COMMIT_LIMIT}"
        ]
    return [] 


STALE_DAYS = 30


def find_stale_branches(branches, today, days=STALE_DAYS):
    stale = []
    for name, last_commit in branches:
        if name in EXEMPT_BRANCHES:
            continue
        age = (today - last_commit).days
        if age > days:
            stale.append((name, age))
    return sorted(stale, key=lambda item: item[1], reverse=True)

def format_stale_report(stale, days=STALE_DAYS):
    lines = ["## Stale branches", ""]
    if not stale:
        lines.append(f"No stale branches. Every branch had a commit in the last {days} days.")
        return "\n".join(lines)
    lines.append(f"No commit for more than {days} days. This is a report only. Nothing is deleted.")
    lines.append("")
    lines.append("| Branch | Days since last commit |")
    lines.append("|---|---|")
    for name, age in stale:
        lines.append(f"| {name} | {age} |")
    return "\n".join(lines)



def parse_branch_list(text):
    branches = []
    for line in text.splitlines():
        if not line.strip():
            continue
        ref, day = line.split("\t")
        if not ref.startswith("origin/"):
            continue
        name = ref.removeprefix("origin/")
        if name == "HEAD":
            continue
        branches.append((name, date.fromisoformat(day)))
    return branches


def check_commit_log(text):
    problems = []
    for line in text.splitlines():
        if not line.strip():
            continue
        short_hash, subject = line.split("\t", 1)
        for problem in check_commit_message(subject):
            problems.append(f"{short_hash}: {problem}")
    return problems