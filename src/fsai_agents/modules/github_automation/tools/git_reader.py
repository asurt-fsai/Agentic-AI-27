"""Read-only git access for the GitHub helpers (T095).

No shell, a short allow-list of commands and flags, and every ref checked, so
a branch name or a repository config can never make git write or run a program.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

GIT_TIMEOUT_SECONDS = 30
MAX_CONFLICT_FILE_BYTES = 1_000_000

ALLOWED_COMMANDS = frozenset({"log", "diff"})
ALLOWED_FLAGS = frozenset({"--no-merges", "--name-only", "--no-ext-diff", "--no-textconv"})
ALLOWED_FLAG_PREFIXES = ("--format=", "--date=", "--diff-filter=", "--max-count=")

SAFE_REF = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@~^-]*")

RECORD_END = "\x1e"
FIELD_SEP = "\x1f"
LOG_FORMAT = f"--format=%H{FIELD_SEP}%an{FIELD_SEP}%ad{FIELD_SEP}%s{FIELD_SEP}%b{RECORD_END}"


class GitReadError(Exception):
    """Raised when a git read is refused or fails."""


def check_ref(ref: str) -> str:
    """Return the ref if it is a plain branch, tag, or commit name; otherwise refuse."""
    if not SAFE_REF.fullmatch(ref) or ".." in ref:
        raise GitReadError(f"Refusing unsafe git ref: {ref!r}")
    return ref


def _check_arg(arg: str) -> None:
    if arg.startswith("-"):
        if arg in ALLOWED_FLAGS or arg.startswith(ALLOWED_FLAG_PREFIXES):
            return
        raise GitReadError(f"Refusing git flag: {arg!r}")
    if ".." in arg:
        parts = arg.split("..")
        if len(parts) != 2:
            raise GitReadError(f"Refusing unsafe git range: {arg!r}")
        for part in parts:
            check_ref(part)
        return
    check_ref(arg)


def run_git(repo: Path, command: str, args: list[str]) -> str:
    """Run one allow-listed read-only git command inside `repo` and return its output."""
    if command not in ALLOWED_COMMANDS:
        raise GitReadError(f"Refusing git command: {command!r}")
    for arg in args:
        _check_arg(arg)
    try:
        result = subprocess.run(
            ["git", "--no-pager", command, *args],
            cwd=repo,
            capture_output=True,
            text=True,
            check=True,
            timeout=GIT_TIMEOUT_SECONDS,
        )
    except subprocess.CalledProcessError as exc:
        raise GitReadError(f"git {command} failed: {exc.stderr.strip()}") from exc
    except subprocess.TimeoutExpired as exc:
        raise GitReadError(f"git {command} timed out") from exc
    return result.stdout


def read_log(repo: Path, base: str, head: str, max_count: int = 200) -> list[dict[str, str]]:
    """Return the non-merge commits in base..head, newest first."""
    check_ref(base)
    check_ref(head)
    out = run_git(
        repo,
        "log",
        [
            "--no-merges",
            f"--max-count={int(max_count)}",
            "--date=short",
            LOG_FORMAT,
            f"{base}..{head}",
        ],
    )
    commits: list[dict[str, str]] = []
    for record in out.split(RECORD_END):
        if not record.strip():
            continue
        sha, author, date, subject, body = record.strip("\n").split(FIELD_SEP, 4)
        commits.append(
            {
                "sha": sha,
                "subject": subject,
                "body": body.strip(),
                "author": author,
                "date": date,
            }
        )
    return commits


def _safe_path(repo: Path, name: str) -> Path:
    root = repo.resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise GitReadError(f"Refusing path outside the repository: {name!r}")
    return path


def read_conflicted_files(repo: Path, max_bytes: int = MAX_CONFLICT_FILE_BYTES) -> dict[str, str]:
    """Return {path: text} for every file git reports as unmerged."""
    out = run_git(repo, "diff", ["--name-only", "--diff-filter=U"])
    files: dict[str, str] = {}
    for name in out.splitlines():
        if not name.strip():
            continue
        path = _safe_path(repo, name)
        if not path.is_file():
            continue
        if path.stat().st_size > max_bytes:
            raise GitReadError(f"Conflicted file {name!r} is larger than {max_bytes} bytes")
        files[name] = path.read_text(errors="replace")
    return files
