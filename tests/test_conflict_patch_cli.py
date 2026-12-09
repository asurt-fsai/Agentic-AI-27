"""Tests for the command line front end of the conflict patch agent (T096)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fsai_agents.modules.github_automation.tools.conflict_patch_cli import main


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=check,
    )


def make_conflict(tmp_path: Path, name: str, base: str, ours: str, theirs: str) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / name).write_text(base)
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", "chore: base")
    git(repo, "switch", "-q", "-c", "side")
    (repo / name).write_text(theirs)
    git(repo, "commit", "-q", "-am", "feat: side")
    git(repo, "switch", "-q", "main")
    (repo / name).write_text(ours)
    git(repo, "commit", "-q", "-am", "feat: main")
    git(repo, "merge", "side", check=False)
    return repo


def test_drafts_a_resolution_for_an_import_conflict(tmp_path: Path, capsys) -> None:
    repo = make_conflict(
        tmp_path,
        "m.py",
        "import os\n\n\ndef f():\n    return 1\n",
        "import os\nimport sys\n\n\ndef f():\n    return 1\n",
        "import os\nimport json\n\n\ndef f():\n    return 1\n",
    )
    code = main([], repo)
    out = capsys.readouterr().out
    assert code == 0
    assert "m.py" in out
    assert "draft_ready" in out
    assert "import json" in out and "import sys" in out
    assert "Nothing was changed" in out


def test_ambiguous_conflict_is_left_to_the_author(tmp_path: Path, capsys) -> None:
    repo = make_conflict(
        tmp_path,
        "r.py",
        "def rate() -> int:\n    return 5\n",
        "def rate() -> int:\n    return 10\n",
        "def rate() -> int:\n    return 20\n",
    )
    code = main([], repo)
    out = capsys.readouterr().out
    assert code == 0
    assert "needs_manual_resolution" in out


def test_it_changes_nothing_in_the_repository(tmp_path: Path, capsys) -> None:
    repo = make_conflict(
        tmp_path,
        "m.py",
        "import os\n",
        "import os\nimport sys\n",
        "import os\nimport json\n",
    )
    before_file = (repo / "m.py").read_bytes()
    before_log = git(repo, "log", "--oneline", "--all").stdout
    before_status = git(repo, "status", "--porcelain").stdout
    main([], repo)
    assert (repo / "m.py").read_bytes() == before_file
    assert git(repo, "log", "--oneline", "--all").stdout == before_log
    assert git(repo, "status", "--porcelain").stdout == before_status


def test_no_conflicts_says_so(tmp_path: Path, capsys) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    assert main([], repo) == 0
    assert "No merge conflicts" in capsys.readouterr().out
