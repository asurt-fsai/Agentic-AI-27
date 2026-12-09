"""Tests for the command line front end of the Git helper (T095)."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fsai_agents.modules.github_automation.tools.git_helper_cli import main


def git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=repo,
        capture_output=True,
        text=True,
        check=check,
    )


def new_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q", "-b", "main")
    (repo / "a.txt").write_text("one\n")
    git(repo, "add", "a.txt")
    git(repo, "commit", "-q", "-m", "chore: base")
    return repo


def test_changelog_prints_markdown_for_real_commits(tmp_path: Path, capsys) -> None:
    repo = new_repo(tmp_path)
    git(repo, "switch", "-q", "-c", "feature/x")
    (repo / "b.txt").write_text("b\n")
    git(repo, "add", "b.txt")
    git(repo, "commit", "-q", "-m", "feat(api): add b")
    code = main(["changelog", "--base", "main", "--head", "feature/x", "--title", "v0.1"], repo)
    out = capsys.readouterr().out
    assert code == 0
    assert "v0.1" in out
    assert "add b" in out


def test_changelog_with_no_new_commits_says_so(tmp_path: Path, capsys) -> None:
    repo = new_repo(tmp_path)
    code = main(["changelog", "--base", "main", "--head", "main"], repo)
    assert code == 0
    assert "No commits" in capsys.readouterr().out


def test_changelog_refuses_a_dangerous_ref(tmp_path: Path, capsys) -> None:
    repo = new_repo(tmp_path)
    code = main(["changelog", "--base", "--output=/tmp/x", "--head", "main"], repo)
    assert code == 2


def test_conflicts_explains_a_real_conflict(tmp_path: Path, capsys) -> None:
    repo = new_repo(tmp_path)
    git(repo, "switch", "-q", "-c", "side")
    (repo / "a.txt").write_text("theirs\n")
    git(repo, "commit", "-q", "-am", "feat: side")
    git(repo, "switch", "-q", "main")
    (repo / "a.txt").write_text("ours\n")
    git(repo, "commit", "-q", "-am", "feat: main")
    git(repo, "merge", "side", check=False)
    code = main(["conflicts"], repo)
    out = capsys.readouterr().out
    assert code == 0
    assert "a.txt" in out
    assert "Nothing was changed" in out


def test_conflicts_with_none_says_so(tmp_path: Path, capsys) -> None:
    repo = new_repo(tmp_path)
    assert main(["conflicts"], repo) == 0
    assert "No merge conflicts" in capsys.readouterr().out
