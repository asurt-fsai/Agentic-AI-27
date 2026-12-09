"""Tests for the read-only git reader (T095). Real temporary git repos, no mocks."""

from __future__ import annotations

import subprocess
from pathlib import Path

from fsai_agents.modules.github_automation.git_helper import GitHelper
from fsai_agents.modules.github_automation.tools.git_reader import (
    GitReadError,
    _safe_path,
    check_ref,
    read_conflicted_files,
    read_log,
    run_git,
)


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


def commit(repo: Path, name: str, message: str) -> None:
    (repo / name).write_text(message + "\n")
    git(repo, "add", name)
    git(repo, "commit", "-q", "-m", message)


def refuses(call) -> bool:
    try:
        call()
    except GitReadError:
        return True
    return False


# --- check_ref ---------------------------------------------------------------


def test_normal_refs_are_accepted() -> None:
    for ref in ("main", "feature/x", "origin/main", "HEAD~3", "abc1234", "v1.2.3"):
        assert check_ref(ref) == ref


def test_dangerous_refs_are_refused() -> None:
    bad = ("", "-x", "--output=/tmp/x", "a b", "a..b", "a;b", "$(x)", "a\nb", "a`b`")
    for ref in bad:
        assert refuses(lambda ref=ref: check_ref(ref)), f"{ref!r} was accepted"


# --- run_git -----------------------------------------------------------------


def test_only_read_commands_run(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    for command in ("push", "commit", "config", "checkout", "reset", "merge"):
        assert refuses(lambda command=command: run_git(repo, command, [])), command


def test_flags_that_can_write_or_run_programs_are_refused(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    cases = (
        ("log", ["--output=/tmp/should-not-exist"]),
        ("log", ["-c", "core.pager=sh"]),
        ("log", ["-O/tmp/orders"]),
        ("diff", ["--ext-diff"]),
        ("diff", ["--textconv"]),
        ("log", ["--exec=true"]),
    )
    for command, args in cases:
        assert refuses(lambda c=command, a=args: run_git(repo, c, a)), f"{command} {args}"
    assert not Path("/tmp/should-not-exist").exists()


def test_a_normal_read_command_runs(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    out = run_git(repo, "log", ["--format=%s"])
    assert out.strip() == "chore: base"


# --- read_log ----------------------------------------------------------------


def test_read_log_returns_commits_newest_first_with_all_fields(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    git(repo, "switch", "-q", "-c", "feature/x")
    commit(repo, "b.txt", "feat(api): add b (#4)")
    (repo / "c.txt").write_text("c\n")
    git(repo, "add", "c.txt")
    git(repo, "commit", "-q", "-m", "fix: add c", "-m", "BREAKING CHANGE: c replaces b")
    commits = read_log(repo, "main", "feature/x")
    assert [c["subject"] for c in commits] == ["fix: add c", "feat(api): add b (#4)"]
    newest = commits[0]
    assert set(newest) == {"sha", "subject", "body", "author", "date"}
    assert len(newest["sha"]) >= 7
    assert newest["author"] == "t"
    assert "BREAKING CHANGE: c replaces b" in newest["body"]
    assert len(newest["date"]) == 10


def test_read_log_skips_merge_commits(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    git(repo, "switch", "-q", "-c", "feature/x")
    commit(repo, "b.txt", "feat: add b")
    git(repo, "switch", "-q", "main")
    commit(repo, "m.txt", "fix: on main")
    git(repo, "merge", "-q", "--no-ff", "-m", "Merge branch 'feature/x'", "feature/x")
    commits = read_log(repo, "HEAD~1", "HEAD")
    assert [c["subject"] for c in commits] == ["feat: add b"]


def test_read_log_with_nothing_new_is_empty(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    assert read_log(repo, "main", "main") == []


def test_read_log_refuses_a_bad_ref(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    assert refuses(lambda: read_log(repo, "--output=/tmp/x", "main"))
    assert refuses(lambda: read_log(repo, "main", "a..b"))


def test_read_log_on_an_unknown_ref_is_a_clear_error(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    assert refuses(lambda: read_log(repo, "main", "does-not-exist"))


def test_real_commits_become_a_changelog(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    git(repo, "switch", "-q", "-c", "feature/x")
    commit(repo, "b.txt", "feat(api): add b")
    commit(repo, "c.txt", "fix: repair c")
    draft = GitHelper().draft_changelog(read_log(repo, "main", "feature/x"), title="v0.1")
    assert draft.commit_count == 2
    assert "add b" in draft.markdown
    assert "repair c" in draft.markdown
    assert draft.advisory_only is True


# --- read_conflicted_files ---------------------------------------------------


def make_conflict(repo: Path) -> None:
    git(repo, "switch", "-q", "-c", "side")
    (repo / "a.txt").write_text("theirs\n")
    git(repo, "commit", "-q", "-am", "feat: side")
    git(repo, "switch", "-q", "main")
    (repo / "a.txt").write_text("ours\n")
    git(repo, "commit", "-q", "-am", "feat: main")
    assert git(repo, "merge", "side", check=False).returncode != 0


def test_no_conflicts_means_an_empty_result(tmp_path: Path) -> None:
    assert read_conflicted_files(new_repo(tmp_path)) == {}


def test_conflicted_files_are_read_with_their_markers(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    make_conflict(repo)
    files = read_conflicted_files(repo)
    assert list(files) == ["a.txt"]
    assert "<<<<<<<" in files["a.txt"]
    assert (repo / "a.txt").read_text() == files["a.txt"]


def test_real_conflicts_feed_the_conflict_explainer(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    make_conflict(repo)
    explanation = GitHelper().explain_merge_conflicts(read_conflicted_files(repo))
    assert explanation.total_hunks == 1


def test_a_huge_conflicted_file_is_refused_not_silently_skipped(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    make_conflict(repo)
    assert refuses(lambda: read_conflicted_files(repo, max_bytes=5))


def test_paths_outside_the_repo_are_refused(tmp_path: Path) -> None:
    repo = new_repo(tmp_path)
    assert refuses(lambda: _safe_path(repo, "../outside.txt"))
    assert refuses(lambda: _safe_path(repo, "/etc/passwd"))
    assert _safe_path(repo, "a.txt") == (repo / "a.txt").resolve()
