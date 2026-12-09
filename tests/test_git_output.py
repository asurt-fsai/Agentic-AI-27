from datetime import date

from fsai_agents.modules.github_automation.repo_rules import (
    check_commit_log,
    parse_branch_list,
)


def test_branch_list_becomes_names_and_dates():
    text = "origin/feature/a\t2026-10-01\norigin/main\t2026-12-01\n"
    assert parse_branch_list(text) == [
        ("feature/a", date(2026, 10, 1)),
        ("main", date(2026, 12, 1)),
    ]


def test_the_origin_pointer_lines_are_ignored():
    text = "origin\t2026-12-01\norigin/HEAD\t2026-12-01\norigin/fix/a\t2026-10-01\n"
    assert parse_branch_list(text) == [("fix/a", date(2026, 10, 1))]


def test_blank_lines_in_the_branch_list_are_ignored():
    assert parse_branch_list("\n\n") == []


def test_a_good_commit_log_has_no_problems():
    log = "a1b2c3d\tfeat(rag): add verifier\n9f8e7d6\tfix: handle empty bags\n"
    assert check_commit_log(log) == []


def test_each_bad_commit_is_reported_with_its_short_hash():
    log = "a1b2c3d\tfeat(rag): add verifier\n9f8e7d6\tFix held-out test assertions\n"
    problems = check_commit_log(log)
    assert len(problems) == 1
    assert problems[0].startswith("9f8e7d6")


def test_merge_commits_in_the_log_are_skipped():
    assert check_commit_log("1111111\tMerge branch 'staging' into feature/x\n") == []


def test_an_empty_commit_log_has_no_problems():
    assert check_commit_log("") == []
