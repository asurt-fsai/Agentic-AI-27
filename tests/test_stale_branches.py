from datetime import date

import pytest

from fsai_agents.modules.github_automation.repo_rules import (
    find_stale_branches,
    format_stale_report,
    )

TODAY = date(2026, 12, 8)


def test_an_old_branch_is_stale_with_its_age():
    branches = [("feature/old", date(2026, 10, 1))]
    assert find_stale_branches(branches, TODAY) == [("feature/old", 68)]


def test_a_recent_branch_is_not_stale():
    branches = [("feature/new", date(2026, 12, 1))]
    assert find_stale_branches(branches, TODAY) == []


@pytest.mark.parametrize(
    "last_commit, is_stale",
    [(date(2026, 11, 8), False), (date(2026, 11, 7), True)],
)
def test_stale_means_more_than_30_days(last_commit, is_stale):
    stale = find_stale_branches([("feature/x", last_commit)], TODAY)
    assert (stale != []) == is_stale


def test_long_lived_branches_are_never_reported():
    branches = [("main", date(2025, 1, 1)), ("simulation-testing", date(2025, 1, 1))]
    assert find_stale_branches(branches, TODAY) == []


def test_the_oldest_branch_comes_first():
    branches = [("feature/b", date(2026, 11, 1)), ("feature/a", date(2026, 9, 1))]
    names = [name for name, age in find_stale_branches(branches, TODAY)]
    assert names == ["feature/a", "feature/b"]


def test_the_number_of_days_can_be_changed():
    branches = [("feature/x", date(2026, 11, 25))]
    assert find_stale_branches(branches, TODAY) == []
    assert find_stale_branches(branches, TODAY, days=10) == [("feature/x", 13)]



def test_the_report_lists_each_branch_with_its_age():
    report = format_stale_report([("feature/a", 98), ("feature/b", 37)])
    assert "| feature/a | 98 |" in report
    assert "| feature/b | 37 |" in report


def test_the_report_keeps_the_order_it_is_given():
    report = format_stale_report([("feature/a", 98), ("feature/b", 37)])
    assert report.index("feature/a") < report.index("feature/b")


def test_the_report_says_it_is_report_only_and_the_limit():
    report = format_stale_report([("feature/a", 98)], days=45)
    assert "Nothing is deleted" in report
    assert "45 days" in report


def test_an_empty_report_says_there_is_nothing_to_do():
    report = format_stale_report([])
    assert "No stale branches" in report
    assert "| Branch" not in report