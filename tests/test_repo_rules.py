import pytest

from fsai_agents.modules.github_automation.repo_rules import check_branch_name


@pytest.mark.parametrize(
    "name",
    ["feature/doc-checker", "fix/typo-1", "docs/hardware-table", "chore/bump-ruff"],
)
def test_good_branch_names_pass(name):
    assert check_branch_name(name) == []


@pytest.mark.parametrize(
    "name",
    [
        "main",
        "staging",
        "simulation-testing",
        "github-automation",
        "control-tuning",
        "notion-automation",
    ],
)
def test_long_lived_branches_are_exempt(name):
    assert check_branch_name(name) == []


@pytest.mark.parametrize(
    "name",
    [
        "my-branch",
        "hotfix/something",
        "feature/Doc-Checker",
        "feature/doc_checker",
        "feature/doc checker",
        "feature/",
        "feature/a/b",
        "/doc-checker",
    ],
)
def test_bad_branch_names_fail(name):
    assert check_branch_name(name) != []


def test_the_message_names_the_branch_and_the_rule():
    problems = check_branch_name("my-branch")
    assert "my-branch" in problems[0]
    assert "type/short-name" in problems[0]
