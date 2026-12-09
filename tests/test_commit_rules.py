import pytest

from fsai_agents.modules.github_automation.repo_rules import check_commit_message


@pytest.mark.parametrize(
    "message",
    [
        "feat(rag): add citation verifier",
        "fix: handle empty bags",
        "docs(decisions): add ADR-002 staging",
        "ci: add nightly workflow",
        "style(rag): apply ruff formatting",
    ],
)
def test_good_messages_pass(message):
    assert check_commit_message(message) == []


def test_only_the_first_line_is_checked():
    message = "feat(sim): add case builder\n\nA longer explanation, as many lines\nas needed.\n"
    assert check_commit_message(message) == []


@pytest.mark.parametrize(
    "message",
    [
        "Merge pull request #22 from asurt-fsai/feature/rag-hybrid-citations-refusal",
        "Merge branch 'staging' into feature/repo-controller",
    ],
)
def test_merge_commits_are_skipped(message):
    assert check_commit_message(message) == []


@pytest.mark.parametrize(
    "message",
    [
        "implementing orchestrator with autonomy and policy levels",
        "Fix held-out test assertions",
        "feat add thing",
        "feat(rag) add thing",
        "feat(): add thing",
        "hotfix: add thing",
        "Feat: add thing",
        "feat:add thing",
        "feat: ",
        "",
    ],
)
def test_bad_messages_fail(message):
    assert check_commit_message(message) != []


def test_a_first_line_over_72_characters_fails():
    problems = check_commit_message("feat(rag): " + "x" * 70)
    assert len(problems) == 1
    assert "72" in problems[0]


def test_exactly_72_characters_is_allowed():
    assert check_commit_message("feat: " + "x" * 66) == []


def test_the_message_shows_the_first_line_and_the_shape():
    problems = check_commit_message("Fix held-out test assertions")
    assert "Fix held-out test assertions" in problems[0]
    assert "type(scope): subject" in problems[0]
