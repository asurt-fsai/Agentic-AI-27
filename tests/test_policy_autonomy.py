import pytest

from fsai_agents.core.policy.autonomy import (
    Action,
    ActionKind,
    AutonomyLevel,
    Policy,
    Verdict,
)

READ = Action("sim.read_results", ActionKind.READ)
DRAFT = Action("github.draft_pr", ActionKind.DRAFT)
WRITE = Action("github.open_pr", ActionKind.WRITE)
COMMENT = Action("github.comment", ActionKind.WRITE)


@pytest.mark.parametrize(
    "level, action, expected",
    [
        (AutonomyLevel.READ_ONLY, READ, Verdict.ALLOW),
        (AutonomyLevel.READ_ONLY, DRAFT, Verdict.DENY),
        (AutonomyLevel.READ_ONLY, WRITE, Verdict.DENY),
        (AutonomyLevel.PROPOSE, READ, Verdict.ALLOW),
        (AutonomyLevel.PROPOSE, DRAFT, Verdict.ALLOW),
        (AutonomyLevel.PROPOSE, WRITE, Verdict.NEEDS_APPROVAL),
        (AutonomyLevel.LIMITED, WRITE, Verdict.NEEDS_APPROVAL),
    ],
)
def test_levels(level, action, expected):
    assert Policy(level).evaluate(action) is expected


def test_level2_allowlisted_write_runs_without_approval():
    policy = Policy(AutonomyLevel.LIMITED, auto_writes=frozenset({"github.comment"}))
    assert policy.evaluate(COMMENT) is Verdict.ALLOW
    assert policy.evaluate(WRITE) is Verdict.NEEDS_APPROVAL  # not on the list


@pytest.mark.parametrize("level", list(AutonomyLevel))
@pytest.mark.parametrize(
    "name", ["git.merge", "git.delete_branch", "notion.delete_page", "vehicle.publish"]
)
def test_hard_denies_apply_at_every_level(level, name):
    for kind in ActionKind:
        assert Policy(level).evaluate(Action(name, kind)) is Verdict.DENY


def test_auto_writes_rejected_below_level_2():
    with pytest.raises(ValueError):
        Policy(AutonomyLevel.PROPOSE, auto_writes=frozenset({"github.comment"}))


def test_hard_denied_action_cannot_be_allowlisted():
    with pytest.raises(ValueError):
        Policy(AutonomyLevel.LIMITED, auto_writes=frozenset({"git.merge"}))


def test_fingerprint_depends_on_what_runs():
    a = Action("github.comment", ActionKind.WRITE, "pr/1", {"text": "hello"})
    b = Action("github.comment", ActionKind.WRITE, "pr/1", {"text": "hello!"})
    assert a.fingerprint() == a.fingerprint()
    assert a.fingerprint() != b.fingerprint()


@pytest.mark.parametrize("action", [READ, DRAFT])
def test_level2_allows_reads_and_drafts(action):
    assert Policy(AutonomyLevel.LIMITED).evaluate(action) is Verdict.ALLOW


@pytest.mark.parametrize("name", ["hardware.flash", "index.delete_doc"])
def test_additional_hard_denies(name):
    for level in AutonomyLevel:
        for kind in ActionKind:
            assert Policy(level).evaluate(Action(name, kind)) is Verdict.DENY


@pytest.mark.parametrize(
    "target, expected",
    [
        ("main", Verdict.NEEDS_APPROVAL),
        ("develop", Verdict.NEEDS_APPROVAL),
        ("feature/x", Verdict.ALLOW),
    ],
)
def test_allowlisted_write_respects_protected_targets(target, expected):
    policy = Policy(AutonomyLevel.LIMITED, auto_writes={"git.commit"}, protected_targets=())
    assert policy.evaluate(Action("git.commit", ActionKind.WRITE, target)) is expected


def test_custom_deny_prefixes_cannot_remove_the_hard_ceiling():
    policy = Policy(AutonomyLevel.LIMITED, deny_prefixes=("custom.",))
    assert policy.evaluate(Action("custom.write", ActionKind.WRITE)) is Verdict.DENY
    assert policy.evaluate(Action("git.merge", ActionKind.READ)) is Verdict.DENY


def test_action_round_trip_and_fingerprint():
    action = Action("git.commit", ActionKind.WRITE, "feature/x", {"repo": "fsai", "patch": "123"})
    restored = Action.from_dict(action.to_dict())
    reordered = Action(
        "git.commit", ActionKind.WRITE, "feature/x", {"patch": "123", "repo": "fsai"}
    )
    assert restored == reordered == action
    assert restored.fingerprint() == reordered.fingerprint() == action.fingerprint()

    for field, value in [
        ("name", "git.other"),
        ("kind", "draft"),
        ("target", "develop"),
        ("params", {"repo": "other", "patch": "123"}),
    ]:
        changed = Action.from_dict({**action.to_dict(), field: value})
        assert changed.fingerprint() != action.fingerprint()
