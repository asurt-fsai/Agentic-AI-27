from unittest.mock import Mock

import pytest

from fsai_agents.core.orchestrator import gate
from fsai_agents.core.policy.autonomy import Action, ActionKind, AutonomyLevel, Policy

ACTION = Action("git.commit", ActionKind.WRITE, "feature/x")


@pytest.fixture
def setup_executor():
    tool = Mock(return_value={"receipt": "saved"})
    execute = gate.make_executor({"agent": Policy(AutonomyLevel.PROPOSE)}, {ACTION.name: tool})
    state = {"run_id": "run", "agent": "agent", "pending": ACTION.to_dict()}
    return execute, tool, state


@pytest.mark.parametrize("name", ["git.merge", "unknown"])
def test_denied_or_unregistered_action_cannot_execute(setup_executor, name):
    execute, tool, state = setup_executor
    action = Action(name, ActionKind.WRITE)
    state["pending"] = action.to_dict()
    state["approvals"] = {action.fingerprint(): {"approved": True, "approver": "reviewer"}}
    with pytest.raises(gate.PolicyViolation):
        execute(state)
    tool.assert_not_called()


@pytest.mark.parametrize(
    "approvals",
    [
        {},
        {"different-fingerprint": {"approved": True, "approver": "reviewer"}},
        {ACTION.fingerprint(): {"approved": True, "approver": " "}},
        {ACTION.fingerprint(): {"approved": "true", "approver": "reviewer"}},
    ],
)
def test_executor_requires_named_approval_bound_to_action(setup_executor, approvals):
    execute, tool, state = setup_executor
    state["approvals"] = approvals
    with pytest.raises(gate.ApprovalRequired):
        execute(state)
    tool.assert_not_called()


def test_executor_passes_fingerprint_as_idempotency_key(setup_executor):
    execute, tool, state = setup_executor
    fingerprint = ACTION.fingerprint()
    state["approvals"] = {fingerprint: {"approved": True, "approver": "reviewer"}}
    update = execute(state)
    tool.assert_called_once_with(ACTION, idempotency_key=fingerprint)
    assert update["executed"] == [fingerprint]
    assert update["results"] == [{"action": ACTION.name, "result": {"receipt": "saved"}}]


def test_executor_skips_checkpointed_action(setup_executor):
    execute, tool, state = setup_executor
    fingerprint = ACTION.fingerprint()
    state["approvals"] = {fingerprint: {"approved": True, "approver": "reviewer"}}
    state["executed"] = [fingerprint]
    update = execute(state)
    assert update["outcome"] == "completed"
    assert update["audit"][0]["event"] == "skipped_already_executed"
    tool.assert_not_called()


@pytest.mark.parametrize("approver", ["", " ", None])
def test_gate_rejects_unnamed_approval_even_if_previous_approval_exists(monkeypatch, approver):
    monkeypatch.setattr(gate, "interrupt", lambda _: {"approved": True, "approver": approver})
    state = {
        "run_id": "run",
        "agent": "agent",
        "pending": ACTION.to_dict(),
        "approvals": {ACTION.fingerprint(): {"approved": True, "approver": "previous"}},
    }
    update = gate.approval_gate(state)
    assert update["audit"][0]["approved"] is False
    assert gate.route_after_gate({**state, **update}) == "blocked"


def test_unknown_agent_fails_closed(setup_executor):
    execute, tool, state = setup_executor
    state["agent"] = "unknown"
    with pytest.raises(KeyError):
        execute(state)
    tool.assert_not_called()
