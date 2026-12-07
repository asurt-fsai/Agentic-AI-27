import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from unittest.mock import Mock, call
from uuid import uuid4

import pytest

from fsai_agents.core.orchestrator import Orchestrator
from fsai_agents.core.policy.autonomy import Action, ActionKind, AutonomyLevel, Policy

pytestmark = pytest.mark.skipif("DATABASE_URL" not in os.environ, reason="needs local Postgres")

ACTION = Action("git.commit", ActionKind.WRITE, "feature/x", {"repo": "fsai", "patch": "abc"})


@pytest.fixture
def run_id():
    return f"t012-{uuid4()}"


def orchestrator(tool):
    return Orchestrator({"agent": Policy(AutonomyLevel.PROPOSE)}, {ACTION.name: tool})


def start(runner, run_id):
    return runner.start(
        run_id=run_id, agent="agent", task="task", requester="requester", action=ACTION
    )


def approve_in_new_process(run_id, waiting):
    tool = Mock(return_value={"receipt": "saved"})
    restarted = orchestrator(tool)
    assert restarted.status(run_id) == restarted.resume(run_id) == waiting
    completed = restarted.approve(run_id, approver="reviewer")
    tool.assert_called_once_with(ACTION, idempotency_key=ACTION.fingerprint())
    return completed


def test_restart_waiting_for_approval_and_repeat_calls(run_id):
    tool = Mock(return_value={"receipt": "saved"})
    waiting = start(orchestrator(tool), run_id)
    assert waiting.state == "waiting_approval"
    assert waiting.pending_action == ACTION.to_dict()
    tool.assert_not_called()

    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        completed = pool.submit(approve_in_new_process, run_id, waiting).result()
    assert completed.state == "completed"

    restarted_again = orchestrator(tool)
    with pytest.raises(ValueError, match="not waiting"):
        restarted_again.approve(run_id, approver="reviewer")
    assert restarted_again.resume(run_id) == restarted_again.resume(run_id) == completed
    tool.assert_not_called()


def test_crash_after_side_effect_retries_with_same_idempotency_key(run_id):
    receipts = {}
    side_effects = []

    def write(action, *, idempotency_key):
        if idempotency_key not in receipts:
            side_effects.append(action)
            receipts[idempotency_key] = {"receipt": "saved"}
            raise RuntimeError("simulated crash after write")
        return receipts[idempotency_key]

    tool = Mock(side_effect=write)
    first = orchestrator(tool)
    assert start(first, run_id).state == "waiting_approval"
    with pytest.raises(RuntimeError, match="simulated crash after write"):
        first.approve(run_id, approver="reviewer")

    restarted = orchestrator(tool)
    completed = restarted.resume(run_id)
    assert completed.state == "completed"
    assert completed.results == [{"action": ACTION.name, "result": {"receipt": "saved"}}]
    assert [event["event"] for event in completed.audit] == [
        "policy_check",
        "approval_decision",
        "executed",
    ]
    assert restarted.resume(run_id) == completed
    assert side_effects == [ACTION]
    assert tool.call_args_list == [call(ACTION, idempotency_key=ACTION.fingerprint())] * 2
