from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from fsai_agents.core.orchestrator import ApprovalRequired, Orchestrator
from fsai_agents.core.orchestrator.gate import (
    RunState,
    execution_context,
    make_executor,
    make_policy_check,
)
from fsai_agents.core.policy.autonomy import Action, ActionKind, AutonomyLevel, Policy

WRITE = Action("git.commit", ActionKind.WRITE, "feature/x", {"patch": "patch-id", "repo": "fsai"})


@pytest.fixture
def tool():
    return Mock(return_value={"receipt": "saved"})


@pytest.fixture
def make_orchestrator(tool):
    saver = InMemorySaver()

    def make(policies=None):
        return Orchestrator(
            policies if policies is not None else {"agent": Policy(AutonomyLevel.PROPOSE)},
            {WRITE.name: tool},
            checkpointer_factory=lambda: nullcontext(saver),
        )

    return make


def start(orchestrator, action=WRITE, *, run_id="run", agent="agent"):
    return orchestrator.start(
        run_id=run_id,
        agent=agent,
        task="task",
        requester="requester",
        trace_id="trace",
        action=action,
    )


def test_level_zero_write_is_blocked(make_orchestrator, tool):
    orchestrator = make_orchestrator({"agent": Policy(AutonomyLevel.READ_ONLY)})
    assert start(orchestrator).state == "blocked"
    tool.assert_not_called()


def test_level_one_write_waits_then_executes_once(make_orchestrator, tool):
    orchestrator = make_orchestrator()
    waiting = start(orchestrator)
    assert waiting.state == "waiting_approval"
    assert waiting.pending_action == WRITE.to_dict()
    assert orchestrator.status("run") == waiting
    tool.assert_not_called()

    completed = orchestrator.approve("run", approver="reviewer")
    assert completed.state == "completed"
    assert completed.pending_action is None
    assert completed.results == [{"action": WRITE.name, "result": {"receipt": "saved"}}]
    tool.assert_called_once_with(WRITE, idempotency_key=WRITE.fingerprint())


@pytest.mark.parametrize("approver, approved", [("reviewer", False), (" ", True)])
def test_rejected_or_unnamed_decision_blocks_write(make_orchestrator, tool, approver, approved):
    orchestrator = make_orchestrator()
    start(orchestrator)
    assert orchestrator.approve("run", approver=approver, approved=approved).state == "blocked"
    tool.assert_not_called()


def test_level_two_allowlist_respects_protected_branches(make_orchestrator, tool):
    policy = Policy(AutonomyLevel.LIMITED, auto_writes=frozenset({WRITE.name}))
    orchestrator = make_orchestrator({"agent": policy})
    assert start(orchestrator).state == "completed"
    protected = Action.from_dict({**WRITE.to_dict(), "target": "main"})
    assert start(orchestrator, protected, run_id="protected").state == "waiting_approval"
    tool.assert_called_once()


@pytest.mark.parametrize("level", AutonomyLevel)
def test_hard_deny_cannot_be_approved(level, tool):
    action = Action("git.merge", ActionKind.WRITE)
    saver = InMemorySaver()
    orchestrator = Orchestrator(
        {"agent": Policy(level)}, {action.name: tool}, lambda: nullcontext(saver)
    )
    assert start(orchestrator, action).state == "blocked"
    with pytest.raises(ValueError, match="not waiting"):
        orchestrator.approve("run", approver="reviewer")
    tool.assert_not_called()


def test_miswired_graph_cannot_bypass_approval(tool):
    policies = {"agent": Policy(AutonomyLevel.PROPOSE)}
    graph = StateGraph(RunState)
    graph.add_node("policy_check", make_policy_check(policies))
    graph.add_node("execute", make_executor(policies, {WRITE.name: tool}))
    graph.add_edge(START, "policy_check")
    graph.add_edge("policy_check", "execute")
    graph.add_edge("execute", END)
    with pytest.raises(ApprovalRequired):
        graph.compile().invoke({"agent": "agent", "pending": WRITE.to_dict()})
    tool.assert_not_called()


def test_restart_preserves_interrupt_and_duplicate_calls_do_not_repeat_write(
    make_orchestrator, tool
):
    waiting = start(make_orchestrator())
    restarted = make_orchestrator()
    assert restarted.resume("run") == waiting
    completed = restarted.approve("run", approver="reviewer")
    assert completed.state == "completed"
    with pytest.raises(ValueError, match="not waiting"):
        restarted.approve("run", approver="reviewer")
    assert restarted.resume("run") == make_orchestrator().resume("run") == completed
    tool.assert_called_once()


def test_run_id_cannot_be_reused(make_orchestrator, tool):
    waiting = start(make_orchestrator())
    with pytest.raises(ValueError, match="already exists"):
        start(make_orchestrator())
    assert make_orchestrator().status("run") == waiting
    tool.assert_not_called()


def test_agents_use_their_own_policies(make_orchestrator, tool):
    orchestrator = make_orchestrator(
        {
            "limited": Policy(AutonomyLevel.LIMITED, auto_writes=frozenset({WRITE.name})),
            "propose": Policy(AutonomyLevel.PROPOSE),
        }
    )
    assert start(orchestrator, agent="limited").state == "completed"
    assert start(orchestrator, run_id="other", agent="propose").state == "waiting_approval"
    tool.assert_called_once()


def test_audit_and_executor_provenance(make_orchestrator, tool):
    provenance = {
        "run_id": "run",
        "agent": "agent",
        "task": "task",
        "requester": "requester",
        "trace_id": "trace",
    }

    def execute(action, *, idempotency_key):
        assert execution_context.get() == provenance
        return {"receipt": "saved"}

    tool.side_effect = execute
    orchestrator = make_orchestrator()
    action = Action.from_dict({**WRITE.to_dict(), "params": {"patch": "private-patch-content"}})
    start(orchestrator, action)
    completed = orchestrator.approve("run", approver=" reviewer ", comment="private-review-content")
    assert [entry["event"] for entry in completed.audit] == [
        "policy_check",
        "approval_decision",
        "executed",
    ]
    for entry in completed.audit:
        assert provenance.items() <= entry.items()
        assert entry["fingerprint"] == action.fingerprint()
        assert entry["verdict"] == "needs_approval"
    assert completed.audit[1]["approver"] == completed.audit[2]["approver"] == "reviewer"
    assert "private-" not in repr((completed.audit, completed.results))


def test_concurrent_approvals_execute_once(make_orchestrator, tool):
    start(make_orchestrator())

    def approve():
        try:
            return make_orchestrator().approve("run", approver="reviewer").state
        except ValueError as exc:
            assert "not waiting" in str(exc)
            return "already decided"

    with ThreadPoolExecutor(max_workers=2) as pool:
        calls = [pool.submit(approve) for _ in range(2)]
        assert {call.result() for call in calls} == {"completed", "already decided"}
    tool.assert_called_once()


def test_restart_after_approved_executor_fails_preserves_decision(make_orchestrator, tool):
    tool.side_effect = [RuntimeError("simulated crash"), {"receipt": "saved"}]
    orchestrator = make_orchestrator()
    start(orchestrator)
    with pytest.raises(RuntimeError, match="simulated crash"):
        orchestrator.approve("run", approver="reviewer")

    restarted = make_orchestrator()
    with pytest.raises(RuntimeError, match="call resume"):
        restarted.status("run")
    completed = restarted.resume("run")
    assert completed.state == "completed"
    assert [entry["event"] for entry in completed.audit] == [
        "policy_check",
        "approval_decision",
        "executed",
    ]
    assert tool.call_count == 2
    assert all(
        call.kwargs == {"idempotency_key": WRITE.fingerprint()} for call in tool.call_args_list
    )
