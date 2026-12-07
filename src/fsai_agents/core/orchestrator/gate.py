from __future__ import annotations

import json
import operator
from collections.abc import Callable, Mapping
from contextvars import ContextVar
from typing import Annotated, Any, TypedDict

from langgraph.types import interrupt

from fsai_agents.core.policy.autonomy import Action, Policy, Verdict


class PolicyViolation(RuntimeError):
    """The action is denied, unknown, or otherwise not allowed to run."""


class ApprovalRequired(RuntimeError):
    """A write that needs approval reached the executor without one."""


class RunState(TypedDict, total=False):
    run_id: str
    agent: str
    task: str
    requester: str
    trace_id: str
    pending: dict
    verdict: str
    approvals: dict
    outcome: str
    executed: Annotated[list[str], operator.add]
    results: Annotated[list[dict], operator.add]
    audit: Annotated[list[dict], operator.add]


Executors = Mapping[str, Callable[..., Any]]
execution_context: ContextVar[Mapping[str, str | None]] = ContextVar("execution_context")


def _provenance(state: RunState) -> dict[str, str | None]:
    return {key: state.get(key) for key in ("run_id", "agent", "task", "requester", "trace_id")}


def _audit(state: RunState, event: str, action: Action, **details: Any) -> dict:
    return {
        "event": event,
        **_provenance(state),
        "action": action.name,
        "fingerprint": action.fingerprint(),
        **details,
    }


def _is_approved(record: object) -> bool:
    return (
        isinstance(record, dict)
        and record.get("approved") is True
        and isinstance(record.get("approver"), str)
        and bool(record["approver"].strip())
    )


def _json_copy(value: Any) -> Any:
    restored = json.loads(json.dumps(value, allow_nan=False))
    if restored != value:
        raise ValueError("checkpoint values must round-trip through JSON")
    return restored


def make_policy_check(policies: Mapping[str, Policy]):
    def policy_check(state: RunState) -> dict:
        action = Action.from_dict(state["pending"])
        verdict = policies[state["agent"]].evaluate(action)
        return {
            "verdict": verdict.value,
            "audit": [_audit(state, "policy_check", action, verdict=verdict.value)],
        }

    return policy_check


def route_after_check(state: RunState) -> str:
    return {"allow": "execute", "needs_approval": "approval_gate", "deny": "blocked"}[
        state["verdict"]
    ]


def approval_gate(state: RunState) -> dict:
    # This node replays from the start on resume. Keep the pre-interrupt path side-effect free.
    action = Action.from_dict(state["pending"])
    fingerprint = action.fingerprint()
    decision = interrupt(
        {
            "run_id": state["run_id"],
            "agent": state["agent"],
            "fingerprint": fingerprint,
            "action": state["pending"],
        }
    )

    decision = decision if isinstance(decision, dict) else {}
    approver = decision.get("approver")
    approver = approver.strip() if isinstance(approver, str) else ""
    comment = decision.get("comment", "")
    approved = _is_approved(decision)
    record = {
        "approved": approved,
        "approver": approver,
        "comment": comment if isinstance(comment, str) else "",
    }
    return {
        "approvals": {**state.get("approvals", {}), fingerprint: record},
        "audit": [
            _audit(
                state,
                "approval_decision",
                action,
                verdict=Verdict.NEEDS_APPROVAL.value,
                approved=approved,
                approver=approver,
            )
        ],
    }


def route_after_gate(state: RunState) -> str:
    fingerprint = Action.from_dict(state["pending"]).fingerprint()
    return "execute" if _is_approved(state.get("approvals", {}).get(fingerprint)) else "blocked"


def blocked(state: RunState) -> dict:
    action = Action.from_dict(state["pending"])
    return {
        "outcome": "blocked",
        "audit": [_audit(state, "blocked", action, verdict=state.get("verdict"))],
    }


def make_executor(policies: Mapping[str, Policy], executors: Executors):
    def execute(state: RunState) -> dict:
        action = Action.from_dict(_json_copy(state["pending"]))
        fingerprint = action.fingerprint()
        verdict = policies[state["agent"]].evaluate(action)
        if verdict is Verdict.DENY:
            raise PolicyViolation(f"{action.name} is denied")
        if action.name not in executors:
            raise PolicyViolation(f"no executor registered for {action.name}")

        approval = state.get("approvals", {}).get(fingerprint)
        if verdict is Verdict.NEEDS_APPROVAL and not _is_approved(approval):
            raise ApprovalRequired(f"{action.name} needs approval")

        details = {"verdict": verdict.value}
        if verdict is Verdict.NEEDS_APPROVAL:
            details["approver"] = approval["approver"]
        if fingerprint in state.get("executed", []):
            return {
                "outcome": "completed",
                "audit": [_audit(state, "skipped_already_executed", action, **details)],
            }

        audit = _audit(state, "executed", action, **details)
        context_token = execution_context.set(_provenance(state))
        try:
            result = executors[action.name](action, idempotency_key=fingerprint)
        finally:
            execution_context.reset(context_token)
        return {
            "outcome": "completed",
            "executed": [fingerprint],
            "results": [{"action": action.name, "result": _json_copy(result)}],
            "audit": [audit],
        }

    return execute
