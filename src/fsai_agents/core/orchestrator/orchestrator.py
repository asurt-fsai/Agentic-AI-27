from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from threading import Lock
from weakref import WeakValueDictionary

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, StateSnapshot
from psycopg import Connection

from fsai_agents.core.policy.autonomy import Action, Policy

from .checkpoint import get_checkpointer
from .gate import (
    Executors,
    RunState,
    _json_copy,
    approval_gate,
    blocked,
    make_executor,
    make_policy_check,
    route_after_check,
    route_after_gate,
)

_run_locks = WeakValueDictionary()
_run_locks_guard = Lock()


@contextmanager
def _lock_run(checkpointer, run_id: str):
    # Keep the snapshot check and subsequent mutation together across processes.
    if isinstance(checkpointer, PostgresSaver) and isinstance(checkpointer.conn, Connection):
        digest = sha256(f"fsai-orchestrator:{run_id}".encode()).digest()
        key = int.from_bytes(digest[:8], "big", signed=True)
        with checkpointer.conn.cursor() as cursor:
            cursor.execute("SELECT pg_advisory_lock(%s)", (key,))
            try:
                yield
            finally:
                if not checkpointer.conn.closed:
                    cursor.execute("SELECT pg_advisory_unlock(%s)", (key,))
        return

    with _run_locks_guard:
        lock = _run_locks.setdefault(run_id, Lock())
    with lock:
        yield


def build_graph(
    policies: Mapping[str, Policy],
    executors: Executors,
    checkpointer,
    prepare: Callable[[], Action] | None = None,
):
    graph = StateGraph(RunState)
    graph.add_node("policy_check", make_policy_check(policies))
    graph.add_node("approval_gate", approval_gate)
    graph.add_node("execute", make_executor(policies, executors))
    graph.add_node("blocked", blocked)
    if prepare is None:
        graph.add_edge(START, "policy_check")
    else:
        graph.add_node("prepare", lambda _: {"pending": _json_copy(prepare().to_dict())})
        graph.add_edge(START, "prepare")
        graph.add_edge("prepare", "policy_check")
    graph.add_conditional_edges(
        "policy_check", route_after_check, ["execute", "approval_gate", "blocked"]
    )
    graph.add_conditional_edges("approval_gate", route_after_gate, ["execute", "blocked"])
    graph.add_edge("execute", END)
    graph.add_edge("blocked", END)
    return graph.compile(checkpointer=checkpointer)


@dataclass
class RunStatus:
    run_id: str
    state: str
    pending_action: dict | None
    results: list[dict]
    audit: list[dict]


def _waiting(snapshot: StateSnapshot) -> bool:
    return any(task.interrupts for task in snapshot.tasks)


def _status(run_id: str, snapshot: StateSnapshot) -> RunStatus:
    if snapshot.created_at is None:
        raise KeyError(run_id)
    values = snapshot.values
    waiting = _waiting(snapshot)
    outcome = "waiting_approval" if waiting else values.get("outcome")
    if outcome not in ("waiting_approval", "completed", "blocked"):
        raise RuntimeError(f"run {run_id} has unfinished work; call resume")
    return RunStatus(
        run_id=run_id,
        state=outcome,
        pending_action=values["pending"] if waiting else None,
        results=values.get("results", []),
        audit=values.get("audit", []),
    )


class Orchestrator:
    def __init__(
        self,
        policies: Mapping[str, Policy],
        executors: Executors,
        checkpointer_factory=get_checkpointer,
    ):
        self._policies = dict(policies)
        self._executors = dict(executors)
        self._checkpointer_factory = checkpointer_factory

    @contextmanager
    def _open_run(self, run_id: str, prepare: Callable[[], Action] | None = None):
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        with self._checkpointer_factory() as cp, _lock_run(cp, run_id):
            yield build_graph(self._policies, self._executors, cp, prepare), config

    def start(
        self,
        *,
        run_id: str,
        agent: str,
        task: str,
        requester: str,
        action: Action,
        trace_id: str = "",
    ) -> RunStatus:
        inputs: RunState = _json_copy(
            {
                "run_id": run_id,
                "agent": agent,
                "task": task,
                "requester": requester,
                "trace_id": trace_id,
                "pending": action.to_dict(),
            }
        )
        with self._open_run(run_id) as (graph, config):
            if graph.get_state(config).created_at is not None:
                raise ValueError(f"run {run_id} already exists")
            graph.invoke(inputs, config, durability="sync")
            return _status(run_id, graph.get_state(config))

    def run_workflow(
        self,
        *,
        run_id: str,
        agent: str,
        task: str,
        requester: str,
        prepare: Callable[[], Action],
        trace_id: str = "",
    ) -> RunStatus:
        """Prepare a policy-checked action and resume the same run on redelivery.

        Preparation can read external evidence and draft an action. The caller
        supplies the same preparation on replay if its checkpoint is incomplete.
        Only the resulting action is persisted, so raw evidence can stay transient.
        """
        with self._open_run(run_id, prepare) as (graph, config):
            snapshot = graph.get_state(config)
            if snapshot.created_at is None:
                inputs = RunState(
                    run_id=run_id, agent=agent, task=task, requester=requester, trace_id=trace_id
                )
                graph.invoke(inputs, config, durability="sync")
                snapshot = graph.get_state(config)
            elif snapshot.next and not _waiting(snapshot):
                graph.invoke(None, config, durability="sync")
                snapshot = graph.get_state(config)
            return _status(run_id, snapshot)

    def status(self, run_id: str) -> RunStatus:
        with self._open_run(run_id) as (graph, config):
            return _status(run_id, graph.get_state(config))

    def approve(
        self, run_id: str, *, approver: str, approved: bool = True, comment: str = ""
    ) -> RunStatus:
        decision = _json_copy({"approved": approved, "approver": approver, "comment": comment})
        with self._open_run(run_id) as (graph, config):
            if not _waiting(graph.get_state(config)):
                raise ValueError(f"run {run_id} is not waiting for approval")
            graph.invoke(Command(resume=decision), config, durability="sync")
            return _status(run_id, graph.get_state(config))

    def resume(self, run_id: str) -> RunStatus:
        with self._open_run(run_id) as (graph, config):
            snapshot = graph.get_state(config)
            if snapshot.next and not _waiting(snapshot):
                graph.invoke(None, config, durability="sync")
                snapshot = graph.get_state(config)
            return _status(run_id, snapshot)
