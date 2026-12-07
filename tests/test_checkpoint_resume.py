import os
import uuid
from typing import TypedDict

import pytest
from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from fsai_agents.core.orchestrator.checkpoint import get_checkpointer

load_dotenv()

pytestmark = pytest.mark.skipif(
    "DATABASE_URL" not in os.environ, reason="needs the deploy/ Postgres"
)


class State(TypedDict):
    steps: list[str]


def build(checkpointer, calls, fail):
    def a(state):
        calls["a"] += 1
        return {"steps": state["steps"] + ["a"]}

    def b(state):
        calls["b"] += 1
        if fail["b"]:
            raise RuntimeError("simulated crash")
        return {"steps": state["steps"] + ["b"]}

    def c(state):
        calls["c"] += 1
        return {"steps": state["steps"] + ["c"]}

    g = StateGraph(State)
    g.add_node("a", a)
    g.add_node("b", b)
    g.add_node("c", c)
    g.add_edge(START, "a")
    g.add_edge("a", "b")
    g.add_edge("b", "c")
    g.add_edge("c", END)
    return g.compile(checkpointer=checkpointer)


def test_run_resumes_from_last_checkpoint():
    calls = {"a": 0, "b": 0, "c": 0}
    fail = {"b": True}
    thread: RunnableConfig = {"configurable": {"thread_id": f"test-{uuid.uuid4()}"}}

    # first process: dies inside node b, after node a was saved
    with get_checkpointer() as cp:
        graph = build(cp, calls, fail)
        with pytest.raises(RuntimeError):
            graph.invoke({"steps": []}, thread)

    # "restart": new connection, new graph, same thread, no new input
    fail["b"] = False
    with get_checkpointer() as cp:
        graph = build(cp, calls, fail)
        result = graph.invoke(None, thread)

    assert result["steps"] == ["a", "b", "c"]
    assert calls["a"] == 1  # node a was not run again after the restart
    assert calls["b"] == 2  # failed once, then succeeded on resume
