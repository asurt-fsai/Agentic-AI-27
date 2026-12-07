import time
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

# holds named values such as obj.content
from fsai_agents.core.tools.agent_runner import AgentTimeoutError, StepLimitError, run_agent
from fsai_agents.core.tools.registry import ToolRegistry


class FakeModel:
    """Plays back a fixed list of replies, one per call, like a scripted model."""

    def __init__(self, replies):
        self.replies = list(replies)

    def invoke(self, messages):
        return self.replies.pop(0)


def reply(content="", tool_calls=None):
    return SimpleNamespace(content=content, tool_calls=tool_calls or [])


def test_returns_answer_when_model_makes_no_tool_call():
    model = FakeModel([reply("hello")])
    registry = ToolRegistry(allowed=[])
    assert run_agent(model, registry, "say hello") == "hello"


def test_run_allowed_tool_then_answers():
    calls = []

    def add(a, b):
        calls.append((a, b))
        return a + b

    registry = ToolRegistry(allowed=["add"])
    registry.register("add", add)
    model = FakeModel(
        [
            reply(tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"}]),
            reply("the answer is 5"),
        ]
    )
    assert run_agent(model, registry, "add 2 and 3") == "the answer is 5"
    assert calls == [(2, 3)]


def test_refused_tool_does_not_run():
    calls = []

    def add(a, b):
        calls.append((a, b))
        return a + b

    registry = ToolRegistry(allowed=[])
    registry.register("add", add)
    model = FakeModel(
        [
            reply(tool_calls=[{"name": "add", "args": {"a": 2, "b": 3}, "id": "call_1"}]),
            reply("I could not use that tool"),
        ]
    )
    assert run_agent(model, registry, "add 2 and 3") == "I could not use that tool"
    assert calls == []


def test_stops_at_step_limit():
    model = FakeModel(
        [
            reply(tool_calls=[{"name": "add", "args": {"a": 1, "b": 1}, "id": f"call_{i}"}])
            for i in range(10)
        ]
    )
    registry = ToolRegistry(allowed=["add"])
    registry.register("add", lambda a, b: a + b)
    with pytest.raises(StepLimitError):
        run_agent(model, registry, "loop forever", max_steps=3)
    assert len(model.replies) == 7


def test_stops_at_timeout():
    def slow(a, b):
        time.sleep(0.2)
        return a + b

    model = FakeModel(
        [
            reply(tool_calls=[{"name": "slow", "args": {"a": 1, "b": 1}, "id": f"call_{i}"}])
            for i in range(10)
        ]
    )
    registry = ToolRegistry(allowed=["slow"])
    registry.register("slow", slow)
    with pytest.raises(AgentTimeoutError):
        run_agent(model, registry, "be slow", timeout_s=0.1)


class RecordingTracer:
    """Remembers the name of every span the runner opens."""

    def __init__(self):
        self.names = []

    @contextmanager
    def span(self, name, as_type, input=None):
        self.names.append(name)
        yield SimpleNamespace(update=lambda **kwargs: None)


def test_every_step_is_traced():
    registry = ToolRegistry(allowed=["add"])
    registry.register("add", lambda a, b: a + b)
    model = FakeModel(
        [
            reply(tool_calls=[{"name": "add", "args": {"a": 1, "b": 2}, "id": "call_1"}]),
            reply("done"),
        ]
    )
    tracer = RecordingTracer()
    run_agent(model, registry, "add", tracer=tracer)
    assert tracer.names == ["agent-run", "model-call", "tool:add", "model-call"]
