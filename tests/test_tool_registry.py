import pytest

from fsai_agents.core.tools.registry import ToolNotAllowedError, ToolRegistry


def add(a, b):
    return a + b


def test_allowed_tool_runs():
    registry = ToolRegistry(allowed=["add"])
    registry.register("a dd", add)
    assert registry.call("add", {"a": 2, "b": 3}) == 5


def test_tool_not_on_allowlist_is_refused():
    registry = ToolRegistry(allowed=[])
    registry.register("add", add)
    with pytest.raises(ToolNotAllowedError):
        registry.call("add", {"a": 2, "b": 3})


def test_unknown_tool_is_refused():
    registry = ToolRegistry(allowed=["add"])
    with pytest.raises(ToolNotAllowedError):
        registry.call("delete_everything", {})
