from __future__ import annotations

from typing import Any

from fsai_agents.core.memory.flaky_registry import FlakyRegistryStore
from fsai_agents.core.tools.registry import ToolRegistry

READ_ONLY_FLAKY_TOOLS = ("is_test_known_flaky",)


def is_test_known_flaky(test_id: str, registry: FlakyRegistryStore) -> dict[str, Any]:
    """Read-only advisory lookup for whether a simulation or CI test is known to be flaky."""
    assessment = registry.assess(test_id)
    return assessment.to_dict()


def register_flaky_tools(
    tool_registry: ToolRegistry,
    flaky_store: FlakyRegistryStore,
) -> ToolRegistry:
    """Register the read-only flaky-test query tool onto a ToolRegistry."""
    tool_registry.register(
        "is_test_known_flaky",
        lambda test_id: is_test_known_flaky(test_id=test_id, registry=flaky_store),
    )
    return tool_registry
