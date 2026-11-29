from langfuse import get_client

from fsai_agents.core.llm.models import get_model
from fsai_agents.core.observability.tracing import LangfuseTracer
from fsai_agents.core.tools.agent_runner import run_agent
from fsai_agents.core.tools.registry import ToolRegistry


def add_numbers(a: int, b: int) -> int:
    """Add two whole numbers and return the sum."""
    return a + b


registry = ToolRegistry(allowed=["add_numbers"])
registry.register("add_numbers", add_numbers)

model = get_model("api").bind_tools([add_numbers])

answer = run_agent(model, registry, "What is 17 plus 25? Use the tool.", tracer=LangfuseTracer())
print(answer)
get_client().flush()
