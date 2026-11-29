import time

from langchain_core.messages import HumanMessage, ToolMessage

from fsai_agents.core.observability.tracing import NullTracer
from fsai_agents.core.tools.registry import ToolNotAllowedError


class StepLimitError(Exception):
    """Raised when the agent uses all its allowed steps without finishing."""


class AgentTimeoutError(Exception):
    """Raised when the agent runs longer than its time limit."""


def run_agent(model, registry, task, max_steps=10, timeout_s=120, tracer=None):
    if tracer is None:
        tracer = NullTracer()
    with tracer.span("agent-run", "agent", input=task) as run:
        start = time.monotonic()
        messages = [HumanMessage(content=task)]
        for _ in range(max_steps):
            if time.monotonic() - start > timeout_s:
                raise AgentTimeoutError(f"agent ran longer than {timeout_s} seconds")
            with tracer.span(
                "model-call", "generation", input=str(messages[-1].content)
            ) as generation:
                response = model.invoke(messages)
                generation.update(output=response.content)
            if not response.tool_calls:
                run.update(output=response.content)
                return response.content
            messages.append(response)
            for call in response.tool_calls:
                with tracer.span(f"tool:{call['name']}", "tool", input=call["args"]) as tool_span:
                    try:
                        result = registry.call(call["name"], call["args"])
                    except ToolNotAllowedError as error:
                        result = f"refused: {error}"
                    tool_span.update(output=str(result))
                messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))
        raise StepLimitError(f"agent did not finish within {max_steps} steps")
