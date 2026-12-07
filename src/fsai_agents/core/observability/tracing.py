from contextlib import contextmanager
from types import SimpleNamespace

from dotenv import load_dotenv
from langfuse import get_client


class NullTracer:
    """Does nothing. The default, so tests and offline runs send nothing anywhere."""

    @contextmanager
    def span(self, name, as_type, input=None):
        yield SimpleNamespace(update=lambda **kwargs: None)


class LangfuseTracer:
    """Opens spans in Langfuse. Each span shows up as a step in the trace tree."""

    def __init__(self):
        load_dotenv()

    @contextmanager
    def span(self, name, as_type, input=None):
        with get_client().start_as_current_observation(
            name=name, as_type=as_type, input=input
        ) as observation:
            yield observation
