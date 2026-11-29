import os
from contextlib import contextmanager

from langgraph.checkpoint.postgres import PostgresSaver

"""Yield a Postgres checkpointer (tables are created on first use).
Usage:
    with get_checkpointer() as cp:
        graph = builder.compile(checkpointer=cp)
        graph.invoke(inputs, {"configurable": {"thread_id": run_id}})
"""


@contextmanager
def get_checkpointer():
    with PostgresSaver.from_conn_string(os.environ["DATABASE_URL"]) as cp:
        cp.setup()  # idempotent: creates the checkpoint tables if missing
        yield cp
