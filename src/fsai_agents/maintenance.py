"""On-demand entry point for supervised, read-only engineering workflows."""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from functools import partial
from getpass import getuser
from pathlib import Path
from uuid import uuid4

from langgraph.checkpoint.memory import InMemorySaver

from fsai_agents.core.memory.store import JsonlChunkStore
from fsai_agents.core.orchestrator import Orchestrator
from fsai_agents.core.policy.autonomy import Action, ActionKind, AutonomyLevel, Policy
from fsai_agents.modules.rag_chatbot.graph import search_knowledge
from fsai_agents.modules.rag_chatbot.retrieval import HybridRetriever
from fsai_agents.modules.simulation_testing.graph import report_run


def _classify_run(action: Action, *, idempotency_key: str) -> dict:
    return report_run(Path(action.target))


def _retrieve_knowledge(action: Action, *, idempotency_key: str) -> dict:
    retriever = HybridRetriever(JsonlChunkStore(Path(action.target)))
    return search_knowledge(retriever, action.params["query"], action.params["namespace"])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    simulation = commands.add_parser("simulation-report")
    simulation.add_argument("folder", type=Path)
    knowledge = commands.add_parser("knowledge-search")
    knowledge.add_argument("index", type=Path)
    knowledge.add_argument("query")
    knowledge.add_argument("--namespace")
    args = parser.parse_args(argv)

    if args.command == "simulation-report":
        action = Action("simulation.classify", ActionKind.READ, str(args.folder.resolve()))
    else:
        action = Action(
            "knowledge.retrieve",
            ActionKind.READ,
            str(args.index.resolve()),
            {"query": args.query, "namespace": args.namespace},
        )
    executors = {"simulation.classify": _classify_run, "knowledge.retrieve": _retrieve_knowledge}
    policies = {name: Policy(AutonomyLevel.READ_ONLY) for name in executors}
    supervisor = Orchestrator(
        policies, executors, checkpointer_factory=partial(nullcontext, InMemorySaver())
    )
    try:
        status = supervisor.start(
            run_id=f"maintenance:{uuid4()}",
            agent=action.name,
            task=args.command,
            requester=getuser(),
            action=action,
        )
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(2, f"{args.command}: {exc}\n")
    print(json.dumps(status.results[0]["result"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
