"""Evidence and classification for a completed simulation run."""

from pathlib import Path

from fsai_agents.evaluation.sim_case import load_run
from fsai_agents.modules.simulation_testing.classifier import SimulationRunRecord, classify_failure


def report_run(folder: Path) -> dict:
    evidence = SimulationRunRecord.from_load_run(load_run(folder))
    return classify_failure(evidence).to_dict()
