import json
from pathlib import Path

from fsai_agents.evaluation.regression import has_dropped
from fsai_agents.evaluation.sim_case import score, split_cases
from fsai_agents.modules.simulation_testing.classifier import (
    SimulationRunRecord,
    classify_failure,
)


def classify_cases(cases):
    answers = {}
    for case in cases:
        record = SimulationRunRecord.from_load_run(case["run"])
        answers[case["case_id"]] = classify_failure(record).outcome
    return answers


def accuracy(result):
    if result["total"] == 0:
        return 0.0
    return result["correct"] / result["total"]


def run_eval(cases_folder, baseline_path, tolerance=0.0):
    paths = sorted(Path(cases_folder).glob("*.json"))
    cases = [json.loads(path.read_text()) for path in paths]
    development, _ = split_cases(cases)
    result = score(development, classify_cases(development))
    current = accuracy(result)
    baseline = json.loads(Path(baseline_path).read_text())["accuracy"]
    return current, baseline, has_dropped(current, baseline, tolerance)
