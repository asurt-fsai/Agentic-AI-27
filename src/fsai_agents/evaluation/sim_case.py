import json


def load_run(folder):
    report = json.loads((folder / "report.json").read_text())
    job = json.loads((folder / "job.json").read_text())
    return {
        "run_id": report["run_id"],
        "state": report["state"],
        "error": report.get("error"),
        "driver": job["driver"],
    }


OUTCOMES = {
    "real_regression",
    "known_flaky",
    "infrastructure_failure",
    "scenario_error",
    "clean_pass",
}

LABELERS = ("labeler_1", "labeler_2")


def validate_case(case):
    problems = []
    if case.get("outcome") not in OUTCOMES:
        problems.append(f"outcome must be one of {sorted(OUTCOMES)}, got {case.get('outcome')!r}")
    labels = case.get("labels", {})
    for labeler in LABELERS:
        if labels.get(labeler) not in OUTCOMES:
            problems.append(f"{labeler} needs a label from {sorted(OUTCOMES)}")
    if labels.get("labeler_1") != labels.get("labeler_2") and not case.get("settlement"):
        problems.append("the two labels disagree, so the case needs a settlement note")
    return problems


def assign_held_out(cases, per_outcomes=2):
    held_out = set()
    for outcome in OUTCOMES:
        ids = sorted(case["case_id"] for case in cases if case["outcome"] == outcome)
        held_out.update(ids[-per_outcomes:])
    return held_out


def make_case(run_folder, case_id, outcome, labels, source_note, settlement=None, run=None):
    case = {
        "case_id": case_id,
        "source_run": run_folder.name,
        "outcome": outcome,
        "labels": dict(zip(LABELERS, labels, strict=True)),
        "source_note": source_note,
        "run": run if run is not None else load_run(run_folder),
        "held_out": False,
    }
    if settlement:
        case["settlement"] = settlement
    return case


def write_case(case, folder):
    path = folder / f"{case['case_id']}.json"
    path.write_text(json.dumps(case, indent=2))
    return path


def score(cases, answers):
    by_outcome = {outcome: {"correct": 0, "total": 0} for outcome in OUTCOMES}
    correct = 0
    for case in cases:
        outcome = case["outcome"]
        by_outcome[outcome]["total"] += 1
        if answers.get(case["case_id"]) == outcome:
            by_outcome[outcome]["correct"] += 1
            correct += 1
    return {"correct": correct, "total": len(cases), "by_outcome": by_outcome}


def mark_held_out(cases):
    chosen = assign_held_out(cases)
    for case in cases:
        case["held_out"] = case["case_id"] in chosen


def split_cases(cases):
    development = [case for case in cases if not case.get("held_out")]
    held_out = [case for case in cases if case.get("held_out")]
    return development, held_out
