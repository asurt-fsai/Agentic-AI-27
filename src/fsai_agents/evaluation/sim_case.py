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
