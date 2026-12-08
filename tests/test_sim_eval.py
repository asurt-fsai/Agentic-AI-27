import json

from fsai_agents.evaluation.sim_eval import accuracy, classify_cases, run_eval


def fake_case(case_id, state, error):
    run = {"run_id": case_id, "state": state, "error": error, "driver": "d"}
    return {"case_id": case_id, "run": run}


def test_classify_cases_gives_one_outcome_per_case():
    cases = [
        fake_case("a", "complete", None),
        fake_case("b", "failed", "worker timed out"),
        fake_case("c", "failed", "scenic syntac error"),
    ]

    assert classify_cases(cases) == {
        "a": "clean_pass",
        "b": "infrastructure_failure",
        "c": "scenario_error",
    }


def test_accuracy_is_the_share_correct():
    assert accuracy({"correct": 3, "total": 4}) == 0.75


def test_accuracy_with_no_cases_is_zero():
    assert accuracy({"correct": 0, "total": 0}) == 0.0


def write_files(tmp_path, outcome, baseline):
    cases = tmp_path / "cases"
    cases.mkdir()
    case = fake_case("a", "complete", None)
    case["outcome"] = outcome
    (cases / "a.json").write_text(json.dumps(case))
    baseline_file = tmp_path / "baseline.json"
    baseline_file.write_text(json.dumps({"accuracy": baseline}))
    return cases, baseline_file


def test_run_eval_passes_when_the_score_meets_the_baseline(tmp_path):
    cases, baseline_file = write_files(tmp_path, "clean_pass", 1.0)

    current, baseline, dropped = run_eval(cases, baseline_file)

    assert (current, baseline, dropped) == (1.0, 1.0, False)


def test_run_eval_flags_a_drop_below_the_baseline(tmp_path):
    cases, baseline_file = write_files(tmp_path, "real_regression", 1.0)

    current, baseline, dropped = run_eval(cases, baseline_file)

    assert (current, baseline, dropped) == (0.0, 1.0, True)
