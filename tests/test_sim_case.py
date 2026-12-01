import json

from fsai_agents.evaluation.sim_case import OUTCOMES, assign_held_out, load_run, validate_case


def make_run(folder, state="complete", error=None):
    folder.mkdir()
    report = {"run_id": folder.name, "state": state}
    if error:
        report["error"] = error
    (folder / "report.json").write_text(json.dumps(report))
    (folder / "job.json").write_text(json.dumps({"kind": "scenario", "driver": "reference"}))


def test_load_run_reads_report_and_job(tmp_path):
    run_folder = tmp_path / "run1"
    make_run(run_folder)

    run = load_run(run_folder)

    assert run["run_id"] == "run1"
    assert run["state"] == "complete"
    assert run["driver"] == "reference"


def test_failed_run_shows_its_error(tmp_path):
    run_folder = tmp_path / "run2"
    make_run(run_folder, state="failed", error="The scenario worker exited early")

    run = load_run(run_folder)

    assert run["state"] == "failed"
    assert run["error"] == "The scenario worker exited early"


def test_clean_run_has_no_error(tmp_path):
    run_folder = tmp_path / "run3"
    make_run(run_folder)

    run = load_run(run_folder)

    assert run["error"] is None


def good_case():
    return {
        "case_id": "case-001",
        "source_run": "a1b2c3",
        "outcome": "real_regression",
        "labels": {"labeler_1": "real_regression", "labeler_2": "real_regression"},
        "held_out": False,
    }


def test_good_case_has_no_problems():
    assert validate_case(good_case()) == []


def test_unkown_outcome_is_a_problem():
    case = good_case()
    case["outcome"] = "bad luck"

    problems = validate_case(case)

    assert any("outcome" in problem for problem in problems)


def test_missing_second_label_is_a_problem():
    case = good_case()
    del case["labels"]["labeler_2"]

    problems = validate_case(case)

    assert any("labeler_2" in problem for problem in problems)


def test_diagreeing_labels_need_a_settlement():
    case = good_case()
    case["labels"]["labeler_2"] = "known_flaky"

    problems = validate_case(case)

    assert any("settle" in problem for problem in problems)


def test_settled_disagreement_is_fine():
    case = good_case()
    case["labels"]["labeler_2"] = "known_flaky"
    case["settlement"] = "Checked the CI history together: it is a real regression."

    assert validate_case(case) == []


def make_cases():
    cases = []
    for outcome in sorted(OUTCOMES):
        for number in range(6):
            cases.append({"case_id": f"{outcome}-{number}", "outcome": outcome})
    return cases


def test_holds_out_two_cases_of_each_outcome():
    held_out = assign_held_out(make_cases())

    assert len(held_out) == 10
    for outcome in OUTCOMES:
        assert sum(1 for case_id in held_out if case_id.startswith(outcome)) == 2


def test_split_does_not_depend_on_input_order():
    cases = make_cases()

    assert assign_held_out(cases) == assign_held_out(list(reversed(cases)))
