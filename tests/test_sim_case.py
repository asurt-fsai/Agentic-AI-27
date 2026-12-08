import json

from fsai_agents.evaluation.sim_case import (
    OUTCOMES,
    assign_held_out,
    load_run,
    make_case,
    mark_held_out,
    score,
    split_cases,
    validate_case,
    write_case,
)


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


def test_make_case_builds_a_valid_case(tmp_path):
    run_folder = tmp_path / "run1"
    make_run(run_folder)

    case = make_case(
        run_folder,
        case_id="case-001",
        outcome="clean_pass",
        labels=("clean_pass", "clean_pass"),
        source_note="README says complete and verified",
    )
    assert case["source_run"] == "run1"
    assert case["held_out"] is False
    assert validate_case(case) == []


def test_write_case_saves_a_json_file(tmp_path):
    case = good_case()

    path = write_case(case, tmp_path)

    assert path.name == "case-001.json"
    assert json.loads(path.read_text()) == case


def test_score_counts_correct_answers():
    cases = [
        {"case_id": "a", "outcome": "clean_pass"},
        {"case_id": "b", "outcome": "real_regression"},
    ]
    answers = {"a": "clean_pass", "b": "known_flaky"}

    result = score(cases, answers)

    assert result["correct"] == 1
    assert result["total"] == 2
    assert result["by_outcome"]["real_regression"] == {"correct": 0, "total": 1}


def test_agent_that_always_says_clean_pass_fails_on_a_mixed_set():
    cases = [
        {"case_id": "a", "outcome": "clean_pass"},
        {"case_id": "b", "outcome": "real_regression"},
        {"case_id": "c", "outcome": "scenario_error"},
        {"case_id": "d", "outcome": "known_flaky"},
    ]
    answers = {case["case_id"]: "clean_pass" for case in cases}

    result = score(cases, answers)

    assert result["correct"] == 1


def test_mark_held_out_sets_the_flag_on_the_chosen_cases():
    cases = make_cases()

    mark_held_out(cases)

    assert sum(1 for case in cases if case["held_out"]) == 10


def test_split_cases_separates_development_from_held_out():
    cases = [
        {"case_id": "a", "outcome": "clean_pass", "held_out": False},
        {"case_id": "b", "outcome": "clean_pass", "held_out": True},
    ]

    development, held_out = split_cases(cases)

    assert [case["case_id"] for case in development] == ["a"]
    assert [case["case_id"] for case in held_out] == ["b"]


def test_make_case_keeps_the_run_summary(tmp_path):
    run_folder = tmp_path / "run1"
    make_run(run_folder)

    case = make_case(run_folder, "case-1", "clearn_pass", ("clean_pass", None), "note")

    assert case["run"] == load_run(run_folder)


def test_make_case_uses_the_run_summary_it_is_given(tmp_path):
    run = {"run_id": "r", "state": "complete", "error": None, "driver": ""}

    case = make_case(
        tmp_path / "run1", "case-1", "clean_pass", ("clean_pass", None), "note", run=run
    )

    assert case["run"] == run
