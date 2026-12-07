import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory.flaky_registry import (  # noqa: E402
    FlakyPolicyConfig,
    LocalFlakyRegistry,
    TestRunRecord,
)
from fsai_agents.modules.simulation_testing.baseline_policy import BaselinePolicy  # noqa: E402
from fsai_agents.modules.simulation_testing.classifier import (  # noqa: E402
    SimulationRunRecord,
    classify_failure,
)


class TestFailureClassifier(unittest.TestCase):
    def setUp(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.policy = BaselinePolicy.from_json(repo_root / "configs" / "sim_baselines.json")
        cfg = FlakyPolicyConfig(min_runs_for_classification=5)
        self.registry = LocalFlakyRegistry(config=cfg)
        for idx, passed in enumerate([True, False, True, True, False]):
            self.registry.record_run(
                TestRunRecord(
                    run_id=f"hist-{idx}",
                    test_id="sim/skidpad_flaky",
                    passed=passed,
                    recorded_at=f"2026-12-01T00:0{idx}:00+00:00",
                )
            )

    def tearDown(self) -> None:
        self.registry.close()

    def test_clean_pass_with_complete_evidence(self) -> None:
        run = SimulationRunRecord.from_load_run(
            {"run_id": "r1", "state": "complete", "error": None, "driver": "reference"},
            scenario_id="skidpad",
            seed=2027,
            runner_class="carla_headless",
            trajectory_deviation_m=0.10,
            timing_delta_s=0.05,
        )
        result = classify_failure(run, flaky_registry=self.registry, baseline_policy=self.policy)
        self.assertEqual(result.outcome, "clean_pass")
        self.assertEqual(result.confidence, "high")

    def test_infrastructure_failure_detection(self) -> None:
        run = SimulationRunRecord(
            run_id="r2",
            state="failed",
            error="The scenario worker exited early with OOM",
            exit_code=137,
        )
        result = classify_failure(run, flaky_registry=self.registry)
        self.assertEqual(result.outcome, "infrastructure_failure")
        self.assertEqual(result.confidence, "high")

    def test_scenario_error_detection(self) -> None:
        run = SimulationRunRecord(
            run_id="r3",
            state="failed",
            error="Scenic parse error at line 14: invalid scenario geometry",
        )
        result = classify_failure(run)
        self.assertEqual(result.outcome, "scenario_error")
        self.assertEqual(result.confidence, "high")

    def test_known_flaky_never_masks_confirmed_baseline_regression(self) -> None:
        # Even though sim/skidpad_flaky is known flaky, exceeding baseline deviation
        # must still be classified as real_regression.
        run = SimulationRunRecord(
            run_id="r4",
            state="failed",
            test_id="sim/skidpad_flaky",
            scenario_id="skidpad",
            driver="reference",
            runner_class="carla_headless",
            seed=2027,
            trajectory_deviation_m=1.25,
            error="cone collision after lap 1",
        )
        result = classify_failure(run, flaky_registry=self.registry, baseline_policy=self.policy)
        self.assertEqual(result.outcome, "real_regression")
        self.assertEqual(result.confidence, "high")
        self.assertTrue(result.advisory_flaky)

    def test_known_flaky_without_regression_returns_known_flaky(self) -> None:
        run = SimulationRunRecord(
            run_id="r5",
            state="failed",
            test_id="sim/skidpad_flaky",
            error="intermittent perception frame lag",
        )
        result = classify_failure(run, flaky_registry=self.registry)
        self.assertEqual(result.outcome, "known_flaky")
        self.assertEqual(result.confidence, "medium")
        self.assertTrue(result.advisory_flaky)
        self.assertEqual(result.recommended_reruns, 2)

    def test_unknown_when_evidence_incomplete(self) -> None:
        run = SimulationRunRecord(
            run_id="r6",
            state="failed",
            evidence_complete=False,
        )
        result = classify_failure(run)
        self.assertEqual(result.outcome, "unknown")
        self.assertEqual(result.confidence, "low")


if __name__ == "__main__":
    unittest.main()
