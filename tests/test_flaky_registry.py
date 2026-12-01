import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.core.memory.flaky_registry import (  # noqa: E402
    FlakyPolicyConfig,
    LocalFlakyRegistry,
    PostgresFlakyRegistry,
    TestRunRecord,
    effective_run_passed,
)
from fsai_agents.core.tools.registry import ToolRegistry  # noqa: E402
from fsai_agents.modules.simulation_testing.tools.flaky import (  # noqa: E402
    is_test_known_flaky,
    register_flaky_tools,
)


class TestFlakyRegistry(unittest.TestCase):
    def test_identifies_flaky_test_and_preserves_advisory_only_invariant(self) -> None:
        reg = LocalFlakyRegistry(config=FlakyPolicyConfig(min_runs_for_classification=5))
        outcomes = [True, True, False, True, False, True]
        for idx, passed in enumerate(outcomes):
            reg.record_run(
                TestRunRecord(
                    run_id=f"r-{idx}",
                    test_id="sim/skidpad_smoke",
                    passed=passed,
                    recorded_at=f"2026-12-01T00:0{idx}:00+00:00",
                )
            )

        assessment = reg.assess("sim/skidpad_smoke")
        self.assertTrue(assessment.is_known_flaky)
        self.assertTrue(assessment.advisory_only)
        self.assertTrue(assessment.never_overrides_fail)
        self.assertEqual(assessment.total_runs, 6)
        self.assertEqual(assessment.recommended_reruns, 2)
        self.assertFalse(effective_run_passed(False, assessment))
        self.assertTrue(effective_run_passed(True, assessment))
        reg.close()

    def test_consistent_failures_are_not_marked_flaky(self) -> None:
        reg = LocalFlakyRegistry(config=FlakyPolicyConfig(min_runs_for_classification=5))
        for idx in range(6):
            reg.record_run(
                TestRunRecord(
                    run_id=f"fail-{idx}",
                    test_id="sim/broken_controller",
                    passed=False,
                    recorded_at=f"2026-12-01T00:0{idx}:00+00:00",
                )
            )

        assessment = reg.assess("sim/broken_controller")
        self.assertFalse(assessment.is_known_flaky)
        self.assertEqual(assessment.recommended_reruns, 0)
        reg.close()

    def test_detects_test_getting_flakier_and_quarantines_reruns(self) -> None:
        cfg = FlakyPolicyConfig(
            min_runs_for_classification=5,
            recent_window=5,
            getting_flakier_drop_threshold=0.15,
            quarantine_pass_rate_threshold=0.60,
        )
        reg = LocalFlakyRegistry(config=cfg)
        # Prior 5 runs: 100% pass; recent 5 runs: 20% pass -> drop of 0.80
        history = [True, True, True, True, True, False, False, True, False, False]
        for idx, passed in enumerate(history):
            reg.record_run(
                TestRunRecord(
                    run_id=f"drift-{idx}",
                    test_id="sim/lidar_timing",
                    passed=passed,
                    recorded_at=f"2026-12-01T00:{idx:02d}:00+00:00",
                )
            )

        assessment = reg.assess("sim/lidar_timing")
        self.assertTrue(assessment.is_known_flaky)
        self.assertTrue(assessment.getting_flakier)
        self.assertAlmostEqual(assessment.recent_pass_rate, 0.2)
        self.assertAlmostEqual(assessment.previous_pass_rate or 0.0, 1.0)
        self.assertEqual(assessment.recommended_reruns, 0)
        reg.close()

    def test_query_tool_works_via_tool_registry(self) -> None:
        reg = LocalFlakyRegistry(config=FlakyPolicyConfig(min_runs_for_classification=4))
        for idx, passed in enumerate([True, False, True, True]):
            reg.record_run(
                TestRunRecord(
                    run_id=f"tool-{idx}",
                    test_id="sim/autocross_cones",
                    passed=passed,
                    recorded_at=f"2026-12-01T01:0{idx}:00+00:00",
                )
            )

        direct = is_test_known_flaky("sim/autocross_cones", reg)
        tool_box = register_flaky_tools(ToolRegistry(allowed=["is_test_known_flaky"]), reg)
        via_registry = tool_box.call("is_test_known_flaky", {"test_id": "sim/autocross_cones"})

        self.assertEqual(direct, via_registry)
        self.assertTrue(via_registry["is_known_flaky"])
        self.assertTrue(via_registry["advisory_only"])
        reg.close()

    @unittest.skipIf("DATABASE_URL" not in os.environ, "needs the deploy/ Postgres")
    def test_postgres_flaky_registry_round_trip(self) -> None:
        reg = PostgresFlakyRegistry(os.environ["DATABASE_URL"])
        reg.setup()
        record = TestRunRecord(run_id="pg-test-1", test_id="sim/pg_smoke", passed=True)
        assessment = reg.record_run(record)
        self.assertGreaterEqual(assessment.total_runs, 1)


if __name__ == "__main__":
    unittest.main()
