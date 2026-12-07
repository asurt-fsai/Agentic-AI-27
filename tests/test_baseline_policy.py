import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.modules.simulation_testing.baseline_policy import BaselinePolicy  # noqa: E402


class TestBaselinePolicy(unittest.TestCase):
    def setUp(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        self.policy = BaselinePolicy.from_json(repo_root / "configs" / "sim_baselines.json")

    def test_loads_canonical_scenarios_with_fixed_seeds(self) -> None:
        scenarios = self.policy.list_scenarios()
        self.assertEqual(
            scenarios,
            ["acceleration", "autocross", "demo_mission", "skidpad", "trackdrive"],
        )
        for scenario_id in scenarios:
            entry = self.policy.get(scenario_id)
            self.assertIsNotNone(entry)
            assert entry is not None
            self.assertGreater(entry.fixed_seed, 0)
            self.assertTrue(entry.storage_uri)

    def test_validates_matching_run_and_flags_mismatches(self) -> None:
        ok_problems = self.policy.validate_run_against_baseline(
            "skidpad",
            seed=2027,
            driver="reference",
            runner_class="carla_headless",
        )
        self.assertEqual(ok_problems, [])

        bad_problems = self.policy.validate_run_against_baseline(
            "skidpad",
            seed=9999,
            driver="experimental",
            runner_class="carla_headless",
        )
        self.assertEqual(len(bad_problems), 2)
        self.assertTrue(any("seed mismatch" in p for p in bad_problems))
        self.assertTrue(any("driver mismatch" in p for p in bad_problems))

    def test_unknown_scenario_is_rejected(self) -> None:
        problems = self.policy.validate_run_against_baseline("unknown_track", seed=1)
        self.assertEqual(len(problems), 1)
        self.assertIn("unknown scenario_id", problems[0])


if __name__ == "__main__":
    unittest.main()
