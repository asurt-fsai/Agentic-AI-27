from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BaselineEntry:
    """Canonical baseline configuration and fixed seed for one simulation scenario."""

    scenario_id: str
    suite: str
    fixed_seed: int
    driver: str
    runner_class: str
    baseline_run_id: str
    commit_sha: str
    image_digest: str
    storage_uri: str
    max_trajectory_deviation_m: float
    max_timing_delta_s: float

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BaselineEntry:
        seed = int(raw["fixed_seed"])
        if seed < 0:
            raise ValueError(f"fixed_seed must be non-negative, got {seed}")
        return cls(
            scenario_id=str(raw["scenario_id"]),
            suite=str(raw["suite"]),
            fixed_seed=seed,
            driver=str(raw["driver"]),
            runner_class=str(raw["runner_class"]),
            baseline_run_id=str(raw["baseline_run_id"]),
            commit_sha=str(raw["commit_sha"]),
            image_digest=str(raw["image_digest"]),
            storage_uri=str(raw["storage_uri"]),
            max_trajectory_deviation_m=float(raw["max_trajectory_deviation_m"]),
            max_timing_delta_s=float(raw["max_timing_delta_s"]),
        )


class BaselinePolicy:
    """Lookup and comparability validator for T023 simulation baselines."""

    def __init__(self, entries: list[BaselineEntry]) -> None:
        self._by_scenario: dict[str, BaselineEntry] = {}
        for entry in entries:
            if entry.scenario_id in self._by_scenario:
                raise ValueError(f"duplicate baseline scenario_id: {entry.scenario_id!r}")
            self._by_scenario[entry.scenario_id] = entry

    @classmethod
    def from_json(cls, path: Path) -> BaselinePolicy:
        payload = json.loads(path.read_text(encoding="utf-8"))
        entries = [BaselineEntry.from_dict(item) for item in payload.get("baselines", [])]
        return cls(entries)

    def get(self, scenario_id: str) -> BaselineEntry | None:
        return self._by_scenario.get(scenario_id)

    def list_scenarios(self) -> list[str]:
        return sorted(self._by_scenario)

    def validate_run_against_baseline(
        self,
        scenario_id: str,
        *,
        seed: int | None = None,
        driver: str = "",
        runner_class: str = "",
    ) -> list[str]:
        """Return comparability errors if a run cannot be compared directly to its baseline."""
        entry = self.get(scenario_id)
        if entry is None:
            return [f"unknown scenario_id {scenario_id!r}: no canonical baseline defined"]

        problems: list[str] = []
        if seed is None:
            problems.append(
                f"run is missing seed (baseline {entry.baseline_run_id} requires "
                f"fixed_seed={entry.fixed_seed})"
            )
        elif seed != entry.fixed_seed:
            problems.append(
                f"seed mismatch for {scenario_id!r}: got {seed}, expected {entry.fixed_seed}"
            )
        if driver and driver != entry.driver:
            problems.append(
                f"driver mismatch for {scenario_id!r}: got {driver!r}, expected {entry.driver!r}"
            )
        if runner_class and runner_class != entry.runner_class:
            problems.append(
                f"runner_class mismatch for {scenario_id!r}: "
                f"got {runner_class!r}, expected {entry.runner_class!r}"
            )
        return problems
