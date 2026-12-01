from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from fsai_agents.core.memory.flaky_registry import FlakyAssessment, FlakyRegistryStore
from fsai_agents.modules.simulation_testing.baseline_policy import BaselinePolicy

FailureOutcome = Literal[
    "real_regression",
    "known_flaky",
    "infrastructure_failure",
    "scenario_error",
    "clean_pass",
    "unknown",
]
ConfidenceLevel = Literal["high", "medium", "low"]

INFRA_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(oom|out of memory|exit(?:ed)?(?: with)?(?: code)? 137)\b", re.IGNORECASE),
    re.compile(r"\b(docker|containerd|nvidia-smi|cuda|gpu unavailable)\b", re.IGNORECASE),
    re.compile(r"\b(timed?\s*out|timeout|worker exited early|connection refused)\b", re.IGNORECASE),
    re.compile(r"\b(ros master|dds|rmw|bridge disconnected|disk space|no space left)\b", re.I),
)

SCENARIO_ERROR_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(scenic|osc2|openscenario)\b.*\b(error|syntax|parse|invalid)\b", re.IGNORECASE),
    re.compile(r"\b(syntax error|parse error|validation failed|schema error)\b", re.IGNORECASE),
    re.compile(
        r"\b(invalid scenario|unknown track|missing map|kinematic constraint)\b",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class SimulationRunRecord:
    """Normalized simulation run input compatible with PR #19/#20 load_run and T026 metrics."""

    run_id: str
    state: str
    error: str | None = None
    driver: str = ""
    test_id: str = ""
    scenario_id: str = ""
    commit_sha: str = ""
    seed: int | None = None
    runner_class: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    baseline_regression: bool = False
    trajectory_deviation_m: float | None = None
    timing_delta_s: float | None = None
    evidence_complete: bool = True
    raw_logs: str = ""

    @classmethod
    def from_load_run(cls, data: dict[str, Any], **extra: Any) -> SimulationRunRecord:
        """Build a SimulationRunRecord from evaluation.sim_case.load_run() output."""
        return cls(
            run_id=str(data["run_id"]),
            state=str(data["state"]),
            error=data.get("error"),
            driver=str(data.get("driver", "")),
            **extra,
        )


@dataclass(frozen=True)
class ClassificationResult:
    """Deterministic T028 classification with code-computed confidence and evidence chain."""

    run_id: str
    outcome: FailureOutcome
    confidence: ConfidenceLevel
    advisory_flaky: bool
    recommended_reruns: int
    drift_alert: bool
    evidence: list[str] = field(default_factory=list)
    comparability_warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _matches_any(patterns: tuple[re.Pattern[str], ...], text: str) -> str | None:
    for pattern in patterns:
        match = pattern.search(text)
        if match:
            return match.group(0)
    return None


def classify_failure(
    run: SimulationRunRecord,
    *,
    flaky_registry: FlakyRegistryStore | None = None,
    baseline_policy: BaselinePolicy | None = None,
) -> ClassificationResult:
    """Classify a simulation run deterministically without LLM involvement."""
    evidence: list[str] = [f"run_state={run.state}"]
    comparability_warnings: list[str] = []
    regression_detected = bool(run.baseline_regression)

    if baseline_policy is not None and run.scenario_id:
        comparability_warnings = baseline_policy.validate_run_against_baseline(
            run.scenario_id,
            seed=run.seed,
            driver=run.driver,
            runner_class=run.runner_class,
        )
        baseline = baseline_policy.get(run.scenario_id)
        if baseline is not None and not comparability_warnings:
            if (
                run.trajectory_deviation_m is not None
                and run.trajectory_deviation_m > baseline.max_trajectory_deviation_m
            ):
                regression_detected = True
                evidence.append(
                    f"trajectory_deviation_m={run.trajectory_deviation_m:.3f} exceeds "
                    f"baseline limit {baseline.max_trajectory_deviation_m:.3f}"
                )
            if (
                run.timing_delta_s is not None
                and run.timing_delta_s > baseline.max_timing_delta_s
            ):
                regression_detected = True
                evidence.append(
                    f"timing_delta_s={run.timing_delta_s:.3f} exceeds "
                    f"baseline limit {baseline.max_timing_delta_s:.3f}"
                )

    assessment: FlakyAssessment | None = None
    if flaky_registry is not None and run.test_id:
        assessment = flaky_registry.assess(run.test_id)
        if assessment.total_runs > 0:
            evidence.append(
                f"flaky_registry(test_id={run.test_id!r}, "
                f"known_flaky={assessment.is_known_flaky}, "
                f"pass_rate={assessment.pass_rate:.2f}, runs={assessment.total_runs})"
            )

    advisory_flaky = bool(assessment and assessment.is_known_flaky)
    recommended_reruns = assessment.recommended_reruns if assessment else 0
    drift_alert = bool(assessment and assessment.getting_flakier)

    if run.state == "complete" and not run.error and not regression_detected:
        confidence: ConfidenceLevel = "high" if run.evidence_complete else "medium"
        return ClassificationResult(
            run_id=run.run_id,
            outcome="clean_pass",
            confidence=confidence,
            advisory_flaky=advisory_flaky,
            recommended_reruns=0,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    diagnostic_text = "\n".join(part for part in (run.error or "", run.raw_logs) if part).strip()

    scenario_hit = _matches_any(SCENARIO_ERROR_PATTERNS, diagnostic_text)
    if scenario_hit:
        evidence.append(f"matched scenario error signature: {scenario_hit!r}")
        return ClassificationResult(
            run_id=run.run_id,
            outcome="scenario_error",
            confidence="high",
            advisory_flaky=advisory_flaky,
            recommended_reruns=0,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    infra_hit = _matches_any(INFRA_ERROR_PATTERNS, diagnostic_text)
    if run.timed_out or run.exit_code == 137 or infra_hit:
        if run.timed_out:
            evidence.append("run.timed_out=True")
        if run.exit_code == 137:
            evidence.append("exit_code=137 (SIGKILL/OOM)")
        if infra_hit:
            evidence.append(f"matched infrastructure signature: {infra_hit!r}")
        return ClassificationResult(
            run_id=run.run_id,
            outcome="infrastructure_failure",
            confidence="high",
            advisory_flaky=advisory_flaky,
            recommended_reruns=recommended_reruns or 1,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    if not run.evidence_complete and not diagnostic_text and not regression_detected:
        evidence.append("evidence_complete=False and no diagnostic text available")
        return ClassificationResult(
            run_id=run.run_id,
            outcome="unknown",
            confidence="low",
            advisory_flaky=advisory_flaky,
            recommended_reruns=0,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    if regression_detected:
        if run.baseline_regression:
            evidence.append("baseline_regression=True")
        return ClassificationResult(
            run_id=run.run_id,
            outcome="real_regression",
            confidence="high",
            advisory_flaky=advisory_flaky,
            recommended_reruns=0,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    if advisory_flaky and assessment is not None:
        flaky_confidence: ConfidenceLevel = "high" if assessment.total_runs >= 10 else "medium"
        return ClassificationResult(
            run_id=run.run_id,
            outcome="known_flaky",
            confidence=flaky_confidence,
            advisory_flaky=True,
            recommended_reruns=recommended_reruns,
            drift_alert=drift_alert,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    if diagnostic_text or run.commit_sha:
        if run.error:
            evidence.append(f"error={run.error!r}")
        if run.commit_sha:
            evidence.append(f"commit_sha={run.commit_sha}")
        return ClassificationResult(
            run_id=run.run_id,
            outcome="real_regression",
            confidence="medium",
            advisory_flaky=False,
            recommended_reruns=0,
            drift_alert=False,
            evidence=evidence,
            comparability_warnings=comparability_warnings,
        )

    evidence.append("no error text, commit metadata, or flaky history available")
    return ClassificationResult(
        run_id=run.run_id,
        outcome="unknown",
        confidence="low",
        advisory_flaky=False,
        recommended_reruns=0,
        drift_alert=False,
        evidence=evidence,
        comparability_warnings=comparability_warnings,
    )
