from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol

FLAKY_REGISTRY_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS test_runs (
    run_id TEXT PRIMARY KEY,
    test_id TEXT NOT NULL,
    suite TEXT NOT NULL DEFAULT 'simulation',
    commit_sha TEXT NOT NULL DEFAULT '',
    seed INTEGER,
    driver TEXT NOT NULL DEFAULT '',
    runner_class TEXT NOT NULL DEFAULT '',
    passed BOOLEAN NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    duration_s DOUBLE PRECISION,
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_test_runs_test_id_recorded
    ON test_runs (test_id, recorded_at DESC, run_id DESC);

CREATE TABLE IF NOT EXISTS test_flaky_stats (
    test_id TEXT PRIMARY KEY,
    total_runs INTEGER NOT NULL,
    pass_count INTEGER NOT NULL,
    fail_count INTEGER NOT NULL,
    pass_rate DOUBLE PRECISION NOT NULL,
    recent_pass_rate DOUBLE PRECISION NOT NULL,
    previous_pass_rate DOUBLE PRECISION,
    pass_rate_delta DOUBLE PRECISION,
    flip_rate DOUBLE PRECISION NOT NULL,
    is_known_flaky BOOLEAN NOT NULL,
    getting_flakier BOOLEAN NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
""".strip()

_SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS test_runs (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT UNIQUE NOT NULL,
    test_id TEXT NOT NULL,
    suite TEXT NOT NULL DEFAULT 'simulation',
    commit_sha TEXT NOT NULL DEFAULT '',
    seed INTEGER,
    driver TEXT NOT NULL DEFAULT '',
    runner_class TEXT NOT NULL DEFAULT '',
    passed INTEGER NOT NULL,
    error TEXT NOT NULL DEFAULT '',
    duration_s REAL,
    recorded_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_sqlite_test_runs_lookup
    ON test_runs (test_id, recorded_at DESC, seq DESC);

CREATE TABLE IF NOT EXISTS test_flaky_stats (
    test_id TEXT PRIMARY KEY,
    total_runs INTEGER NOT NULL,
    pass_count INTEGER NOT NULL,
    fail_count INTEGER NOT NULL,
    pass_rate REAL NOT NULL,
    recent_pass_rate REAL NOT NULL,
    previous_pass_rate REAL,
    pass_rate_delta REAL,
    flip_rate REAL NOT NULL,
    is_known_flaky INTEGER NOT NULL,
    getting_flakier INTEGER NOT NULL,
    updated_at TEXT NOT NULL
);
""".strip()


@dataclass(frozen=True)
class FlakyPolicyConfig:
    """Thresholds governing flaky classification, advisory reruns, and drift alerts."""

    min_runs_for_classification: int = 5
    flaky_pass_rate_min: float = 0.05
    flaky_pass_rate_max: float = 0.95
    recent_window: int = 10
    getting_flakier_drop_threshold: float = 0.15
    flip_rate_alert_threshold: float = 0.30
    quarantine_pass_rate_threshold: float = 0.60
    max_advisory_reruns: int = 2


@dataclass(frozen=True)
class TestRunRecord:
    """Single historical simulation or CI test execution stored in the registry."""

    run_id: str
    test_id: str
    passed: bool
    suite: str = "simulation"
    commit_sha: str = ""
    seed: int | None = None
    driver: str = ""
    runner_class: str = ""
    error: str = ""
    duration_s: float | None = None
    recorded_at: str = ""

    def with_timestamp(self) -> TestRunRecord:
        if self.recorded_at:
            return self
        now = datetime.now(timezone.utc).isoformat()
        return TestRunRecord(
            run_id=self.run_id,
            test_id=self.test_id,
            passed=self.passed,
            suite=self.suite,
            commit_sha=self.commit_sha,
            seed=self.seed,
            driver=self.driver,
            runner_class=self.runner_class,
            error=self.error,
            duration_s=self.duration_s,
            recorded_at=now,
        )


@dataclass(frozen=True)
class FlakyAssessment:
    """Advisory assessment for a test_id. Never converts a fail into a pass."""

    test_id: str
    is_known_flaky: bool
    total_runs: int
    pass_count: int
    fail_count: int
    pass_rate: float
    recent_pass_rate: float
    previous_pass_rate: float | None
    pass_rate_delta: float | None
    flip_rate: float
    getting_flakier: bool
    recommended_reruns: int
    reason: str
    advisory_only: bool = True
    never_overrides_fail: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def effective_run_passed(recorded_passed: bool, assessment: FlakyAssessment) -> bool:
    """Enforce the T015 invariant: flaky status is advisory and never flips fail to pass."""
    _ = assessment
    return bool(recorded_passed)


def compute_flaky_assessment(
    test_id: str,
    chronological_outcomes: list[bool],
    config: FlakyPolicyConfig | None = None,
) -> FlakyAssessment:
    """Compute pass rates, flakiness, drift alerts, and rerun advice from ordered runs."""
    cfg = config or FlakyPolicyConfig()
    total = len(chronological_outcomes)
    if total == 0:
        return FlakyAssessment(
            test_id=test_id,
            is_known_flaky=False,
            total_runs=0,
            pass_count=0,
            fail_count=0,
            pass_rate=0.0,
            recent_pass_rate=0.0,
            previous_pass_rate=None,
            pass_rate_delta=None,
            flip_rate=0.0,
            getting_flakier=False,
            recommended_reruns=0,
            reason="no historical runs recorded",
        )

    pass_count = sum(1 for ok in chronological_outcomes if ok)
    fail_count = total - pass_count
    pass_rate = pass_count / total

    transitions = sum(
        1
        for prev, curr in zip(chronological_outcomes, chronological_outcomes[1:], strict=False)
        if prev != curr
    )
    flip_rate = transitions / (total - 1) if total > 1 else 0.0

    window = max(1, cfg.recent_window)
    recent_slice = chronological_outcomes[-window:]
    recent_pass_rate = sum(1 for ok in recent_slice if ok) / len(recent_slice)

    prior_slice = chronological_outcomes[-2 * window : -window]
    previous_pass_rate: float | None = None
    pass_rate_delta: float | None = None
    if prior_slice:
        previous_pass_rate = sum(1 for ok in prior_slice if ok) / len(prior_slice)
        pass_rate_delta = recent_pass_rate - previous_pass_rate

    has_mixed_results = pass_count > 0 and fail_count > 0
    is_known_flaky = (
        total >= cfg.min_runs_for_classification
        and has_mixed_results
        and cfg.flaky_pass_rate_min <= pass_rate <= cfg.flaky_pass_rate_max
    )

    drop_detected = False
    flip_spike = False
    recent_flip_rate = 0.0
    if len(prior_slice) >= 3:
        drop_detected = (
            pass_rate_delta is not None
            and pass_rate_delta <= -cfg.getting_flakier_drop_threshold
            and has_mixed_results
        )
        recent_transitions = sum(
            1 for prev, curr in zip(recent_slice, recent_slice[1:], strict=False) if prev != curr
        )
        prior_transitions = sum(
            1 for prev, curr in zip(prior_slice, prior_slice[1:], strict=False) if prev != curr
        )
        recent_flip_rate = (
            recent_transitions / (len(recent_slice) - 1) if len(recent_slice) > 1 else 0.0
        )
        prior_flip_rate = (
            prior_transitions / (len(prior_slice) - 1) if len(prior_slice) > 1 else 0.0
        )
        flip_spike = (
            (recent_flip_rate - prior_flip_rate) >= cfg.flip_rate_alert_threshold
            and recent_pass_rate < 0.85
        )
    getting_flakier = bool(drop_detected or flip_spike)

    if not is_known_flaky:
        recommended_reruns = 0
    elif getting_flakier and recent_pass_rate < cfg.quarantine_pass_rate_threshold:
        recommended_reruns = 0
    elif getting_flakier:
        recommended_reruns = min(1, cfg.max_advisory_reruns)
    else:
        recommended_reruns = cfg.max_advisory_reruns

    reasons: list[str] = []
    if total < cfg.min_runs_for_classification:
        reasons.append(
            f"insufficient history ({total} < {cfg.min_runs_for_classification} min runs)"
        )
    elif is_known_flaky:
        reasons.append(f"mixed outcomes ({pass_count}/{total} passed, rate={pass_rate:.2f})")
    elif fail_count == 0:
        reasons.append(f"all {total} historical runs passed")
    elif pass_count == 0:
        reasons.append(f"all {total} historical runs failed (consistent failure, not flaky)")
    else:
        reasons.append(f"pass rate {pass_rate:.2f} outside flaky band")

    if getting_flakier:
        if drop_detected and pass_rate_delta is not None:
            reasons.append(
                f"drift alert: recent pass rate dropped by {abs(pass_rate_delta):.2f}"
            )
        else:
            reasons.append(f"drift alert: elevated recent flip rate {recent_flip_rate:.2f}")

    return FlakyAssessment(
        test_id=test_id,
        is_known_flaky=is_known_flaky,
        total_runs=total,
        pass_count=pass_count,
        fail_count=fail_count,
        pass_rate=round(pass_rate, 4),
        recent_pass_rate=round(recent_pass_rate, 4),
        previous_pass_rate=(
            round(previous_pass_rate, 4) if previous_pass_rate is not None else None
        ),
        pass_rate_delta=round(pass_rate_delta, 4) if pass_rate_delta is not None else None,
        flip_rate=round(flip_rate, 4),
        getting_flakier=getting_flakier,
        recommended_reruns=recommended_reruns,
        reason="; ".join(reasons),
    )


class FlakyRegistryStore(Protocol):
    """Persistence contract for T015 flaky-test tracking."""

    def setup(self) -> None: ...

    def record_run(self, record: TestRunRecord) -> FlakyAssessment: ...

    def assess(self, test_id: str) -> FlakyAssessment: ...

    def list_recent_runs(self, test_id: str, limit: int = 20) -> list[TestRunRecord]: ...


class LocalFlakyRegistry:
    """Deterministic stdlib SQLite flaky-test registry for offline & CI unit tests."""

    def __init__(
        self,
        db_path: Path | str = ":memory:",
        config: FlakyPolicyConfig | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.config = config or FlakyPolicyConfig()
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self.setup()

    def setup(self) -> None:
        self._conn.executescript(_SQLITE_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def record_run(self, record: TestRunRecord) -> FlakyAssessment:
        item = record.with_timestamp()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO test_runs (
                    run_id, test_id, suite, commit_sha, seed, driver,
                    runner_class, passed, error, duration_s, recorded_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    test_id = excluded.test_id,
                    suite = excluded.suite,
                    commit_sha = excluded.commit_sha,
                    seed = excluded.seed,
                    driver = excluded.driver,
                    runner_class = excluded.runner_class,
                    passed = excluded.passed,
                    error = excluded.error,
                    duration_s = excluded.duration_s,
                    recorded_at = excluded.recorded_at
                """,
                (
                    item.run_id,
                    item.test_id,
                    item.suite,
                    item.commit_sha,
                    item.seed,
                    item.driver,
                    item.runner_class,
                    1 if item.passed else 0,
                    item.error,
                    item.duration_s,
                    item.recorded_at,
                ),
            )
        assessment = self.assess(item.test_id)
        now = datetime.now(timezone.utc).isoformat()
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO test_flaky_stats (
                    test_id, total_runs, pass_count, fail_count, pass_rate,
                    recent_pass_rate, previous_pass_rate, pass_rate_delta,
                    flip_rate, is_known_flaky, getting_flakier, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(test_id) DO UPDATE SET
                    total_runs = excluded.total_runs,
                    pass_count = excluded.pass_count,
                    fail_count = excluded.fail_count,
                    pass_rate = excluded.pass_rate,
                    recent_pass_rate = excluded.recent_pass_rate,
                    previous_pass_rate = excluded.previous_pass_rate,
                    pass_rate_delta = excluded.pass_rate_delta,
                    flip_rate = excluded.flip_rate,
                    is_known_flaky = excluded.is_known_flaky,
                    getting_flakier = excluded.getting_flakier,
                    updated_at = excluded.updated_at
                """,
                (
                    assessment.test_id,
                    assessment.total_runs,
                    assessment.pass_count,
                    assessment.fail_count,
                    assessment.pass_rate,
                    assessment.recent_pass_rate,
                    assessment.previous_pass_rate,
                    assessment.pass_rate_delta,
                    assessment.flip_rate,
                    1 if assessment.is_known_flaky else 0,
                    1 if assessment.getting_flakier else 0,
                    now,
                ),
            )
        return assessment

    def assess(self, test_id: str) -> FlakyAssessment:
        rows = self._conn.execute(
            """
            SELECT passed FROM test_runs
            WHERE test_id = ?
            ORDER BY recorded_at ASC, seq ASC
            """,
            (test_id,),
        ).fetchall()
        outcomes = [bool(row["passed"]) for row in rows]
        return compute_flaky_assessment(test_id, outcomes, self.config)

    def list_recent_runs(self, test_id: str, limit: int = 20) -> list[TestRunRecord]:
        rows = self._conn.execute(
            """
            SELECT run_id, test_id, suite, commit_sha, seed, driver,
                   runner_class, passed, error, duration_s, recorded_at
            FROM test_runs
            WHERE test_id = ?
            ORDER BY recorded_at DESC, seq DESC
            LIMIT ?
            """,
            (test_id, limit),
        ).fetchall()
        return [
            TestRunRecord(
                run_id=str(row["run_id"]),
                test_id=str(row["test_id"]),
                suite=str(row["suite"]),
                commit_sha=str(row["commit_sha"]),
                seed=row["seed"],
                driver=str(row["driver"]),
                runner_class=str(row["runner_class"]),
                passed=bool(row["passed"]),
                error=str(row["error"]),
                duration_s=row["duration_s"],
                recorded_at=str(row["recorded_at"]),
            )
            for row in rows
        ]


class PostgresFlakyRegistry:
    """PostgreSQL-backed flaky-test registry using deploy/app-postgres via psycopg."""

    def __init__(
        self,
        conninfo: str,
        config: FlakyPolicyConfig | None = None,
    ) -> None:
        self.conninfo = conninfo
        self.config = config or FlakyPolicyConfig()

    def _connect(self) -> Any:
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "psycopg is required for PostgresFlakyRegistry. "
                "Install project dependencies with `pip install -e .`."
            ) from exc
        return psycopg.connect(self.conninfo)

    def setup(self) -> None:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(FLAKY_REGISTRY_SCHEMA_SQL)
            conn.commit()

    def record_run(self, record: TestRunRecord) -> FlakyAssessment:
        item = record.with_timestamp()
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO test_runs (
                    run_id, test_id, suite, commit_sha, seed, driver,
                    runner_class, passed, error, duration_s, recorded_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (run_id) DO UPDATE SET
                    test_id = EXCLUDED.test_id,
                    suite = EXCLUDED.suite,
                    commit_sha = EXCLUDED.commit_sha,
                    seed = EXCLUDED.seed,
                    driver = EXCLUDED.driver,
                    runner_class = EXCLUDED.runner_class,
                    passed = EXCLUDED.passed,
                    error = EXCLUDED.error,
                    duration_s = EXCLUDED.duration_s,
                    recorded_at = EXCLUDED.recorded_at
                """,
                (
                    item.run_id,
                    item.test_id,
                    item.suite,
                    item.commit_sha,
                    item.seed,
                    item.driver,
                    item.runner_class,
                    item.passed,
                    item.error,
                    item.duration_s,
                    item.recorded_at,
                ),
            )
            cur.execute(
                """
                SELECT passed FROM test_runs
                WHERE test_id = %s
                ORDER BY recorded_at ASC, run_id ASC
                """,
                (item.test_id,),
            )
            outcomes = [bool(row[0]) for row in cur.fetchall()]
            assessment = compute_flaky_assessment(item.test_id, outcomes, self.config)
            cur.execute(
                """
                INSERT INTO test_flaky_stats (
                    test_id, total_runs, pass_count, fail_count, pass_rate,
                    recent_pass_rate, previous_pass_rate, pass_rate_delta,
                    flip_rate, is_known_flaky, getting_flakier, updated_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
                ON CONFLICT (test_id) DO UPDATE SET
                    total_runs = EXCLUDED.total_runs,
                    pass_count = EXCLUDED.pass_count,
                    fail_count = EXCLUDED.fail_count,
                    pass_rate = EXCLUDED.pass_rate,
                    recent_pass_rate = EXCLUDED.recent_pass_rate,
                    previous_pass_rate = EXCLUDED.previous_pass_rate,
                    pass_rate_delta = EXCLUDED.pass_rate_delta,
                    flip_rate = EXCLUDED.flip_rate,
                    is_known_flaky = EXCLUDED.is_known_flaky,
                    getting_flakier = EXCLUDED.getting_flakier,
                    updated_at = NOW()
                """,
                (
                    assessment.test_id,
                    assessment.total_runs,
                    assessment.pass_count,
                    assessment.fail_count,
                    assessment.pass_rate,
                    assessment.recent_pass_rate,
                    assessment.previous_pass_rate,
                    assessment.pass_rate_delta,
                    assessment.flip_rate,
                    assessment.is_known_flaky,
                    assessment.getting_flakier,
                ),
            )
            conn.commit()
        return assessment

    def assess(self, test_id: str) -> FlakyAssessment:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT passed FROM test_runs
                WHERE test_id = %s
                ORDER BY recorded_at ASC, run_id ASC
                """,
                (test_id,),
            )
            outcomes = [bool(row[0]) for row in cur.fetchall()]
        return compute_flaky_assessment(test_id, outcomes, self.config)

    def list_recent_runs(self, test_id: str, limit: int = 20) -> list[TestRunRecord]:
        with self._connect() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT run_id, test_id, suite, commit_sha, seed, driver,
                       runner_class, passed, error, duration_s, recorded_at::text
                FROM test_runs
                WHERE test_id = %s
                ORDER BY recorded_at DESC, run_id DESC
                LIMIT %s
                """,
                (test_id, limit),
            )
            rows = cur.fetchall()
        return [
            TestRunRecord(
                run_id=str(row[0]),
                test_id=str(row[1]),
                suite=str(row[2]),
                commit_sha=str(row[3]),
                seed=row[4],
                driver=str(row[5]),
                runner_class=str(row[6]),
                passed=bool(row[7]),
                error=str(row[8]),
                duration_s=row[9],
                recorded_at=str(row[10]),
            )
            for row in rows
        ]
