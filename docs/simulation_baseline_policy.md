# Simulation Baseline & Fixed-Seed Policy (T023)

This document defines which simulation run serves as the canonical baseline for each scenario,
where baselines are tracked and stored, and the fixed seeds required so trajectory and timing
deviation metrics mean the same thing across commits.

## 1. Canonical Baseline Qualification

A simulation run qualifies as the canonical baseline for a `scenario_id` only when **all** of
the following hold:

1. **Clean Completion:** Run status is `clean_pass` (`state == "complete"`, zero errors, zero
   DOO/OC/USS rule violations).
2. **Traceable Provenance:** The run record captures the exact `commit_sha`, container
   `image_digest`, `driver` (e.g., `reference`), `runner_class`, and `fixed_seed`.
3. **Deterministic Fixed Seed:** The run uses the scenario's assigned `fixed_seed` from
   `configs/sim_baselines.json`.
4. **Human Sign-Off:** Promoting or updating a baseline entry in `configs/sim_baselines.json`
   requires a Pull Request targeting `staging` approved by both an Agentic AI member and a
   Simulation subteam representative.

## 2. Storage & Git Hygiene

- **Tracked Manifest (In Git):** Canonical baseline metadata, fixed seeds, and deviation thresholds
  live in `configs/sim_baselines.json` and are validated in code by
  `fsai_agents.modules.simulation_testing.baseline_policy.BaselinePolicy`.
- **Raw Artifacts (Outside Git):** Large simulation recordings (`.mcap`, `.db3`, `.bag`, video,
  full trajectory traces) must **never** be committed to Git (`.gitignore` blocks `*.bag`, `*.db3`,
  `*.mcap`). They reside on the Simulation subteam's designated artifact storage/SSD and are
  referenced by `storage_uri` in `configs/sim_baselines.json`.

## 3. Fixed Seeds & Comparability Rules

Deviation numbers (trajectory deviation in meters, lap/sector timing delta in seconds) are only
comparable when the candidate run matches the baseline's:

- `scenario_id`
- `fixed_seed`
- `driver`
- `runner_class` (when reported)

If any of those fields differ, `BaselinePolicy.validate_run_against_baseline()` returns explicit
mismatch errors and downstream comparison tools must refuse to treat the delta as a direct
regression measurement.

| Scenario ID | Suite | Fixed Seed | Driver | Runner Class |
| :--- | :--- | :---: | :--- | :--- |
| `acceleration` | `fsai_dynamic` | `1027` | `reference` | `carla_headless` |
| `skidpad` | `fsai_dynamic` | `2027` | `reference` | `carla_headless` |
| `autocross` | `fsai_dynamic` | `3027` | `reference` | `carla_headless` |
| `trackdrive` | `fsai_dynamic` | `4027` | `reference` | `carla_headless` |
| `demo_mission` | `fsai_inspection` | `5027` | `reference` | `carla_headless` |

## 4. Baseline Update Procedure

1. Run the scenario on `staging` with the assigned `fixed_seed` and pinned `image_digest`.
2. Verify `clean_pass` and archive the raw `report.json`, `job.json`, and bag/log artifacts to
   team storage under `storage_uri`.
3. Update `baseline_run_id`, `commit_sha`, `image_digest`, and `storage_uri` in
   `configs/sim_baselines.json` via a PR to `staging`.
