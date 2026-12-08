import argparse
import sys
from pathlib import Path

from fsai_agents.evaluation.sim_eval import run_eval


def main(cases_folder, baseline_path, tolerance):
    if not Path(cases_folder).exists():
        print(f"SKIPPED: no cases folder at {cases_folder}")
        return 0
    current, baseline, dropped = run_eval(cases_folder, baseline_path, tolerance)
    print(f"accuracy {current:.3f} (baseline {baseline:.3f}, tolerance {tolerance})")
    if dropped:
        print("FAIL: the score dropped below the baseline")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", default="data/sim_eval/cases")
    parser.add_argument("--baseline", default="evals/sim_baseline.json")
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    sys.exit(main(args.cases, args.baseline, args.tolerance))
