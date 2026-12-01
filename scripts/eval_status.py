"""Show how far the T014 evaluation set is from done."""

import json
import sys
from collections import Counter
from pathlib import Path

from fsai_agents.evaluation.sim_case import OUTCOMES, validate_case


def main(cases_folder):
    paths = sorted(Path(cases_folder).glob("*.json"))
    cases = [json.loads(path.read_text()) for path in paths]
    by_outcome = Counter(case["outcome"] for case in cases)
    held_out = sum(1 for case in cases if case["held_out"])
    unfinished = [case["case_id"] for case in cases if validate_case(case)]
    print(f"cases: {len(cases)} of 30")
    for outcome in sorted(OUTCOMES):
        print(f"  {outcome}: {by_outcome[outcome]}")
    print(f"held out: {held_out} of 10")
    print(f"cases still with problems: {len(unfinished)}")


if __name__ == "__main__":
    main(sys.argv[1])
