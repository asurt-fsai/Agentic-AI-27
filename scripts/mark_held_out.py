"""Mark the held-out cases in the case folder. Run it once all five types exist."""

import json
import sys
from collections import Counter
from pathlib import Path

from fsai_agents.evaluation.sim_case import OUTCOMES, mark_held_out, write_case


def main(cases_folder):
    folder = Path(cases_folder)
    cases = [json.loads(path.read_text()) for path in sorted(folder.glob("*.json"))]
    counts = Counter(case["outcome"] for case in cases)
    missing = [outcome for outcome in sorted(OUTCOMES) if counts[outcome] < 3]
    if missing:
        print(f"not marking yet: these outcomes have fewer than 3 cases: {missing}")
        return
    mark_held_out(cases)
    for case in cases:
        write_case(case, folder)
    print(f"marked {sum(1 for case in cases if case['held_out'])} cases as held out")


if __name__ == "__main__":
    main(sys.argv[1])
