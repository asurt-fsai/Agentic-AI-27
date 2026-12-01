"""Build clean-pass eval cases from the recordings on the SSD."""

import json
import sys
from pathlib import Path

from fsai_agents.evaluation.sim_case import make_case, write_case

BATCHES = [
    "Fusion600k_20261126",
    "ModuleOneLap_20261129",
    "SilverstoneSplitFusion600k_20261127",
]


def main(rosbags_folder, cases_folder):
    rosbags = Path(rosbags_folder)
    cases_folder = Path(cases_folder)
    cases_folder.mkdir(parents=True, exist_ok=True)
    number = 0
    for batch in BATCHES:
        for result_file in sorted((rosbags / batch).glob("*_result.json")):
            result = json.loads(result_file.read_text())
            if not result.get("completed"):
                print(f"skipped {result_file.name}: not completed, label it by hand")
                continue
            number += 1
            run_folder = rosbags / batch / result_file.name.removesuffix("_result.json")
            note = f"{batch}/{run_folder.name}: result file says completed ({result['reason']})"
            case = make_case(
                run_folder,
                case_id=f"case-{number:03d}",
                outcome="clean_pass",
                labels=("clean_pass", None),
                source_note=note,
            )
            print(write_case(case, cases_folder))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
