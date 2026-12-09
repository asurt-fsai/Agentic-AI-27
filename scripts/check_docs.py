import argparse
import sys

from fsai_agents.modules.github_automation.doc_checker import check_adr, check_asf, load_pdf


def main(asf_path, adr_path):
    problems = []
    if asf_path:
        pages, _ = load_pdf(asf_path)
        problems += check_asf(pages)
    if adr_path:
        pages, image_count = load_pdf(adr_path)
        problems += check_adr(pages, image_count)
    for problem in problems:
        print(f"FAIL: {problem}")
    if not problems:
        print("OK: no problems found")
    return 1 if problems else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--asf")
    parser.add_argument("--adr")
    args = parser.parse_args()
    sys.exit(main(args.asf, args.adr))
