"""Write a proposed module README section using local evidence."""

import argparse
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fsai_agents.modules.github_automation.agents.readme_drafter import (  # noqa: E402
    ModelClient,
    generate_readme,
)
from fsai_agents.modules.github_automation.tools.readme_evidence import read_evidence  # noqa: E402


def _configured_model(route: str | None) -> ModelClient:
    from fsai_agents.core.llm.models import get_model

    try:
        return get_model(route or os.getenv("MODEL_MAIN_ROUTE", "api"))
    except KeyError as exc:
        raise ValueError(f"Missing model configuration: set {exc.args[0]}.") from exc


def main(
    argv: Sequence[str] | None = None,
    *,
    model_factory: Callable[[str | None], ModelClient] = _configured_model,
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Module evidence manifest")
    parser.add_argument("--out", type=Path, required=True, help="New file for the Markdown draft")
    parser.add_argument("--trial", action="store_true", help="Draft using only repository evidence")
    parser.add_argument("--route", help="Model route (defaults to MODEL_MAIN_ROUTE or api)")
    args = parser.parse_args(argv)

    try:
        manifest, evidence = read_evidence(args.manifest, trial=args.trial)
        if args.out.exists() or args.out.is_symlink():
            raise ValueError(f"Output already exists. Choose a new draft path: {args.out}")
        markdown = generate_readme(manifest, evidence, model_factory(args.route), trial=args.trial)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf-8", newline="\n") as output:
            output.write(markdown)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    print(f"Wrote README draft to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
