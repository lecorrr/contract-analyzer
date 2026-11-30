"""Grade saved extraction results again with the current graders.

    uv run python -m evals.regrade evals/results/*.jsonl

The model replies and their grounding stay as they were recorded; only the grades are
worked out again, so that runs from before a change to the graders are measured like new
ones. A file is rewritten only if one of its grades changes.
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from evals.cuad import DEFAULT_DATA, DEFAULT_MANIFEST, load_cases, load_dev_cases
from evals.graders import regrade


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.regrade", description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)
    if not args.data.exists():
        parser.error(f"{args.data} not found; run `make eval-data` first")
    cases = {
        case.title: case
        for case in [*load_dev_cases(args.data), *load_cases(args.data, args.manifest)]
    }
    for path in args.results:
        rows = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        changed = 0
        for row in rows:
            if "grades" not in row:
                continue
            if row["title"] not in cases:
                parser.error(f"{path}: {row['title']!r} is in neither the test nor the dev set")
            grades = regrade(cases[row["title"]], row["grades"])
            changed += sum(old != new for old, new in zip(row["grades"], grades, strict=True))
            row["grades"] = grades
        if changed:
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        print(f"{path}: {changed} grades changed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
