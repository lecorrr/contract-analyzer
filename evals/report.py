"""Summarise evaluation results as Markdown tables.

uv run python -m evals.report evals/results/*.jsonl
"""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from contract_analyzer.core.terms import FIELD_NAMES
from evals.graders import wilson_interval

_RUN_KEYS = ["provider", "model", "prompt_version"]


def summarize(rows: Sequence[dict[str, Any]]) -> str:
    sections = []
    extraction = _with_set(pd.DataFrame([row for row in rows if row.get("kind") == "extraction"]))
    if not extraction.empty:
        for (name, *keys), runs in extraction.groupby(["set", *_RUN_KEYS], sort=False):
            title = f"{name} set: {' / '.join(map(str, keys))}"
            sections.append(_extraction_section(title, runs))
    retrieval = _with_set(pd.DataFrame([row for row in rows if row.get("kind") == "retrieval"]))
    if not retrieval.empty:
        for (name, embedder), results in retrieval.groupby(["set", "embedder"], sort=False):
            sections.append(_retrieval_section(f"{name} set: {embedder}", results))
    return "\n\n".join(sections) or "No results."


def _with_set(frame: pd.DataFrame) -> pd.DataFrame:
    """Results from before the development set existed were all on the test set."""
    if frame.empty:
        return frame
    sets = frame["set"].fillna("test") if "set" in frame.columns else "test"
    return frame.assign(set=sets)


def _extraction_section(title: str, runs: pd.DataFrame) -> str:
    failed = runs["error"].notna() if "error" in runs.columns else pd.Series(False, runs.index)
    finished = runs[~failed]
    parts = [f"### Extraction, {title}", _overview(runs, finished).to_markdown(index=False)]
    if not finished.empty:
        grades = pd.DataFrame([grade for row in finished["grades"] for grade in row])
        fields = [
            _field_row(str(name), group) for name, group in grades.groupby("field", sort=False)
        ]
        parts.append(pd.DataFrame(fields).to_markdown(index=False))
    return "\n\n".join(parts)


def _overview(runs: pd.DataFrame, finished: pd.DataFrame) -> pd.DataFrame:
    latency_s = _column(finished, "latency_ms") / 1000
    # A contract that failed still cost what its replies cost.
    costs = _column(runs, "cost_usd").dropna()
    return pd.DataFrame(
        [
            {
                "contracts": len(runs),
                "errors": len(runs) - len(finished),
                "used excerpts": int((_column(finished, "strategy") == "excerpts").sum()),
                "needed a retry": int((_column(finished, "attempts") > 1).sum()),
                "latency p50 s": _number(float(latency_s.median())),
                "latency p95 s": _number(float(latency_s.quantile(0.95))),
                "cost USD": _number(float(costs.sum()), digits=4) if len(costs) else "-",
                "cost per contract USD": (
                    _number(float(costs.mean()), digits=4) if len(costs) else "-"
                ),
                "party precision": _ratio(
                    int(_column(finished, "parties_matched").sum()),
                    int(_column(finished, "parties_extracted").sum()),
                ),
            }
        ]
    )


def _column(frame: pd.DataFrame, name: str) -> "pd.Series[Any]":
    return frame[name] if name in frame.columns else pd.Series(dtype=float)


def _field_row(field: str, grades: pd.DataFrame) -> dict[str, Any]:
    labelled, found = grades["labelled"].astype(bool), grades["found"].astype(bool)
    hits = int((labelled & found).sum())
    values = grades["value_correct"].dropna().astype(bool)
    evidence = grades["evidence_agrees"].dropna().astype(bool)
    interval = "-"
    if len(values):
        low, high = wilson_interval(int(values.sum()), len(values))
        interval = f"{low:.2f}-{high:.2f}"
    return {
        "field": field,
        "labelled": int(labelled.sum()),
        "found": int(found.sum()),
        "precision": _ratio(hits, int(found.sum())),
        "recall": _ratio(hits, int(labelled.sum())),
        "value correct": _ratio(int(values.sum()), len(values)),
        "95% interval": interval,
        "quote on lawyers' span": _ratio(int(evidence.sum()), len(evidence)),
        "unverified": int((grades["status"] == "unverified").sum()),
    }


def _retrieval_section(title: str, results: pd.DataFrame) -> str:
    recall_columns = [column for column in results.columns if column.startswith("recall@")]
    by_field = dict(list(results.groupby("field", sort=False)))
    rows = [
        {"field": field, "labelled": len(by_field[field])}
        | {
            column: _ratio(int(by_field[field][column].sum()), len(by_field[field]))
            for column in recall_columns
        }
        for field in FIELD_NAMES
        if field in by_field
    ]
    rows.append(
        {"field": "all", "labelled": len(results)}
        | {column: _ratio(int(results[column].sum()), len(results)) for column in recall_columns}
    )
    return f"### Retrieval, {title}\n\n{pd.DataFrame(rows).to_markdown(index=False)}"


def _ratio(passed: int, total: int) -> str:
    return f"{passed / total:.2f} ({passed}/{total})" if total else "-"


def _number(value: float, digits: int = 2) -> str:
    return "-" if pd.isna(value) else f"{value:.{digits}f}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.report")
    parser.add_argument("results", nargs="+", type=Path)
    args = parser.parse_args(argv)
    rows = [
        json.loads(line)
        for path in args.results
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    print(summarize(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
