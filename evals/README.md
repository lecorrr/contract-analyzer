# Evaluation

Measures the extraction on real contracts with labels a model did not write.

## Data

[CUAD v1](https://www.atticusprojectai.org/cuad) (The Atticus Project, CC BY 4.0): 510
commercial contracts from SEC filings, in which lawyers marked the passages for 41 clause
categories. Thirteen categories match the fields this service extracts; the mapping is
`CATEGORIES` in `cuad.py`. `cuad_manifest.json` fixes 30 contracts from the test split
(seed 2026), so runs are comparable. The prompts contain no CUAD text. Keep it that way:
tune prompts on contracts from the train split, so these 30 stay a test set.

`make eval-data` downloads `data.zip` into `evals/data/` and checks its SHA-256.

## Running

Keys and models come from the same variables as the service (`.env` works).

```sh
uv run python -m evals.run extraction --provider anthropic    # one row per contract
uv run python -m evals.run retrieval                          # one row per labelled field
uv run python -m evals.report evals/results/*.jsonl           # tables from saved runs
```

The extraction run calls `extract_terms` exactly as the worker does. Contracts longer than
`EXTRACTION_MAX_INPUT_TOKENS` are chunked and indexed in an in-memory Qdrant with the
configured embedder, so the excerpt path is measured too. `--limit` and `--concurrency`
keep a first run cheap. Results are written to `evals/results/` as JSONL with tokens, cost,
latency and every grade, so a report can be rebuilt without calling a model again. Each grade
keeps the value and quote next to the lawyers' text, and `replies` keeps every model reply as
it came back, with the quotes grounding rejected and why, so failures can be read from the file
alone.

The Evaluate workflow in GitHub Actions does the same on demand, with keys from the
repository secrets.

## What is graded

All graders are code; no model judges another.

| Measure | Definition |
|---|---|
| precision, recall | Field reported as found vs. the lawyers marked a passage for it. |
| value correct | Among contracts whose label states the value unambiguously, the share where the extracted value equals it. A miss counts as wrong. |
| quote on lawyers' span | Among fields found and labelled, the share whose evidence overlaps a passage the lawyers marked. |
| unverified | Fields the model reported but whose quote could not be found in the contract. |
| party precision | Extracted party names that the lawyers also named. |
| recall@k | For each labelled field, whether one of the top k retrieved chunks overlaps a labelled passage. |

A value is graded only where the label can be read without guessing:

- **Agreement and effective date**: the labels name exactly one date. A label such as
  "effective as of November 1, 2002 ... until October 31, 2012" names two and is skipped.
- **Notice period**: a number of days, weeks, months or years worded as notice ("at least",
  "not less than", "prior to", "before"), converted the way the prompt asks (a month is 30
  days). The length of a renewal term next to it is not taken for the notice.
- **Governing law**: the extracted place must appear in the labelled clause.
- **Expiration date** is graded on presence and evidence only: CUAD marks the term clause
  ("three (3) years from the Effective Date"), and the only date in it is often the start.

`tests/unit/test_evals.py` holds the label readers to these rules, including answers that
must be graded wrong.

## Limits

- 30 contracts give wide intervals; the report prints them. Fields that few contracts
  contain (change of control, notice periods) rest on a handful of cases.
- Lawyers' labels are not exhaustive, so some "false positives" are clauses they did not
  mark. Read the failures before trusting a precision figure.
- One run per contract. Run twice to see how much the numbers move between runs.
