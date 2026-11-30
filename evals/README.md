# Evaluation

Measures the extraction on real contracts with labels a model did not write.

## Data

[CUAD v1](https://www.atticusprojectai.org/cuad) (The Atticus Project, CC BY 4.0): 510
commercial contracts from SEC filings, in which lawyers marked the passages for 41 clause
categories. Thirteen categories match the fields this service extracts; the mapping is
`CATEGORIES` in `cuad.py`. `cuad_manifest.json` fixes 30 contracts from the test split
(seed 2026), so runs are comparable. The prompts contain no CUAD text. Keep it that way,
and tune prompts on the development set, so these 30 stay a test set: 50 contracts of
`CUADv1.json` that are not in `test.json`, the first 50 by the SHA-256 of a fixed seed and
the title, so the set is the same on every machine and never overlaps the test set.

`make eval-data` downloads `data.zip` into `evals/data/` and checks its SHA-256.

## Running

Keys and models come from the same variables as the service (`.env` works).

```sh
make eval SET=dev                                             # tune on the development set
make eval                                                     # then confirm on the test set
uv run python -m evals.run extraction --provider anthropic    # one row per contract
uv run python -m evals.run retrieval                          # one row per labelled field
uv run python -m evals.report evals/results/*.jsonl           # tables from saved runs
```

`--set dev` selects the development set on the command line; result files and report
sections name the set they come from.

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

## Results

Five extraction runs over the 30 contracts with `gpt-5.4-mini` and prompt `extraction-v1`,
and one retrieval run with `text-embedding-3-small`, on 29 and 30 November 2026. The files
are in `results/`; `uv run python -m evals.report evals/results/<file>` rebuilds a run's
tables.

Reading the failures of the first runs found two grounding bugs, fixed in `17463a2`. A date
quoted on its own, such as "June 25, 2014", was refused for being too short, with the
reason that it was not in the contract, so the retry repeated the same correct quote. A
party name with a legal form its quote leaves out, such as "Centrack International, Inc.",
was refused, which left that contract without parties. Runs 4 and 5 include the fix:

| | runs 1, 2, 3 | runs 4, 5 |
|---|---|---|
| Agreement date found, of 29 labelled | 26, 28, 28 | 29, 29 |
| Agreement date unverified | 2, 1, 1 | 0, 0 |
| Agreement date value correct, of 28 | 23, 24, 24 | 25, 25 |
| Contracts left without a verified party | 1, 1, 0 | 0, 0 |

Runs 4 and 5, with a range where the two differ:

| field | labelled | precision | recall | value correct (95% interval) | quote on lawyers' span |
|---|---:|---|---|---|---|
| agreement_date | 29 | 0.97-1.00 | 1.00 | 25/28 (0.73-0.96) | 0.83-0.90 |
| effective_date | 23 | 0.81 | 0.74 | 15/18 (0.61-0.94) | 0.82 |
| expiration_date | 21 | 0.87 | 0.62 | - | 1.00 |
| governing_law | 24 | 0.96 | 1.00 | 24/24 (0.86-1.00) | 0.96 |
| auto_renewal | 5 | 0.56-0.62 | 1.00 | - | 1.00 |
| renewal_notice_days | 4 | 0.50 | 1.00 | 4/4 (0.51-1.00) | 1.00 |
| termination_for_convenience | 8 | 0.70-0.73 | 0.88-1.00 | - | 1.00 |
| anti_assignment | 21 | 0.87-0.95 | 0.95 | - | 0.90-0.95 |
| change_of_control | 4 | 0.40 | 1.00 | - | 0.75-1.00 |
| non_compete | 10 | 1.00 | 0.90 | - | 0.78 |
| exclusivity | 9 | 0.69-0.80 | 0.89-1.00 | - | 0.56-0.75 |
| liability_cap | 13 | 0.73-0.78 | 0.54-0.62 | - | 0.75-0.86 |

In every run all 30 contracts finished without an error, 6 were long enough for the excerpt
path, and 8 to 10 needed the one retry. In runs 4 and 5, 67 of 67 and 67 of 68 extracted
parties are ones the lawyers also named (the extra one is a second Thrivent company they did
not mark), and 6 and 2 of the 360 values were withheld as unverified. A run costs $0.13 to
$0.27, under a cent per contract; the lower figure is with OpenAI's prompt cache still
holding the contracts from a run minutes earlier. The median contract takes 3.2 to 4.3 s.

Retrieval puts a labelled passage among the top 3 chunks for 162 of 201 labelled fields
(0.81) and among the top 8 for 181 (0.90). Dates rank lowest, with 24 of 29 agreement dates
and 16 of 23 effective dates in the top 8. That matters less than it seems: a long contract
always goes to the model with its first 4000 characters, where dates are usually stated.

### What the failures show

- **Expiration date.** The 8 misses are the same contracts in all five runs, and none of
  their term clauses states a calendar end date: the term is indefinite, is tied to an
  event, or is redacted. The field is null by definition then; CUAD marks the term clause
  anyway.
- **Liability cap.** Every miss in runs 4 and 5 is a clause that excludes kinds of damages,
  such as indirect, consequential or punitive damages, rather than one that caps an amount.
  CUAD files those under cap on liability; this field asks for a cap.
- **Clause precision** is the weakest area: 60 of 78 and 63 of 85 clause findings in runs 4
  and 5 are ones the lawyers marked. Some of the rest are real clauses the labels miss;
  others read too much into a clause, such as an extension "by mutual written agreement"
  reported as auto-renewal, which the field definition excludes, or a right to assign the
  contract to a merger successor reported as change of control.
- **Dates.** The wrong agreement dates come from contracts with several dates: the date of
  an agreement being amended, a later execution date, or one party's signing date. Effective
  dates are missed where the contract defines the date by an event or by another agreement,
  such as "the date when the authorized representatives of the Parties sign hereon", and
  states it elsewhere. The model then leaves it out, or gives the right date but quotes the
  definition, which has no year in it, so grounding withholds the value.
- **Quotes across a page break.** EDGAR texts carry page footers in the middle of
  sentences, and a quote copied across one is not contiguous in the text. Teardrop Golf's
  anti-assignment clause failed this way in runs 4 and 5; the lawyers' label is split in two
  at the same point.
- **Grounding also catches the model.** A quote that named the wrong grantor ("TPC grants
  to TPC the exclusive right") was refused, and an effective date of 2006 read from a text
  that says "May 3, 200ri" was withheld for a person to check.

## Limits

- 30 contracts give wide intervals; the report prints them. Fields that few contracts
  contain (change of control, notice periods) rest on a handful of cases.
- Lawyers' labels are not exhaustive, so some "false positives" are clauses they did not
  mark. Read the failures before trusting a precision figure.
- Runs differ by a case or two per field, which is why the tables above give ranges.
- The two grounding fixes came from reading failures on these 30 contracts. They are
  general rules with their own unit tests, but a fresh sample from the test split would
  confirm them without that bias.
