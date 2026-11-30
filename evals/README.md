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
make eval PROVIDER=anthropic                                  # another provider's model
make eval PROVIDER=gemini CONCURRENCY=1                       # one contract at a time, for a free-tier key
uv run python -m evals.run retrieval                          # one row per labelled field
uv run python -m evals.report evals/results/*.jsonl           # tables from saved runs
uv run python -m evals.regrade evals/results/*.jsonl          # grade saved runs again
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

- **Agreement and effective date**: the labels name exactly one date, read the way
  grounding reads a quote; a numeric date such as "3/4/11" counts in either order, since the
  contract does not say which. A label such as "effective as of November 1, 2002 ... until
  October 31, 2012" names two and is skipped. A date the lawyers marked where the contract
  leaves it blank, such as "April ____, 2003", counts as not marked: there is no date to
  report, so a date given for it counts as reported where the lawyers marked nothing.
- **Notice period**: a number of days, weeks, months or years worded as notice ("at least",
  "not less than", "prior to", "before"), converted the way the prompt asks (a month is 30
  days). The length of a renewal term next to it is not taken for the notice.
- **Governing law**: the extracted place must appear in the labelled clause.
- **Expiration date** is graded on presence and evidence only: CUAD marks the term clause
  ("three (3) years from the Effective Date"), and the only date in it is often the start.

`tests/unit/test_evals.py` holds the label readers to these rules, including answers that
must be graded wrong.

## Results

Runs with `gpt-5.4-mini` on 29 and 30 November 2026: seven extraction runs over the 30 test
contracts, five with prompt `extraction-v1` and two with `extraction-v4`; four over the 50
development contracts, one per prompt version; and one retrieval run with
`text-embedding-3-small`. Two more test runs of `extraction-v4` use `claude-haiku-5-5`, on
30 November. The files are in `results/`;
`uv run python -m evals.report evals/results/<file>` rebuilds a run's tables.

Their grades come from the current graders: `python -m evals.regrade` worked them out again
after the fixes in `6078796`, from the values each run recorded. A date the lawyers marked as
a blank, in 10 contracts across the two sets, now counts as not marked, and the dates of three
development contracts that the old reader missed ("20t h day of November, 2018") are now
checked.

### Grounding bugs the runs found

Reading the failures of the first test runs found two bugs, fixed in `17463a2`. A date
quoted on its own, such as "June 25, 2014", was refused for being too short, with the
reason that it was not in the contract, so the retry repeated the same correct quote. A
party name with a legal form its quote leaves out, such as "Centrack International, Inc.",
was refused, which left that contract without parties. Runs 4 and 5 include the fix:

| | runs 1, 2, 3 | runs 4, 5 |
|---|---|---|
| Agreement date found, of 28 labelled | 26, 27, 27 | 28, 28 |
| Agreement date unverified | 2, 1, 1 | 0, 0 |
| Agreement date value correct, of 28 | 23, 24, 24 | 25, 25 |
| Contracts left without a verified party | 1, 1, 0 | 0, 0 |

The development runs found a third, fixed in `335c6f7`: a date with a two-digit year, such
as "11/4/10", was refused because the quote does not contain "2010". Grounding the stored
replies of the v1 and v2 development runs again, with no model call, turns three such
refusals into correct dates; the test runs have none.

Reading the v4 failures found a gap as well: a numbered section heading, such as "11.3
Termination Upon Certain Changes of Control", was accepted as the evidence for a clause.
Grounding refuses it since `7387c6c`. On the stored replies of every run, that changes the
six clause findings, out of 978, that rested on a heading and nothing else; in run 7 they
are one correct change-of-control find and one wrong one.

Comparing the two providers found one more: grounding checked only that a date's quote
contains its year, so a day the contract leaves blank passed with a made-up one. Soupman's
"this ______ day of ______________, 2015" became 1 January 2015 in run 6 and 14 August 2015
in run 7. Since `75459ed` an agreement or effective date must be written in full in its
quote. On the stored replies of every run, with no model call, that withholds 38 dates
across the runs, from 7 contracts, and each one is a day left blank, such as "August __,
2019"; no date that a contract states is refused. Each of those dates counts as reported
where the lawyers marked nothing, so the rule takes one such field from runs 2, 4, 6 and 7,
and 8 or 9 from each development run. The service would send each refusal back once with its
reason; these numbers do not include that retry.

The tables below show the runs as they were recorded, before these two rules.

### Tuning the prompt on the development set

Each version was run once over the development set, and each run was compared with the one
before contract by contract: every field whose outcome changed was read next to the
lawyers' text. Two runs with the same wording change 3 to 6% of field outcomes on their own,
so a change was kept only where the contracts that moved did so for the reason the new
wording gives.

| development set, 50 contracts | v1 | v2 | v3 | v4 |
|---|---|---|---|---|
| Fields reported where the lawyers marked nothing | 50 | 38 | 42 | 39 |
| Labelled fields not found | 49 | 52 | 49 | 45 |
| Auto-renewal, wrong finds | 5 | 1 | 3 | 1 |
| Termination for convenience, wrong finds | 10 | 6 | 6 | 8 |
| Change of control, wrong finds | 5 | 5 | 2 | 2 |
| Expiration dates given | 14 | 12 | 10 | 13 |

v1 and v2 ran before the two-digit-year fix, which would have found three of their missing
fields.

- **v2** says what does not count where v1 over-reported: an extension both parties must
  agree to, a notice asking for an extension, termination by mutual agreement or for a
  breach, a clause that only binds successors and assigns, and assignment to a merger
  successor. The agreement date is the date the contract is made as of; a quote is not a
  heading or recital and does not run across a page break; a date defined by an event is
  given only where the contract states it. Most of the fields v2 left empty that v1 had
  filled are dates it declined to invent: a blank such as "April ____, 2003", "the date of
  the Closing", or a term counted from a first purchase order. v1's dates there were made
  up. One given for a blank counts as reported where the lawyers marked nothing; the grader
  cannot check the others, so it counts them as found.
- **v3** counted the notice that ends a month-to-month continuation as a renewal notice and
  not as termination for convenience, and kept permission to assign the contract to a buyer
  out of change of control. It also asked for no expiration date when the term is counted
  from an undated event: the model then dropped three dates that follow from a stated
  effective date and a fixed term, and still guessed the one date the rule was written for.
- **v4** keeps v3's wording for renewal notice, termination for convenience and change of
  control, and returns expiration date and auto-renewal to v2's wording. Every line of it
  had already been run on the development set, and the test set was run only once v4 was
  fixed.

### Confirmation on the test set

Runs 6 and 7 use v4; runs 4 and 5 used v1 with the same grounding fixes. Where the two runs
of a prompt differ, the table gives the range.

| field | labelled | precision, v1 → v4 | recall, v1 → v4 | value correct, v4 (95% interval) | quote on lawyers' span, v4 |
|---|---:|---|---|---|---|
| agreement_date | 28 | 0.93-0.97 → 0.96-0.97 | 1.00 → 0.96-1.00 | 25/28, 26/28 (0.73-0.98) | 0.93 |
| effective_date | 23 | 0.81 → 0.82-0.84 | 0.74 → 0.70-0.78 | 14/18 (0.55-0.91) | 0.72-0.88 |
| expiration_date | 21 | 0.87 → 0.86-0.87 | 0.62 → 0.57-0.62 | - | 0.85-1.00 |
| governing_law | 24 | 0.96 → 0.96-1.00 | 1.00 → 1.00 | 24/24 (0.86-1.00) | 0.96 |
| auto_renewal | 5 | 0.56-0.62 → 0.80-1.00 | 1.00 → 0.80 | - | 1.00 |
| renewal_notice_days | 4 | 0.50 → 0.67 | 1.00 → 1.00 | 4/4 (0.51-1.00) | 1.00 |
| termination_for_convenience | 8 | 0.70-0.73 → 0.73 | 0.88-1.00 → 1.00 | - | 1.00 |
| anti_assignment | 21 | 0.87-0.95 → 0.95 | 0.95 → 0.95-1.00 | - | 0.95 |
| change_of_control | 4 | 0.40 → 0.44-0.57 | 1.00 → 1.00 | - | 0.75-1.00 |
| non_compete | 10 | 1.00 → 1.00 | 0.90 → 0.90 | - | 0.78-0.89 |
| exclusivity | 9 | 0.69-0.80 → 0.69-0.82 | 0.89-1.00 → 1.00 | - | 0.78-0.89 |
| liability_cap | 13 | 0.73-0.78 → 0.78-0.86 | 0.54-0.62 → 0.46-0.54 | - | 0.83-1.00 |

Both v4 runs report fewer fields the lawyers did not mark than both v1 runs, 24 and 20
against 31 and 34, while two runs of one prompt differ by 3 or 4. Labelled fields not found
stay at 24 and 24, against 24 and 21. The drop is where the tuning aimed: auto-renewal,
renewal notice and change of control. In both v4 runs all 30 contracts finished without an
error, 6 used the excerpt path, 7 and 6 needed the retry (9 and 8 with v1), and 3 and 2 of
the 360 values were withheld as unverified; 67 of 67 and 63 of 63 extracted parties are ones
the lawyers named. Run 6 cost $0.26 with nothing of the new prompt in the cache, run 7 cost
$0.16, and the median contract takes 3.6 to 3.7 s.

Retrieval puts a labelled passage among the top 3 chunks for 162 of 201 labelled fields
(0.81) and among the top 8 for 181 (0.90). Dates rank lowest, with 24 of 29 agreement dates
and 16 of 23 effective dates in the top 8. That matters less than it seems: a long contract
always goes to the model with its first 4000 characters, where dates are usually stated.

### Another provider

`claude-haiku-5-5` ran v4 twice on the test set, with the prompt as tuned for
`gpt-5.4-mini`. Per field, each cell gives the two runs, against gpt-5.4-mini's runs 6 and 7:

| field | wrong finds, gpt-5.4-mini | wrong finds, haiku | misses, gpt-5.4-mini | misses, haiku |
|---|---|---|---|---|
| agreement_date | 1, 1 | 0, 0 | 0, 1 | 2, 2 |
| effective_date | 4, 3 | 1, 1 | 5, 7 | 6, 5 |
| expiration_date | 2, 2 | 1, 1 | 9, 8 | 9, 9 |
| governing_law | 1, 0 | 0, 0 | 0, 0 | 0, 0 |
| renewal_notice_days | 2, 2 | 0, 0 | 0, 0 | 0, 0 |
| auto_renewal | 0, 1 | 1, 0 | 1, 1 | 1, 1 |
| termination_for_convenience | 3, 3 | 4, 3 | 0, 0 | 0, 0 |
| anti_assignment | 1, 1 | 0, 0 | 1, 0 | 1, 1 |
| change_of_control | 5, 3 | 2, 2 | 0, 0 | 0, 0 |
| non_compete | 0, 0 | 0, 0 | 1, 1 | 1, 1 |
| exclusivity | 4, 2 | 3, 2 | 0, 0 | 0, 0 |
| liability_cap | 1, 2 | 1, 1 | 7, 6 | 7, 7 |
| all fields | 24, 20 | 13, 10 | 24, 24 | 27, 26 |

- **Haiku keeps to the definitions more closely.** Ten of gpt-5.4-mini's wrong finds come
  back in both of its runs and in neither Haiku run. Among them: a notice to agree or
  negotiate an extension reported as a renewal notice (Accelerated Technologies, ChipMOS) and
  an effective date for a contract that is only "dated as of" a date (HC2, Spôk), both of
  which v4's definitions exclude, and a date made up where the contract leaves it blank
  (Soupman). Haiku has one wrong find of its own in both runs: a sentence on how to send a
  notice, taken as termination for convenience (PC Quote).
- **Leaving a date out can be right.** Soupman's contract leaves its date blank ("______
  day of ______________, 2015"). Haiku left it out in both runs, while gpt-5.4-mini gave
  1 January 2015 in one run and 14 August 2015 in the other. Until `6078796` the grader
  counted those dates as found and leaving the date out as a miss. Of Haiku's two
  agreement-date misses, West Pharmaceutical's parties signed on different days, and
  gpt-5.4-mini gave the date the lawyers did not mark; Thrivent's is a real miss, which
  gpt-5.4-mini also made in one run.
- **Grounding let the invented dates through.** It checked that a date's quote contained
  the year, not the day and month, so a made-up day in the right year passed. It now
  withholds both ([grounding bugs](#grounding-bugs-the-runs-found)).
- **Cost and time.** Haiku's quotes are shorter, about 125 characters on average against
  200, yet it bills about four times the output tokens: 84 thousand per run against
  20 thousand. Its median contract takes 11.5 to 11.9 s against 3.6 to 3.7 s, and a run
  costs $0.08 against $0.16 to $0.26. Its first reply was cut short for one contract in one
  run and two in the other; the retry returned a complete reply each time. The tokens of the
  cut replies are not in the cost: these runs predate 0.2.3, which counts them.
- **Gemini** is supported and its adapter is tested against mocked API responses, but it
  was not measured. On 30 November 2026 the extraction jobs given to a free-tier key failed
  with 503 (high demand) or 504 after 60 s, both with `gemini-3.5-flash`, which Google now
  routes to `gemini-3.6-flash`, and with `gemini-3.8-flash`.

### What the failures show

- **Expiration date.** The 8 misses are the same contracts in all four runs of both
  prompts, and none of their term clauses states a calendar end date: the term is
  indefinite, is tied to an event, or is redacted. The field is null by definition then;
  CUAD marks the term clause anyway. For the same reason the grader cannot check a date
  worked out from a term, so a guessed date counts as found.
- **Liability cap.** The misses that recur in every run are clauses that exclude kinds of
  damages, such as indirect or consequential damages, or that grant an indemnity, rather
  than ones that cap an amount. CUAD files those under cap on liability; this field asks
  for a cap.
- **Clause precision** improved but is still the weakest area: 60 and 62 of the 74 clause
  findings in the v4 runs are ones the lawyers marked. Extensions that need both parties to
  agree, reported as auto-renewal for four contracts with v1, are left out by v4, except
  once in one run. Some of what remains are real clauses the labels miss, such as a right
  to be the "exclusive automotive sponsor". Others are the model reading past a definition:
  a deadline to negotiate an extension taken as a renewal notice, termination "by agreement
  in writing" taken as termination for convenience, a right to assign to a merger successor
  taken as change of control, and a section heading quoted as the evidence for one.
- **Dates.** v4 no longer gives a signing date as the agreement date of a contract that
  states the date it is made (Gridiron). The two wrong agreement dates left are contracts
  signed on different days, where the lawyers marked one signing date: the model gave the
  other party's (West Pharmaceutical) or the date the schedule says it is made as of
  (Cardlytics). Effective dates are reported where a contract is only "dated as of" a date
  and the lawyers marked none, and missed where the contract defines the date by an event
  and states it elsewhere; the model then leaves it out, or quotes the definition, which
  states no date, so grounding withholds the value.
- **Quotes across a page break.** EDGAR texts carry page footers in the middle of
  sentences, and a quote copied across one is not contiguous in the text. v4 asks for the
  part on one side of the break, but that has not settled it: Teardrop Golf's anti-assignment
  clause, which crosses one, was refused in three of the five v1 runs and in one of the two
  v4 runs.
- **Grounding also catches the model.** A quote that named the wrong grantor ("TPC grants
  to TPC the exclusive right") was refused, and an effective date of 2006 read from a text
  that says "May 3, 200ri" was withheld for a person to check.

## Limits

- 30 test contracts give wide intervals; the report prints them. Fields that few contracts
  contain (change of control, notice periods) rest on a handful of cases.
- Lawyers' labels are not exhaustive, so some "false positives" are clauses they did not
  mark, and some labels read a category more broadly than the field's definition: CUAD
  counts "may negotiate for an extension" as a renewal term and damage exclusions as a cap
  on liability. Read the failures before trusting a precision figure.
- Runs of the same prompt differ by 3 to 6% of field outcomes, which is why the tables give
  ranges and why prompt versions were compared contract by contract, not by totals.
- Grounding checks that a quote states its date, not that it is the date the field asks
  for: runs 3 and 5 gave Soupman's filing date, quoted from an EDGAR page footer. The grader
  cannot check a date the lawyers define by an event rather than write out ("the date of the
  Closing"), so it counts any date given there as found.
- The prompt was tuned on the development set only, and the test set was run with v4 once
  it was fixed. The grounding fixes in `17463a2` came from reading failures on the test
  contracts; they are general rules with their own unit tests, but a fresh sample from the
  test split would confirm them without that bias.
