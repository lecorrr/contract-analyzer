# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/).

## [0.2.4] - 2026-12-01

### Fixed

- Gemini answers a used-up quota, such as the free tier's daily limit, with a 429 like a
  passing rate limit, so a run was retried for minutes on a call Google had refused for
  hours. A 429 that asks for a wait of more than five minutes now fails the run at once,
  with Google's message.
- The embedding adapters had their own copy of the error mapping, which retried every 429:
  a used-up OpenAI or Gemini quota was retried there for minutes. Chat and embeddings now
  share one mapping, in `provider_errors`, so a used-up quota fails at once on both, and
  embeddings also retry a 408 or an OpenAI 409, as chat does.

## [0.2.3] - 2026-12-01

### Changed

- `GET /v1/usage` counts each model reply of an extraction as one request, as it already
  did for each turn of a question; a whole run used to count as one.

### Fixed

- A model reply that came back unusable (cut off at the token limit, not matching the
  schema, or a refusal) is charged by the provider, but its tokens were dropped with the
  error. They were missing from the cost, from the tenant's monthly budget and from the
  evaluation's cost, and a run that failed twice recorded nothing. The tokens of every reply
  are now recorded as it arrives, so a failed or retried run is charged in full.

## [0.2.2] - 2026-11-30

### Added

- `python -m evals.regrade` grades saved results again with the current graders, from the
  values each run recorded.

### Fixed

- The grader read the lawyers' dates with patterns of its own, which missed forms they use,
  such as "20t h day of November, 2018" and "July 11 , 2006", so those values went
  unchecked. It now reads them the way grounding reads a quote; a numeric date counts in
  either order.
- A date the lawyers marked where the contract leaves it blank ("April ____, 2003") counted
  as labelled, so a date made up for it was graded as found and leaving it out as a miss. It
  now counts as not marked. The result files are graded again and both READMEs updated: in
  the provider comparison, each gpt-5.4-mini run has one more wrong find and each Haiku run
  one miss fewer.

## [0.2.1] - 2026-11-30

### Fixed

- An agreement or effective date was accepted when its quote contained the right year, so
  the model could fill in a day and month that the contract leaves blank, as in "this
  ______ day of ______________, 2015". The quote must now state the whole date. On the
  stored replies of every evaluation run this withholds 38 dates from 7 contracts, each a
  blank day, and no date that a contract states. An expiration date may still follow from
  a start date and a term.

## [0.2.0] - 2026-11-30

### Added

- Evaluation results in `evals/results/`: seven extraction runs on the test set and four on
  the development set, one per prompt version, with `gpt-5.4-mini`; two test-set runs with
  `claude-haiku-5-5`; and a retrieval run. Both READMEs summarize them, compare the two
  providers and say what the failures show.
- A development set of 50 CUAD contracts outside the test split, for tuning prompts
  (`make eval SET=dev`); result files and reports name the set they come from.
- `WORKER_JOB_DEADLINE_S` (default 840 s): a contract job that runs longer is stopped and
  recorded as failed.
- `make eval PROVIDER=anthropic` (or `gemini`) evaluates another provider's model, and
  `CONCURRENCY=1` sends one contract at a time, for a key with a low rate limit.

### Changed

- The default Gemini model is `gemini-3.8-flash`. Google deprecated `gemini-3.5-flash` in
  October 2026 and routes its requests to `gemini-3.6-flash`; the cost table lists both.

- Extraction prompt `extraction-v4`, revised three times on the development set.
  Field definitions say what does not count where the model over-reported: an extension
  both parties must agree to is not auto-renewal; a notice asking for an extension is not
  notice to stop a renewal; termination by mutual agreement, for a breach or on an event,
  or by a notice that stops a renewal, is not termination for convenience; a clause that
  only binds successors and assigns is not anti-assignment; and permission to assign to a
  buyer is not change of control. The notice that ends a contract continuing after its
  initial term counts as notice to stop a renewal. The agreement date is the date the
  contract is made as of, and a date defined by an event is given only where the contract
  states it. Quotes come from the clause that states the term, not a heading or recital,
  and stop at a page break.
- Evaluation results keep every model reply, with the quotes grounding rejected and why,
  and each grade's value and quote next to the lawyers' text.

### Fixed

- A date quoted on its own, such as "June 25, 2014", is accepted as evidence. A quote too
  short to check is reported as too short rather than as missing from the contract, so the
  retry can correct it.
- A party name with a legal form its quote leaves out, such as "Centrack International,
  Inc.", is no longer rejected.
- `make` targets ignore a global `PYTHONPATH`, such as the one a sourced ROS 2 setup sets.
- A date written with a two-digit year, such as "11/4/10", is no longer rejected for not
  containing its year.
- Request bodies are capped as they arrive, before the API key is checked: 1 MiB, and the
  upload limit on the upload route. FastAPI read a whole body before authentication, and
  spooled an upload to disk without a limit.
- A contract job that overruns or is cut short on every try is recorded as failed, so the
  contract can be extracted again; it used to stay processing for good.
- A damaged DOCX or PDF is refused as unreadable with a 400 instead of failing with a 500.
- A section heading alone is no longer accepted as the evidence for a clause.
- Deleting a contract again removes the search vectors that a failed first delete left.
- Extraction with Gemini failed with HTTP 400. The SDK converted the reply schema to
  Gemini's OpenAPI-style schema, which has no `additionalProperties`; the schema is now sent
  as JSON Schema.
- The embedding cache was shared between tenants. A tenant was not billed for a text that
  another tenant had embedded, and could tell from its bill that the text had been seen.
  Cache keys now include the tenant, as the architecture notes already said. Entries
  written before the change are no longer read and expire on their own.

## [0.1.0] - 2026-11-28

### Added

- Contract upload (PDF, DOCX, text) with background indexing and extraction of 13 key terms.
- Grounding of every extracted value against a quote from the contract, with one retry.
- OpenAI, Anthropic and Gemini chat adapters with structured output and tool calling;
  re-running an extraction with another provider.
- Hybrid retrieval in Qdrant (dense and BM25 sparse vectors, RRF fusion).
- Question answering with tools, citations and Server-Sent Events streaming.
- Multi-tenancy with PostgreSQL row-level security, scoped API keys, rate limits and
  monthly budgets.
- Signed webhooks for finished and failed extractions, with an outbox and retries.
- Reviewer corrections and their export as evaluation cases.
- MCP server over the REST API.
- Evaluation on the CUAD test split with code graders.
- Docker image, Compose stack and CI with real PostgreSQL, Redis and Qdrant.
- `make smoke`: an end-to-end check of every component of a running stack.
