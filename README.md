# contract-analyzer

[![CI](https://github.com/lecorrr/contract-analyzer/actions/workflows/ci.yml/badge.svg)](https://github.com/lecorrr/contract-analyzer/actions/workflows/ci.yml)

A multi-tenant API that extracts key terms from commercial contracts with an LLM and keeps
only what it can verify: every value comes with a quote, and a value whose quote is not in
the document is reported as unverified instead of found. It also answers questions across
a tenant's contracts, streaming the answer with numbered citations, and tells clients when
an extraction is done through signed webhooks.

- PDF, DOCX and text uploads; indexing and extraction run in a background worker.
- 13 fields: parties, agreement, effective and expiration dates, governing law, auto-renewal
  and its notice period, termination for convenience, anti-assignment, change of control,
  non-compete, exclusivity, liability cap.
- OpenAI, Anthropic and Gemini through their official SDKs with structured output. Any
  extraction can be re-run with another provider and the runs compared.
- Hybrid retrieval in Qdrant (embeddings plus BM25 sparse vectors, fused with RRF) for long
  contracts and for the question assistant.
- Questions answered by a bounded tool-calling loop, streamed as Server-Sent Events.
- PostgreSQL row-level security per tenant, scoped API keys, rate limits, monthly cost budgets.
- Webhooks signed per [Standard Webhooks](https://www.standardwebhooks.com/), delivered from
  an outbox with retries.
- An [MCP](https://modelcontextprotocol.io) server that exposes the API to MCP clients.
- An evaluation on [CUAD](https://www.atticusprojectai.org/cuad), contracts labelled by
  lawyers, graded by code.

## How it works

```mermaid
flowchart LR
    client[Client or MCP server] -->|REST, SSE| api[API: FastAPI]
    api --> pg[(PostgreSQL)]
    api -->|jobs| redis[(Redis)]
    redis --> worker[Worker: arq]
    worker --> pg
    worker --> qdrant[(Qdrant)]
    api --> qdrant
    api --> llm[OpenAI, Anthropic, Gemini]
    worker --> llm
    worker -->|signed webhooks| receiver[Client endpoint]
```

An upload is parsed in the API, stored, and queued. The worker splits the text along its
headings, indexes the chunks, and asks the model for the terms: the whole contract when it
fits the token budget, otherwise the first page plus the passages retrieved for each field.
Each answer is checked against the text before it is saved. [ARCHITECTURE.md](ARCHITECTURE.md)
covers the modules, the data flow, tenant isolation and the threat model.

## Quick start

Needs Docker with Compose and an OpenAI or Gemini API key. Embeddings need one of those two;
an Anthropic key can be added for comparing extractions.

```sh
make env      # writes .env with generated passwords and keys; add your provider key to it
make up       # builds the image, starts PostgreSQL, Redis, Qdrant, migrations, API and worker
make smoke    # checks every component end to end against the running stack
```

`make smoke` creates its own tenants and keys, uploads sample contracts as text, DOCX and
PDF (one long enough to need excerpts), and checks extraction against what the samples say,
evidence offsets, search, plain and streamed questions, every provider that has a key,
corrections, signed webhooks, the MCP server, tenant isolation, scopes, rate limits, budgets,
usage, metrics, deletion and key revocation. It prints one line per check and exits non-zero
if any failed; a model reading a sample differently is a warning. A run takes a few minutes
and a few cents of tokens with the default models.

To use the API by hand:

```sh
docker compose run --rm api create-tenant "Acme Legal"      # prints the tenant id
docker compose run --rm api create-key <tenant-id>          # prints the API key, once
export KEY=ca_...
curl -H "Authorization: Bearer $KEY" -F file=@agreement.pdf http://127.0.0.1:8000/v1/contracts
curl -H "Authorization: Bearer $KEY" http://127.0.0.1:8000/v1/contracts/<contract-id>
curl -N -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Which contracts renew automatically, and with how much notice?"}' \
  http://127.0.0.1:8000/v1/questions/stream
```

The OpenAPI reference is served at http://127.0.0.1:8000/docs. `make down` stops the stack
and keeps its data; `docker compose down --volumes` removes the data too.

## API

All `/v1` routes take `Authorization: Bearer <key>`; errors are RFC 9457 problem details
with a machine-readable `code`.

| Route | Scope | |
|---|---|---|
| `POST /v1/contracts` | `contracts:write` | Upload a file (multipart field `file`). The same file again returns the existing contract. |
| `GET /v1/contracts` | `contracts:read` | Newest first, cursor pagination. |
| `GET /v1/contracts/{id}` | `contracts:read` | Status, terms with their evidence, extraction history. |
| `DELETE /v1/contracts/{id}` | `contracts:write` | Deletes the contract and its vectors. |
| `POST /v1/contracts/{id}/extractions` | `contracts:write` | Re-run the extraction, optionally with another provider. |
| `GET /v1/contracts/{id}/extractions` | `contracts:read` | Runs with model, prompt version, tokens and cost. |
| `POST /v1/contracts/{id}/corrections` | `contracts:write` | A reviewer's correction to one field; exported as evaluation cases. |
| `POST /v1/search` | `contracts:read` | Hybrid search over the tenant's contracts. |
| `POST /v1/questions` | `questions:ask` | An answer with citations. |
| `POST /v1/questions/stream` | `questions:ask` | The same as SSE events: `tool`, `delta`, `done`, `error`. |
| `POST, GET /v1/webhooks`, `DELETE /v1/webhooks/{id}` | `webhooks:manage` | Endpoints for `extraction.succeeded` and `extraction.failed`. |
| `GET /v1/webhooks/{id}/deliveries` | `webhooks:manage` | Delivery attempts and their outcome. |
| `GET /v1/usage` | `contracts:read` | This month's tokens and cost against the budget. |
| `GET /health/live`, `/health/ready`, `/metrics` | none | Probes and Prometheus metrics. |

The admin commands (`create-tenant`, `create-key`, `revoke-key`, `export-corrections`) are
subcommands of `contract-analyzer`; `contract-analyzer --help` lists them.

### MCP

`contract-analyzer-mcp` is a stdio MCP server with the tools `list_contracts`,
`get_contract`, `search_contracts` and `ask`. It calls the REST API with a key, so it has
exactly that key's scopes:

```json
{
  "mcpServers": {
    "contracts": {
      "command": "uvx",
      "args": ["--from", "git+https://github.com/lecorrr/contract-analyzer", "contract-analyzer-mcp"],
      "env": {
        "CONTRACT_ANALYZER_URL": "http://127.0.0.1:8000",
        "CONTRACT_ANALYZER_API_KEY": "ca_..."
      }
    }
  }
}
```

## Configuration

Settings come from environment variables or `.env`, and are validated at startup;
[.env.example](.env.example) lists them with their defaults.

| Variable | |
|---|---|
| `LLM_PROVIDER`, `EMBEDDING_PROVIDER` | `openai`, `anthropic` or `gemini` (embeddings: `openai` or `gemini`). Stored vectors come from the embedding model, so changing it later needs a new `QDRANT_COLLECTION` and the contracts processed again. |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY` | Each key that is set makes that provider available. |
| `DATABASE_URL`, `MIGRATIONS_DATABASE_URL` | The application role and the schema owner (see `deploy/postgres/roles.sql`). |
| `REDIS_URL`, `QDRANT_URL` | Job queue, cache and rate limits; vector index. |
| `WEBHOOK_SECRET_KEY` | 32 bytes, base64; encrypts webhook signing secrets at rest. |
| `EXTRACTION_MAX_INPUT_TOKENS` | Contracts above this are sent as excerpts (default 24000). |
| `RATE_LIMIT_PER_MINUTE`, `QUESTION_RATE_LIMIT_PER_MINUTE` | Per API key. |
| `WORKER_JOB_DEADLINE_S` | A contract job that runs longer is stopped and its run marked failed, so it can be run again (default 840, at most 870, under the worker's 900 s limit). |

## Development

Python 3.13 and [uv](https://docs.astral.sh/uv/).

```sh
make install     # dependencies from uv.lock
make services    # PostgreSQL, Redis and Qdrant from compose.yaml, on localhost
make check       # format, lint, import rules, mypy --strict, tests with branch coverage
```

`make check` runs the integration tests against those services, using the passwords in
`.env`. Host ports can be moved with `POSTGRES_PORT`, `REDIS_PORT`, `QDRANT_PORT` and
`API_PORT` in `.env` when something else already listens on them.

The integration tests run against the real PostgreSQL, Redis and Qdrant: they skip when
those are not configured and fail when they are missing in CI. Model providers are replaced
by scripted fakes and by the official SDKs talking to a mocked transport.

```
src/contract_analyzer/
  core/        domain rules: fields, grounding, chunking, prompts, signing; no I/O
  llm/         chat model adapters, pricing
  embeddings/  embedding adapters and cache
  search/      Qdrant index
  db/          models, tenant-scoped sessions, queries
  services/    use cases: upload, processing, questions, webhooks, auth, limits
  api/         HTTP layer
  worker.py    background jobs
  cli.py       entry point
  migrations/  Alembic
evals/         evaluation on CUAD
scripts/smoke/ end-to-end check of a running stack (make smoke)
```

## Evaluation

`evals/` runs the production extraction code on 30 contracts from the CUAD test split and
grades every field against the lawyers' labels: presence (precision and recall), the value
where the label states one unambiguously, and whether the quote points at the passage the
lawyers marked. Retrieval is measured separately as recall@k.

```sh
make eval-data
make eval SET=dev    # tune prompts on 50 contracts outside the test set
make eval            # confirm on the 30 test contracts
uv run python -m evals.run retrieval
```

The extraction prompt was revised three times on the development set, then run twice on
the test set. With `gpt-5.4-mini`, November 2026, the first prompt against the revised one:

| measure | v1, run 4 | v1, run 5 | v4, run 6 | v4, run 7 |
|---|---|---|---|---|
| Party names the lawyers also named | 67 of 67 | 67 of 68 | 67 of 67 | 63 of 63 |
| Governing law, correct value | 24 of 24 | 24 of 24 | 24 of 24 | 24 of 24 |
| Agreement date, correct value | 25 of 28 | 25 of 28 | 26 of 28 | 25 of 28 |
| Effective date, correct value | 15 of 18 | 15 of 18 | 14 of 18 | 14 of 18 |
| Notice period, correct value | 4 of 4 | 4 of 4 | 4 of 4 | 4 of 4 |
| Labelled clauses found | 60 of 70 | 63 of 70 | 60 of 70 | 62 of 70 |
| Clause findings the lawyers also marked | 60 of 78 | 63 of 85 | 60 of 74 | 62 of 74 |
| Fields reported where the lawyers marked nothing | 31 | 34 | 24 | 20 |

The same v4 prompt with Anthropic's `claude-haiku-5-5`, also run twice on the test set:

| measure | gpt-5.4-mini, runs 6 and 7 | claude-haiku-5-5, two runs |
|---|---|---|
| Fields reported where the lawyers marked nothing | 24 and 20 | 13 and 10 |
| Labelled fields not found | 24 and 24 | 27 and 26 |
| Clause findings the lawyers also marked | 60 and 62 of 74 | 60 of 71 and 60 of 68 |
| Agreement date, correct value | 26 and 25 of 28 | 25 and 25 of 28 |
| Effective date, correct value | 14 and 14 of 18 | 15 and 16 of 18 |
| Median time per contract | 3.6 and 3.7 s | 11.9 and 11.5 s |
| Cost of the 30 contracts | $0.26 and $0.16 | $0.08 and $0.08 |

Haiku reports less and misses a little more, at half to a third of the cost and three times
the time. One of its misses is a date it left out where the parties signed on different days.
The comparison also showed two bugs around a date the contract leaves blank: grounding let a
made-up day through, as it checked only the year (fixed in 0.2.1), and the grader counted
such a date as found and leaving it out as a miss (fixed in 0.2.2; the tables are graded
again). The prompt was tuned with gpt-5.4-mini. Gemini is supported and its adapter is tested
against mocked API responses, but it was not measured: on 30 November 2026 its free tier
answered with 503 (high demand) or timed out.

Retrieval puts a labelled passage in the top 8 chunks for 181 of 201 labelled fields.
[evals/README.md](evals/README.md) explains the graders and has every field with its
interval, how the prompt was tuned, how the providers differ, what the failures show, and
the grounding bugs the runs found.

## License

The code is under the [MIT license](LICENSE). CUAD is by The Atticus Project under
CC BY 4.0; it is downloaded for evaluation and not part of this repository.
