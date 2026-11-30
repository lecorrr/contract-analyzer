# Architecture

## Modules

Dependencies point down this list; `make check` enforces it with import-linter.

| Layer | Module | Owns |
|---|---|---|
| Entry point | `cli` | `api`, `worker`, `migrate` and admin commands |
| Processes | `api`, `worker` | HTTP routes, auth, problem details, SSE; arq jobs and the cron dispatcher |
| Wiring | `container` | Builds clients and services from `Settings`; the only place that knows concrete adapters |
| Use cases | `services` | Upload, processing, extraction, questions, search, webhooks, auth, rate limits, budgets |
| Adapters | `db`, `llm`, `embeddings`, `search` | PostgreSQL, chat models, embedding models, Qdrant. They do not import each other |
| Adapter support | `provider_errors` | The provider SDKs' errors as `ProviderError`, and which are worth retrying, for chat and embeddings alike |
| Domain | `core` | Field definitions, prompts, grounding, chunking, token budgets, BM25, webhook signing. No I/O libraries |

`mcp_server` sits outside the layers and may only call the REST API.

## Flow of a contract

1. **Upload** (API). The request body is capped as it arrives, before the API key is
   checked. The file type is read from its magic bytes, PDF and DOCX are parsed with size
   and zip-bomb limits, a damaged file is refused as unreadable, and the text is
   normalised. The SHA-256 of the file is
   unique per tenant, so a repeated upload returns the first contract. The contract and a
   queued extraction are committed, then `process_contract` is enqueued.
2. **Index** (worker). The text is split along its headings into chunks of about 1500
   characters. Each chunk is embedded with its contract title and section in front, and
   stored in Qdrant with a BM25 sparse vector beside the dense one. Embeddings are cached in
   Redis per tenant, by content hash, so a tenant pays once for a text.
3. **Extract** (worker). A contract within `EXTRACTION_MAX_INPUT_TOKENS` goes to the model
   whole. A longer one is cut to its first 4000 characters plus the passages retrieved for
   each field's query, taken round-robin so every field gets its best passage first. The
   model returns `TermsPayload` as structured output: a value and a verbatim quote per
   field.
4. **Ground**. Each quote is located in the document, ignoring case, punctuation and
   whitespace, with `...` allowed between parts. A quote needs at least 12 letters and
   digits so that it cannot match by chance; a date needs 8, because it often stands alone
   on a line ("May 1, 2000"). The value must agree with its quote (an agreement or effective
   date is written in it in full, with its day and month; a place is named in it; a notice
   period is one it states; a party's name is in it apart from a legal form such as "Inc."
   that the quote leaves out), and a clause is not proved by its section heading alone. An
   expiration date may follow from a start date and a term, so only its quote is checked.
   A field that fails is sent back once with the reason; if it fails again it is stored as
   `unverified`, never as found.
5. **Save and notify**. Terms are stored with the character offsets of their evidence, in
   the same transaction as the webhook outbox rows. `deliver_webhook` sends them at once; a
   cron job every 30 seconds retries what is due (30 s, 2 min, 10 min, 1 h, 6 h).

Transient provider errors (rate limits, timeouts, 5xx) make the job retry with backoff;
anything else fails the extraction and sends `extraction.failed`. So does a job that runs
past `WORKER_JOB_DEADLINE_S` or was cut short on every try, so no contract is left
processing. A quota that is used up is not transient, even when it comes as a 429:
OpenAI's `insufficient_quota`, or a Gemini 429 whose RetryInfo asks for a wait of more than
five minutes, as at the free tier's daily limit, fails the run at once. A contract that was
already processed keeps its previous terms. The tokens of every reply are recorded as it
arrives, in a transaction of their own, including a reply that comes back unusable: the
provider charges for it, so it counts toward the cost and the budget even when the run
fails.

## Questions

`POST /v1/questions` runs a tool loop: the model may call `search_clauses` (hybrid search
over clauses), `find_contracts` (by party, governing law, expiry dates and clause types)
and `get_contract_terms`, at most four calls per step and `ASSISTANT_MAX_STEPS` steps; the
last step must answer without tools. Every passage a tool returns is numbered as a source
(`[S1]`). The response lists the sources the answer cites, any cited id that no tool
returned (`unknown_citations`), and whether the answer is grounded. The streaming route
sends the same run as SSE events.

## Tenant isolation

- The tenant comes from the API key and nowhere else. Ids in paths are looked up within
  that tenant, so another tenant's id answers 404.
- Every database session runs `set_config('app.tenant_id', ..., true)` inside its
  transaction. All tenant tables have row-level security enabled and forced, with a policy
  on that setting. The API and worker connect as `ca_app`, which cannot bypass RLS or change
  the schema; migrations run as `ca_owner`.
- The ORM adds the same tenant filter to every query, so a missing filter is caught before
  the database has to.
- Foreign keys include `tenant_id`, so a row cannot point at another tenant's row.
- Qdrant queries always filter on the tenant; rate-limit and cache keys and background jobs
  carry it too.
- The webhook dispatcher is the one cross-tenant reader. It claims due deliveries through a
  `SECURITY DEFINER` function that returns only ids and tenant ids.

## Decisions

- **Startup is safe to race.** The API and the worker both create the Qdrant collection if
  it is missing; whichever loses accepts the other's.
- **Grounding over trust.** Extraction output is untrusted input. Code accepts a value only
  with a quote it can find, so a reviewer can always see where a value came from.
- **Official SDKs, no agent framework.** Prompts, schemas and tool calls stay in this
  repository and are easy to read. The SDKs supply retries and timeouts; `provider_errors`
  maps their errors to `ProviderError` with a `transient` flag, in one place for the chat
  and embedding adapters, so the two cannot disagree on what is worth retrying.
- **Prompt versions are data.** Each extraction stores its provider, model, prompt version,
  tokens and cost, so runs can be compared and re-run.
- **PostgreSQL is the source of truth.** Text, chunks, terms and the webhook outbox live
  there. Qdrant holds vectors and payloads derived from it.
- **arq on Redis for jobs.** It is async like the rest of the service and small. Jobs are
  idempotent: processing a contract again replaces its chunks and vectors.
- **UUIDv7 keys.** Time-ordered, so inserts stay at the end of the index, and cursors can
  page on `(created_at, id)`.

## Threat model

What is protected: contract text and extracted terms, API keys, webhook signing secrets,
provider keys and the tenant's budget. Trust boundaries: client to API, API and worker to
PostgreSQL, worker to model providers, worker to customer webhook URLs, and model output
into our code.

| Threat | Mitigation |
|---|---|
| One tenant reads another's data | Tenant from the key only; RLS plus ORM filter; composite foreign keys; 404 for foreign ids. Tested per route. |
| Stolen or leaked API key | Keys are stored as SHA-256 hashes, scoped, revocable; usage is rate-limited and budgeted. |
| Instructions hidden in a contract (prompt injection) | Tools are read-only and scoped to the caller's tenant; extraction output must match the schema and be grounded; citations are checked against the sources given. |
| Webhook URL used to reach internal hosts (SSRF) | https only, public hosts only, and the resolved address is checked again before each delivery. |
| Forged webhooks | HMAC-SHA256 signatures with a timestamp; secrets encrypted with AES-256-GCM, bound to their endpoint id. |
| Hostile files | Body cap before authentication, size limit, type from content, decompressed-size limit for DOCX; a damaged file is a 400, not a 500. |
| Cost abuse | Per-key rate limits (GCRA in Redis), a monthly budget checked before model work, token limits on every call, and every reply's tokens counted, unusable ones too. |
| Secrets in logs | Logs carry ids and counts, never contract text, prompts or keys. |

Accepted: webhooks are at least once (receivers deduplicate on `webhook-id`); `/metrics`
has no auth and must not be exposed past the reverse proxy; a missed clause is reported
as absent, which is weaker than a verified absence.

## Extending

- **A new field**: a `FieldSpec` and payload attribute in `core/terms.py`, its check in the
  grounder, a column in `db/models.py` with a migration, the API schema, and its CUAD
  category in `evals/cuad.py`.
- **A new chat provider**: an adapter in `llm/` implementing `ChatModel`, the mapping of its
  errors in `provider_errors.py`, an entry in `ChatProvider` and
  `container.build_chat_models`, and prices in `llm/pricing.py`.
- **A new webhook event**: a `WebhookEvent` value and a `queue_event` call where it happens.

## Operations

- `contract-analyzer migrate` applies migrations as the schema owner, with a 5 s lock
  timeout. Compose runs it before the API and worker start.
- Logs are JSON on stdout with a request id. Prometheus metrics: request and model latency,
  tokens and cost per provider and model, job duration and outcome, extracted fields by
  status, webhook deliveries.
- Back up PostgreSQL and the Qdrant volume. Redis holds the job queue (append-only file on)
  and caches.
