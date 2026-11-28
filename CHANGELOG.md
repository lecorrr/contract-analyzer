# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions
follow [Semantic Versioning](https://semver.org/).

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
