"""Run the evaluation on real contracts with a real provider.

    uv run python -m evals.run extraction --provider gemini --limit 30
    uv run python -m evals.run retrieval

Provider keys and model names come from the same environment variables as the service.
Results go to evals/results as JSONL, one row per contract (extraction) or per labelled
field (retrieval); the summary is printed and can be rebuilt with `python -m evals.report`.
"""

import argparse
import asyncio
import json
import sys
import time
import uuid
import warnings
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from qdrant_client import AsyncQdrantClient

from contract_analyzer.container import ProviderClients, build_chat_models, build_embedder
from contract_analyzer.core.chunking import split_into_chunks
from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.prompts import EXTRACTION_PROMPT_VERSION
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import FIELD_SPECS, TermsPayload, ground_terms
from contract_analyzer.core.usage import Usage
from contract_analyzer.embeddings.types import Embedder
from contract_analyzer.llm.pricing import cost_usd
from contract_analyzer.llm.types import (
    ChatModel,
    Message,
    StreamEvent,
    Structured,
    ToolChoice,
    ToolSpec,
)
from contract_analyzer.search.index import ContractIndex
from contract_analyzer.services.extraction import ExcerptFinder, ExtractionLimits, extract_terms
from contract_analyzer.services.retrieval import ChunkInput, Retriever, excerpt_finder
from contract_analyzer.settings import ProviderSettings
from evals.cuad import DEFAULT_DATA, DEFAULT_MANIFEST, Case, load_cases, load_dev_cases
from evals.graders import grade_case, party_matches
from evals.report import summarize

RESULTS = Path(__file__).with_name("results")
EVAL_TENANT = uuid.uuid5(uuid.NAMESPACE_URL, "contract-analyzer/evals")
RECALL_AT = (3, 8)


@dataclass(frozen=True, slots=True)
class IndexedContract:
    contract_id: uuid.UUID
    spans: dict[uuid.UUID, Span]
    embedding_tokens: int


@dataclass
class _TokenCount:
    total: int = 0

    async def add(self, tokens: int) -> None:
        self.total += tokens


@dataclass
class _UsageCount:
    total: Usage = field(default_factory=Usage)

    async def add(self, usage: Usage) -> None:
        self.total += usage


async def run_extraction(
    cases: Sequence[Case],
    chat: ChatModel,
    embedder: Embedder,
    limits: ExtractionLimits,
    concurrency: int = 3,
) -> list[dict[str, Any]]:
    retriever = await in_memory_retriever(embedder)
    semaphore = asyncio.Semaphore(concurrency)

    async def one(case: Case) -> dict[str, Any]:
        async with semaphore:
            return await _extract_case(case, chat, retriever, limits)

    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(one(case)) for case in cases]
    return [task.result() for task in tasks]


async def run_retrieval(cases: Sequence[Case], embedder: Embedder) -> list[dict[str, Any]]:
    """Recall@k: does a top-k passage overlap a passage the lawyers marked for the field?"""
    retriever = await in_memory_retriever(embedder)
    rows = []
    for case in cases:
        indexed = await index_contract(case, retriever)
        for spec in FIELD_SPECS:
            labels = [Span(gold.start, gold.end) for gold in case.gold[spec.name]]
            if not labels:
                continue
            result = await retriever.search(
                EVAL_TENANT,
                spec.search_query,
                contract_ids=[indexed.contract_id],
                limit=max(RECALL_AT),
            )
            passages = [indexed.spans[hit.chunk_id] for hit in result.hits]
            row: dict[str, Any] = {
                "kind": "retrieval",
                "title": case.title,
                "field": spec.name,
                "embedder": embedder.model,
            }
            for k in RECALL_AT:
                row[f"recall@{k}"] = any(
                    p.overlaps(label) for p in passages[:k] for label in labels
                )
            rows.append(row)
    return rows


async def in_memory_retriever(embedder: Embedder) -> Retriever:
    index = ContractIndex(AsyncQdrantClient(location=":memory:"), "evaluation")
    await index.ensure_collection(embedder.dimensions)
    return Retriever(embedder, index)


async def index_contract(case: Case, retriever: Retriever) -> IndexedContract:
    """Chunk and index one contract the way the worker does."""
    contract_id = uuid.uuid5(EVAL_TENANT, case.title)
    chunks = split_into_chunks(case.text)
    ids = [uuid.uuid5(contract_id, str(chunk.ordinal)) for chunk in chunks]
    inputs = [
        ChunkInput(chunk_id, chunk.ordinal, chunk.section, case.text[chunk.start : chunk.end])
        for chunk_id, chunk in zip(ids, chunks, strict=True)
    ]
    tokens = await retriever.index_contract(EVAL_TENANT, contract_id, case.title, inputs)
    spans = {chunk_id: Span(c.start, c.end) for chunk_id, c in zip(ids, chunks, strict=True)}
    return IndexedContract(contract_id, spans, tokens)


async def _extract_case(
    case: Case, chat: ChatModel, retriever: Retriever, limits: ExtractionLimits
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "extraction",
        "title": case.title,
        "provider": chat.provider,
        "model": chat.model,
        "prompt_version": EXTRACTION_PROMPT_VERSION,
    }
    recorder = _RecordingChat(chat)
    embedding = _TokenCount()
    spent = _UsageCount()
    started = time.perf_counter()
    try:
        outcome = await extract_terms(
            case.text,
            recorder,
            max_input_tokens=limits.max_input_tokens,
            max_output_tokens=limits.max_output_tokens,
            find_excerpts=_indexing_excerpt_finder(case, retriever, embedding),
            on_usage=spent.add,
        )
    except ProviderError as e:
        failed = {
            "error": f"{type(e).__name__}: {e}",
            "latency_ms": _elapsed_ms(started),
            "replies": [_reply_record(reply, case.text) for reply in recorder.replies],
        }
        return row | _cost(chat.model, spent.total) | failed
    matched, extracted = party_matches(case, outcome.terms)
    finished = {
        "strategy": outcome.strategy.value,
        "attempts": outcome.attempts,
        "latency_ms": _elapsed_ms(started),
        "embedding_tokens": embedding.total,
        "unverified": sorted({issue.field for issue in outcome.unverified}),
        "parties_matched": matched,
        "parties_extracted": extracted,
        "replies": [_reply_record(reply, case.text) for reply in recorder.replies],
        "grades": [asdict(grade) for grade in grade_case(case, outcome.terms)],
    }
    return row | _cost(chat.model, outcome.usage) | finished


class _RecordingChat:
    """Passes calls through to a chat model and keeps every structured reply it returns."""

    def __init__(self, chat: ChatModel) -> None:
        self.provider = chat.provider
        self.model = chat.model
        self.replies: list[BaseModel | ProviderOutputError] = []
        self._chat = chat

    async def generate_structured[M: BaseModel](
        self,
        *,
        system: str,
        messages: Sequence[Message],
        schema: type[M],
        max_output_tokens: int,
    ) -> Structured[M]:
        try:
            reply = await self._chat.generate_structured(
                system=system,
                messages=messages,
                schema=schema,
                max_output_tokens=max_output_tokens,
            )
        except ProviderOutputError as e:
            self.replies.append(e)
            raise
        self.replies.append(reply.value)
        return reply

    def stream_turn(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        return self._chat.stream_turn(
            system=system,
            messages=messages,
            tools=tools,
            max_output_tokens=max_output_tokens,
            tool_choice=tool_choice,
        )


def _reply_record(reply: BaseModel | ProviderOutputError, text: str) -> dict[str, Any]:
    """One reply as the model sent it, with the quotes grounding rejected, or why it was invalid."""
    if isinstance(reply, ProviderOutputError):
        return {"invalid": str(reply)}
    if not isinstance(reply, TermsPayload):
        raise TypeError(f"expected a TermsPayload reply, got {type(reply).__name__}")
    issues = [asdict(issue) for issue in ground_terms(reply, text).issues]
    return {"payload": reply.model_dump(mode="json"), "issues": issues}


def _indexing_excerpt_finder(
    case: Case, retriever: Retriever, embedding: _TokenCount
) -> ExcerptFinder:
    """Index the contract only when the extractor asks for excerpts, as it does for long ones."""

    async def find(queries: Sequence[str]) -> list[Span]:
        indexed = await index_contract(case, retriever)
        await embedding.add(indexed.embedding_tokens)
        search = excerpt_finder(
            retriever, EVAL_TENANT, indexed.contract_id, indexed.spans, on_tokens=embedding.add
        )
        return await search(queries)

    return find


def _cost(model: str, usage: Usage) -> dict[str, Any]:
    cost = cost_usd(model, usage)
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "cost_usd": float(cost) if cost is not None else None,
    }


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


async def _run(args: argparse.Namespace) -> Path:
    settings = ProviderSettings()
    if args.set == "dev":
        cases = load_dev_cases(args.data, limit=args.limit)
    else:
        cases = load_cases(args.data, args.manifest, args.limit)
    async with AsyncExitStack() as stack:
        clients = ProviderClients(settings, stack)
        embedder = build_embedder(settings, clients)
        if args.mode == "retrieval":
            rows = await run_retrieval(cases, embedder)
            name = embedder.model
        else:
            provider = args.provider or settings.llm_provider.value
            models = build_chat_models(settings, clients)
            if provider not in models:
                raise SystemExit(f"no API key for {provider}: set {provider.upper()}_API_KEY")
            chat = models[provider]
            limits = ExtractionLimits(
                settings.extraction_max_input_tokens, settings.extraction_max_output_tokens
            )
            rows = await run_extraction(cases, chat, embedder, limits, args.concurrency)
            name = f"{provider}-{chat.model}"
    rows = [row | {"set": args.set} for row in rows]
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    results: Path = args.output
    output = results / f"{stamp}-{args.set}-{args.mode}-{name}.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(summarize(rows))
    return output


def _at_least_one(value: str) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {value!r}") from None
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more, got {number}")
    return number


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.run", description=__doc__)
    parser.add_argument("mode", choices=["extraction", "retrieval"])
    parser.add_argument(
        "--set",
        choices=["test", "dev"],
        default="test",
        help="test: the 30 contracts of the manifest; dev: the development set for tuning",
    )
    parser.add_argument("--provider", choices=["openai", "anthropic", "gemini"])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--limit", type=_at_least_one)
    parser.add_argument("--concurrency", type=_at_least_one, default=3)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    if not args.data.exists():
        parser.error(f"{args.data} not found; run `make eval-data` first")
    # The in-memory Qdrant ignores payload indexes and says so; the evaluation does not need them.
    warnings.filterwarnings("ignore", "Payload indexes have no effect", UserWarning)
    output = asyncio.run(_run(args))
    print(f"\nresults: {output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
