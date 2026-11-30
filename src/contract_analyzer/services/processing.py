import logging
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.chunking import split_into_chunks
from contract_analyzer.core.enums import ContractStatus, UsageKind, WebhookEvent
from contract_analyzer.core.errors import InvalidInputError, ServiceUnavailableError
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import scalar_findings
from contract_analyzer.core.usage import Usage
from contract_analyzer.db import contracts as contracts_db
from contract_analyzer.db.contracts import ExtractionResult
from contract_analyzer.db.models import Contract, ContractChunk
from contract_analyzer.db.session import tenant_session
from contract_analyzer.llm.pricing import cost_usd
from contract_analyzer.llm.types import ChatModel
from contract_analyzer.metrics import EXTRACTED_FIELDS
from contract_analyzer.services.extraction import ExcerptFinder, ExtractionLimits, extract_terms
from contract_analyzer.services.jobs import DELIVER_WEBHOOK, JobQueue
from contract_analyzer.services.retrieval import ChunkInput, Retriever, excerpt_finder
from contract_analyzer.services.usage import (
    check_budget,
    record_embedding_usage,
    record_usage_now,
)
from contract_analyzer.services.webhooks import queue_event

logger = logging.getLogger(__name__)


class ContractProcessor:
    """The background work on a contract: chunk, index, extract, then notify."""

    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        retriever: Retriever,
        chat_models: Mapping[str, ChatModel],
        queue: JobQueue,
        limits: ExtractionLimits,
        clock: Callable[[], datetime],
    ) -> None:
        self._sessionmaker = sessionmaker
        self._retriever = retriever
        self._chat_models = chat_models
        self._queue = queue
        self._limits = limits
        self._clock = clock

    async def process(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID, extraction_id: uuid.UUID
    ) -> None:
        """Index a new contract, then extract its terms. Safe to run again after a crash."""
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            contract = await contracts_db.get_contract(session, contract_id, with_text=True)
            if contract is None:
                return
            await check_budget(session, tenant_id, now=self._clock())
            chunks = await contracts_db.replace_chunks(
                session, tenant_id, contract_id, split_into_chunks(contract.text)
            )
        inputs = [
            ChunkInput(
                chunk.id,
                chunk.ordinal,
                chunk.section,
                contract.text[chunk.char_start : chunk.char_end],
            )
            for chunk in chunks
        ]
        tokens = await self._retriever.index_contract(
            tenant_id, contract_id, contract.title, inputs
        )
        await self._record_embedding(tenant_id, tokens)
        await self._extract(tenant_id, contract, chunks, extraction_id)

    async def extract(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID, extraction_id: uuid.UUID
    ) -> None:
        """Extract terms of an indexed contract again, e.g. with another provider."""
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            contract = await contracts_db.get_contract(session, contract_id, with_text=True)
            if contract is None:
                return
            await check_budget(session, tenant_id, now=self._clock())
            chunks = await contracts_db.list_chunks(session, contract_id)
        await self._extract(tenant_id, contract, chunks, extraction_id)

    async def fail(
        self,
        tenant_id: uuid.UUID,
        contract_id: uuid.UUID,
        extraction_id: uuid.UUID,
        reason: str,
    ) -> None:
        """Record a failed run. A contract that is already ready keeps its earlier terms."""
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            contract = await contracts_db.get_contract(session, contract_id)
            if contract is None:
                return
            await contracts_db.fail_extraction(session, extraction_id, reason)
            status = ContractStatus(contract.status)
            if status is not ContractStatus.READY:
                status = ContractStatus.FAILED
                await contracts_db.set_contract_status(session, contract_id, status, reason)
            deliveries = await queue_event(
                session,
                tenant_id=tenant_id,
                event=WebhookEvent.EXTRACTION_FAILED,
                event_id=extraction_id,
                occurred_at=self._clock(),
                data=_event_data(contract_id, extraction_id, status) | {"error": reason},
            )
        await self._notify(tenant_id, deliveries)

    async def _extract(
        self,
        tenant_id: uuid.UUID,
        contract: Contract,
        chunks: Sequence[ContractChunk],
        extraction_id: uuid.UUID,
    ) -> None:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            extraction = await contracts_db.get_extraction(session, extraction_id)
            if extraction is None:
                return
            await contracts_db.start_extraction(session, extraction_id)
        chat = self._chat_models.get(extraction.provider)
        if chat is None:
            raise InvalidInputError(f"provider {extraction.provider!r} is not configured")

        async def record_reply(usage: Usage) -> None:
            await record_usage_now(
                self._sessionmaker,
                tenant_id,
                kind=UsageKind.EXTRACTION,
                provider=chat.provider,
                model=chat.model,
                usage=usage,
            )

        started = time.perf_counter()
        outcome = await extract_terms(
            contract.text,
            chat,
            max_input_tokens=self._limits.max_input_tokens,
            max_output_tokens=self._limits.max_output_tokens,
            find_excerpts=self._excerpt_finder(tenant_id, contract.id, chunks),
            on_usage=record_reply,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        async with tenant_session(self._sessionmaker, tenant_id) as session:
            await contracts_db.save_terms(
                session,
                tenant_id=tenant_id,
                contract_id=contract.id,
                extraction_id=extraction_id,
                terms=outcome.terms,
            )
            await contracts_db.finish_extraction(
                session,
                extraction_id,
                ExtractionResult(
                    strategy=outcome.strategy,
                    input_tokens=outcome.usage.input_tokens,
                    output_tokens=outcome.usage.output_tokens,
                    cost_usd=cost_usd(chat.model, outcome.usage),
                    latency_ms=latency_ms,
                    unverified_fields=sorted({issue.field for issue in outcome.unverified}),
                ),
            )
            await contracts_db.set_contract_status(session, contract.id, ContractStatus.READY)
            deliveries = await queue_event(
                session,
                tenant_id=tenant_id,
                event=WebhookEvent.EXTRACTION_SUCCEEDED,
                event_id=extraction_id,
                occurred_at=self._clock(),
                data=_event_data(contract.id, extraction_id, ContractStatus.READY),
            )
        for field, finding in scalar_findings(outcome.terms).items():
            EXTRACTED_FIELDS.labels(field, finding.status.value).inc()
        logger.info(
            "extraction %s finished: %s, %d attempt(s), %d unverified field(s)",
            extraction_id,
            outcome.strategy.value,
            outcome.attempts,
            len(outcome.unverified),
            extra={"tenant_id": str(tenant_id), "contract_id": str(contract.id)},
        )
        await self._notify(tenant_id, deliveries)

    def _excerpt_finder(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID, chunks: Sequence[ContractChunk]
    ) -> ExcerptFinder:
        spans = {chunk.id: Span(chunk.char_start, chunk.char_end) for chunk in chunks}

        async def on_tokens(tokens: int) -> None:
            await self._record_embedding(tenant_id, tokens)

        return excerpt_finder(
            self._retriever,
            tenant_id,
            contract_id,
            spans,
            on_tokens=on_tokens,
        )

    async def _record_embedding(self, tenant_id: uuid.UUID, tokens: int) -> None:
        embedder = self._retriever.embedder
        await record_embedding_usage(
            self._sessionmaker,
            tenant_id,
            provider=embedder.provider,
            model=embedder.model,
            tokens=tokens,
        )

    async def _notify(self, tenant_id: uuid.UUID, delivery_ids: Sequence[uuid.UUID]) -> None:
        """Send webhooks right away; the periodic dispatcher covers any that fail to queue."""
        for delivery_id in delivery_ids:
            try:
                await self._queue.enqueue(
                    DELIVER_WEBHOOK,
                    str(tenant_id),
                    str(delivery_id),
                    job_id=f"webhook:{delivery_id}",
                )
            except ServiceUnavailableError:
                logger.warning(
                    "could not queue webhook delivery %s; the dispatcher will", delivery_id
                )


def _event_data(
    contract_id: uuid.UUID, extraction_id: uuid.UUID, status: ContractStatus
) -> dict[str, str]:
    return {
        "contract_id": str(contract_id),
        "extraction_id": str(extraction_id),
        "contract_status": status.value,
    }
