import asyncio
import hashlib
import logging
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.corrections import validate_correction
from contract_analyzer.core.enums import ContractStatus
from contract_analyzer.core.errors import (
    ConflictError,
    InvalidInputError,
    NotFoundError,
    ServiceUnavailableError,
)
from contract_analyzer.core.pagination import Cursor, decode_cursor, encode_cursor
from contract_analyzer.core.prompts import EXTRACTION_PROMPT_VERSION
from contract_analyzer.core.terms import ContractTerms
from contract_analyzer.db import accounts
from contract_analyzer.db import contracts as contracts_db
from contract_analyzer.db.contracts import ChunkText
from contract_analyzer.db.models import Contract, Extraction, TermCorrection
from contract_analyzer.db.session import tenant_session
from contract_analyzer.services.documents import parse_document
from contract_analyzer.services.jobs import EXTRACT_CONTRACT, PROCESS_CONTRACT, JobQueue
from contract_analyzer.services.retrieval import Retriever
from contract_analyzer.services.usage import check_budget, month_start, record_embedding_usage

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Upload:
    contract: Contract
    created: bool


@dataclass(frozen=True, slots=True)
class ContractDetail:
    contract: Contract
    terms: ContractTerms | None
    extractions: list[Extraction]


@dataclass(frozen=True, slots=True)
class ContractPage:
    items: list[Contract]
    next_cursor: str | None


@dataclass(frozen=True, slots=True)
class SearchMatch:
    chunk: ChunkText
    score: float


@dataclass(frozen=True, slots=True)
class UsageReport:
    period_start: datetime
    budget_usd: Decimal | None
    totals: list[accounts.UsageTotal]


class ContractService:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        retriever: Retriever,
        queue: JobQueue,
        models: Mapping[str, str],
        default_provider: str,
        max_upload_bytes: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._sessionmaker = sessionmaker
        self._retriever = retriever
        self._queue = queue
        self._models = models
        self._default_provider = default_provider
        self._max_upload_bytes = max_upload_bytes
        self._clock = clock

    async def upload(self, tenant_id: uuid.UUID, data: bytes, filename: str) -> Upload:
        """Store a contract and queue its processing; the same file twice returns the first."""
        if not data:
            raise InvalidInputError("the file is empty")
        if len(data) > self._max_upload_bytes:
            raise InvalidInputError(f"the file is larger than {self._max_upload_bytes} bytes")
        parsed = await asyncio.to_thread(parse_document, data, filename)
        digest = hashlib.sha256(data).digest()
        try:
            async with tenant_session(self._sessionmaker, tenant_id) as session:
                existing = await contracts_db.find_contract_by_hash(session, digest)
                if existing is not None:
                    return Upload(existing, created=False)
                await check_budget(session, tenant_id, now=self._clock())
                contract = await contracts_db.add_contract(
                    session,
                    tenant_id=tenant_id,
                    title=parsed.title,
                    filename=filename,
                    content_type=parsed.content_type,
                    size_bytes=len(data),
                    sha256=digest,
                    text=parsed.text,
                )
                extraction = await self._add_extraction(session, tenant_id, contract.id, None)
        except IntegrityError:
            # A concurrent upload of the same file won the unique constraint.
            async with tenant_session(self._sessionmaker, tenant_id) as session:
                existing = await contracts_db.find_contract_by_hash(session, digest)
            if existing is None:
                raise
            return Upload(existing, created=False)
        await self._enqueue(PROCESS_CONTRACT, tenant_id, contract.id, extraction.id)
        return Upload(contract, created=True)

    async def get(self, tenant_id: uuid.UUID, contract_id: uuid.UUID) -> ContractDetail:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            contract = await contracts_db.get_contract(session, contract_id)
            if contract is None:
                raise NotFoundError("contract not found")
            terms = await contracts_db.get_terms(session, contract_id)
            extractions = await contracts_db.list_extractions(session, contract_id)
        return ContractDetail(contract, terms, extractions)

    async def page(
        self,
        tenant_id: uuid.UUID,
        *,
        limit: int,
        cursor: str | None,
        status: ContractStatus | None,
    ) -> ContractPage:
        after = decode_cursor(cursor) if cursor else None
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            rows = await contracts_db.list_contracts(
                session, limit=limit + 1, after=after, status=status
            )
        items = rows[:limit]
        next_cursor = None
        if len(rows) > limit:
            last = items[-1]
            next_cursor = encode_cursor(Cursor(last.created_at, last.id))
        return ContractPage(items, next_cursor)

    async def delete(self, tenant_id: uuid.UUID, contract_id: uuid.UUID) -> None:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            deleted = await contracts_db.delete_contract(session, contract_id)
        # Also when the row is gone already: a retry then removes the vectors that a failed
        # first attempt left in the index.
        await self._retriever.remove_contract(tenant_id, contract_id)
        if not deleted:
            raise NotFoundError("contract not found")

    async def request_extraction(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID, provider: str | None
    ) -> Extraction:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            contract = await contracts_db.get_contract(session, contract_id)
            if contract is None:
                raise NotFoundError("contract not found")
            if contract.status == ContractStatus.PROCESSING:
                raise ConflictError("the contract is still being processed")
            await check_budget(session, tenant_id, now=self._clock())
            indexed = bool(await contracts_db.list_chunks(session, contract_id))
            extraction = await self._add_extraction(session, tenant_id, contract_id, provider)
            if not indexed:
                await contracts_db.set_contract_status(
                    session, contract_id, ContractStatus.PROCESSING
                )
        job = EXTRACT_CONTRACT if indexed else PROCESS_CONTRACT
        await self._enqueue(job, tenant_id, contract_id, extraction.id)
        return extraction

    async def list_extractions(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID
    ) -> list[Extraction]:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            if await contracts_db.get_contract(session, contract_id) is None:
                raise NotFoundError("contract not found")
            return await contracts_db.list_extractions(session, contract_id)

    async def add_correction(
        self,
        tenant_id: uuid.UUID,
        contract_id: uuid.UUID,
        *,
        field: str,
        value: object,
        note: str | None,
    ) -> TermCorrection:
        checked = validate_correction(field, value)
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            if await contracts_db.get_contract(session, contract_id) is None:
                raise NotFoundError("contract not found")
            return await contracts_db.add_correction(
                session,
                tenant_id=tenant_id,
                contract_id=contract_id,
                field=field,
                value=checked,
                note=note,
            )

    async def search(
        self,
        tenant_id: uuid.UUID,
        query: str,
        *,
        contract_ids: list[uuid.UUID] | None,
        limit: int,
    ) -> list[SearchMatch]:
        result = await self._retriever.search(
            tenant_id, query, contract_ids=contract_ids, limit=limit
        )
        embedder = self._retriever.embedder
        await record_embedding_usage(
            self._sessionmaker,
            tenant_id,
            provider=embedder.provider,
            model=embedder.model,
            tokens=result.embedding_tokens,
        )
        scores = {hit.chunk_id: hit.score for hit in result.hits}
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            chunks = await contracts_db.chunk_texts(session, list(scores))
        return [SearchMatch(chunk, scores[chunk.chunk_id]) for chunk in chunks]

    async def usage(self, tenant_id: uuid.UUID) -> UsageReport:
        start = month_start(self._clock())
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            tenant = await accounts.get_tenant(session, tenant_id)
            if tenant is None:
                raise NotFoundError("tenant not found")
            totals = await accounts.usage_since(session, start)
        return UsageReport(start, tenant.monthly_budget_usd, totals)

    async def _add_extraction(
        self,
        session: AsyncSession,
        tenant_id: uuid.UUID,
        contract_id: uuid.UUID,
        provider: str | None,
    ) -> Extraction:
        provider = provider or self._default_provider
        model = self._models.get(provider)
        if model is None:
            available = ", ".join(sorted(self._models))
            raise InvalidInputError(
                f"provider {provider!r} is not configured; use one of {available}"
            )
        return await contracts_db.add_extraction(
            session,
            tenant_id=tenant_id,
            contract_id=contract_id,
            provider=provider,
            model=model,
            prompt_version=EXTRACTION_PROMPT_VERSION,
        )

    async def _enqueue(
        self, job: str, tenant_id: uuid.UUID, contract_id: uuid.UUID, extraction_id: uuid.UUID
    ) -> None:
        try:
            await self._queue.enqueue(
                job,
                str(tenant_id),
                str(contract_id),
                str(extraction_id),
                job_id=f"{job}:{extraction_id}",
            )
        except ServiceUnavailableError:
            reason = "could not queue processing; try again with POST .../extractions"
            async with tenant_session(self._sessionmaker, tenant_id) as session:
                await contracts_db.fail_extraction(session, extraction_id, reason)
                contract = await contracts_db.get_contract(session, contract_id)
                if contract is not None and contract.status != ContractStatus.READY:
                    await contracts_db.set_contract_status(
                        session, contract_id, ContractStatus.FAILED, reason
                    )
            raise
