import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import and_, delete, func, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from contract_analyzer.core.chunking import Chunk
from contract_analyzer.core.enums import ContractStatus, ExtractionStatus, ExtractionStrategy
from contract_analyzer.core.pagination import Cursor
from contract_analyzer.core.terms import (
    FIELD_SPECS,
    ContractTerms,
    Evidence,
    FieldKind,
    Finding,
    FindingStatus,
    Party,
    scalar_findings,
)
from contract_analyzer.db.models import (
    Contract,
    ContractChunk,
    ContractTermsRow,
    Extraction,
    TermCorrection,
)

_CLAUSE_FIELDS = frozenset(spec.name for spec in FIELD_SPECS if spec.kind is FieldKind.CLAUSE)


@dataclass(frozen=True, slots=True)
class ChunkText:
    chunk_id: uuid.UUID
    contract_id: uuid.UUID
    contract_title: str
    ordinal: int
    section: str | None
    start: int
    end: int
    text: str


@dataclass(frozen=True, slots=True)
class ContractFilters:
    party: str | None = None
    governing_law: str | None = None
    expires_after: date | None = None
    expires_before: date | None = None
    clauses: tuple[str, ...] = ()
    contract_ids: tuple[uuid.UUID, ...] | None = None


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    strategy: ExtractionStrategy
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal | None
    latency_ms: int
    unverified_fields: Sequence[str]


async def find_contract_by_hash(session: AsyncSession, sha256: bytes) -> Contract | None:
    result = await session.execute(select(Contract).where(Contract.sha256 == sha256))
    return result.scalar_one_or_none()


async def add_contract(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    title: str,
    filename: str,
    content_type: str,
    size_bytes: int,
    sha256: bytes,
    text: str,
) -> Contract:
    contract = Contract(
        tenant_id=tenant_id,
        title=title,
        filename=filename,
        content_type=content_type,
        size_bytes=size_bytes,
        sha256=sha256,
        text=text,
        char_count=len(text),
    )
    session.add(contract)
    await session.flush()
    return contract


async def get_contract(
    session: AsyncSession, contract_id: uuid.UUID, *, with_text: bool = False
) -> Contract | None:
    statement = select(Contract).where(Contract.id == contract_id)
    if with_text:
        statement = statement.options(undefer(Contract.text))
    result = await session.execute(statement)
    return result.scalar_one_or_none()


async def list_contracts(
    session: AsyncSession,
    *,
    limit: int,
    after: Cursor | None = None,
    status: ContractStatus | None = None,
) -> list[Contract]:
    """Newest first, keyset-paginated on (created_at, id)."""
    statement = select(Contract).order_by(Contract.created_at.desc(), Contract.id.desc())
    if status is not None:
        statement = statement.where(Contract.status == status.value)
    if after is not None:
        statement = statement.where(
            tuple_(Contract.created_at, Contract.id) < tuple_(after.created_at, after.id)
        )
    result = await session.execute(statement.limit(limit))
    return list(result.scalars())


async def delete_contract(session: AsyncSession, contract_id: uuid.UUID) -> bool:
    result = await session.execute(
        delete(Contract).where(Contract.id == contract_id).returning(Contract.id)
    )
    return result.scalar_one_or_none() is not None


async def set_contract_status(
    session: AsyncSession,
    contract_id: uuid.UUID,
    status: ContractStatus,
    error: str | None = None,
) -> None:
    await session.execute(
        update(Contract)
        .where(Contract.id == contract_id)
        .values(status=status.value, error=error, updated_at=func.now())
    )


async def replace_chunks(
    session: AsyncSession, tenant_id: uuid.UUID, contract_id: uuid.UUID, chunks: Sequence[Chunk]
) -> list[ContractChunk]:
    await session.execute(delete(ContractChunk).where(ContractChunk.contract_id == contract_id))
    rows = [
        ContractChunk(
            tenant_id=tenant_id,
            contract_id=contract_id,
            ordinal=chunk.ordinal,
            section=chunk.section,
            char_start=chunk.start,
            char_end=chunk.end,
        )
        for chunk in chunks
    ]
    session.add_all(rows)
    await session.flush()
    return rows


async def list_chunks(session: AsyncSession, contract_id: uuid.UUID) -> list[ContractChunk]:
    result = await session.execute(
        select(ContractChunk)
        .where(ContractChunk.contract_id == contract_id)
        .order_by(ContractChunk.ordinal)
    )
    return list(result.scalars())


async def chunk_texts(session: AsyncSession, chunk_ids: Sequence[uuid.UUID]) -> list[ChunkText]:
    """Chunk text cut from its contract by offsets, in the order of chunk_ids."""
    if not chunk_ids:
        return []
    length = ContractChunk.char_end - ContractChunk.char_start
    result = await session.execute(
        select(
            ContractChunk.id,
            ContractChunk.contract_id,
            Contract.title,
            ContractChunk.ordinal,
            ContractChunk.section,
            ContractChunk.char_start,
            ContractChunk.char_end,
            func.substr(Contract.text, ContractChunk.char_start + 1, length),
        )
        .join(
            Contract,
            and_(
                Contract.id == ContractChunk.contract_id,
                Contract.tenant_id == ContractChunk.tenant_id,
            ),
        )
        .where(ContractChunk.id.in_(chunk_ids))
    )
    by_id = {row[0]: ChunkText(*row) for row in result}
    return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]


async def add_extraction(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    contract_id: uuid.UUID,
    provider: str,
    model: str,
    prompt_version: str,
) -> Extraction:
    extraction = Extraction(
        tenant_id=tenant_id,
        contract_id=contract_id,
        provider=provider,
        model=model,
        prompt_version=prompt_version,
    )
    session.add(extraction)
    await session.flush()
    return extraction


async def get_extraction(session: AsyncSession, extraction_id: uuid.UUID) -> Extraction | None:
    result = await session.execute(select(Extraction).where(Extraction.id == extraction_id))
    return result.scalar_one_or_none()


async def list_extractions(session: AsyncSession, contract_id: uuid.UUID) -> list[Extraction]:
    result = await session.execute(
        select(Extraction)
        .where(Extraction.contract_id == contract_id)
        .order_by(Extraction.created_at.desc(), Extraction.id.desc())
    )
    return list(result.scalars())


async def start_extraction(session: AsyncSession, extraction_id: uuid.UUID) -> None:
    await session.execute(
        update(Extraction)
        .where(Extraction.id == extraction_id)
        .values(status=ExtractionStatus.RUNNING.value, started_at=func.now(), error=None)
    )


async def finish_extraction(
    session: AsyncSession, extraction_id: uuid.UUID, result: ExtractionResult
) -> None:
    await session.execute(
        update(Extraction)
        .where(Extraction.id == extraction_id)
        .values(
            status=ExtractionStatus.SUCCEEDED.value,
            strategy=result.strategy.value,
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
            unverified_fields=list(result.unverified_fields),
            finished_at=func.now(),
        )
    )


async def fail_extraction(session: AsyncSession, extraction_id: uuid.UUID, error: str) -> None:
    await session.execute(
        update(Extraction)
        .where(Extraction.id == extraction_id)
        .values(status=ExtractionStatus.FAILED.value, error=error, finished_at=func.now())
    )


async def save_terms(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    contract_id: uuid.UUID,
    extraction_id: uuid.UUID,
    terms: ContractTerms,
) -> None:
    values: dict[str, Any] = {
        "tenant_id": tenant_id,
        "contract_id": contract_id,
        "extraction_id": extraction_id,
        "parties": [party.name for party in terms.parties],
        "evidence": _evidence_document(terms),
    }
    values |= {
        name: _column_value(name, finding) for name, finding in scalar_findings(terms).items()
    }
    statement = insert(ContractTermsRow).values(values)
    updated = {key: statement.excluded[key] for key in values if key != "contract_id"}
    await session.execute(
        statement.on_conflict_do_update(
            index_elements=[ContractTermsRow.contract_id],
            set_={**updated, "updated_at": func.now()},
        )
    )


async def get_terms(session: AsyncSession, contract_id: uuid.UUID) -> ContractTerms | None:
    result = await session.execute(
        select(ContractTermsRow).where(ContractTermsRow.contract_id == contract_id)
    )
    row = result.scalar_one_or_none()
    return terms_from_row(row) if row is not None else None


async def find_contracts(
    session: AsyncSession, filters: ContractFilters, *, limit: int
) -> list[tuple[Contract, ContractTerms]]:
    """Ready contracts whose extracted terms match every given filter."""
    statement = (
        select(Contract, ContractTermsRow)
        .join(
            ContractTermsRow,
            and_(
                ContractTermsRow.contract_id == Contract.id,
                ContractTermsRow.tenant_id == Contract.tenant_id,
            ),
        )
        .where(Contract.status == ContractStatus.READY.value)
        .order_by(ContractTermsRow.expiration_date.asc().nulls_last(), Contract.created_at.desc())
        .limit(limit)
    )
    for condition in _filter_conditions(filters):
        statement = statement.where(condition)
    result = await session.execute(statement)
    return [(contract, terms_from_row(row)) for contract, row in result]


async def add_correction(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    contract_id: uuid.UUID,
    field: str,
    value: Any,
    note: str | None,
) -> TermCorrection:
    correction = TermCorrection(
        tenant_id=tenant_id, contract_id=contract_id, field=field, value=value, note=note
    )
    session.add(correction)
    await session.flush()
    return correction


async def list_corrections(session: AsyncSession, *, since: datetime) -> list[TermCorrection]:
    result = await session.execute(
        select(TermCorrection)
        .where(TermCorrection.created_at >= since)
        .order_by(TermCorrection.created_at)
    )
    return list(result.scalars())


def terms_from_row(row: ContractTermsRow) -> ContractTerms:
    evidence: dict[str, Any] = row.evidence

    def finding[T](name: str, value: T | None) -> Finding[T]:
        return _finding(evidence.get(name, {}), value)

    return ContractTerms(
        parties=tuple(
            Party(item["name"], item["role"], Evidence(item["text"], item["start"], item["end"]))
            for item in evidence.get("parties", [])
        ),
        agreement_date=finding("agreement_date", row.agreement_date),
        effective_date=finding("effective_date", row.effective_date),
        expiration_date=finding("expiration_date", row.expiration_date),
        governing_law=finding("governing_law", row.governing_law),
        auto_renewal=finding("auto_renewal", row.auto_renewal),
        renewal_notice_days=finding("renewal_notice_days", row.renewal_notice_days),
        termination_for_convenience=finding(
            "termination_for_convenience", row.termination_for_convenience
        ),
        anti_assignment=finding("anti_assignment", row.anti_assignment),
        change_of_control=finding("change_of_control", row.change_of_control),
        non_compete=finding("non_compete", row.non_compete),
        exclusivity=finding("exclusivity", row.exclusivity),
        liability_cap=finding("liability_cap", row.liability_cap),
    )


def _filter_conditions(filters: ContractFilters) -> list[Any]:
    conditions: list[Any] = []
    if filters.contract_ids is not None:
        conditions.append(Contract.id.in_(filters.contract_ids))
    if filters.party:
        names = func.array_to_string(ContractTermsRow.parties, " | ")
        conditions.append(names.ilike(f"%{_escape_like(filters.party)}%", escape="\\"))
    if filters.governing_law:
        pattern = f"%{_escape_like(filters.governing_law)}%"
        conditions.append(ContractTermsRow.governing_law.ilike(pattern, escape="\\"))
    if filters.expires_after is not None:
        conditions.append(ContractTermsRow.expiration_date >= filters.expires_after)
    if filters.expires_before is not None:
        conditions.append(ContractTermsRow.expiration_date < filters.expires_before)
    conditions.extend(getattr(ContractTermsRow, clause).is_(True) for clause in filters.clauses)
    return conditions


def _escape_like(value: str) -> str:
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _column_value(name: str, finding: Finding[object]) -> object:
    """Found values as they are; an absent clause is false; anything else is NULL."""
    if finding.status is FindingStatus.FOUND:
        return finding.value
    if finding.status is FindingStatus.ABSENT and name in _CLAUSE_FIELDS:
        return False
    return None


def _evidence_document(terms: ContractTerms) -> dict[str, Any]:
    document: dict[str, Any] = {
        name: _evidence_item(finding) for name, finding in scalar_findings(terms).items()
    }
    document["parties"] = [
        {
            "name": party.name,
            "role": party.role,
            "text": party.evidence.text,
            "start": party.evidence.start,
            "end": party.evidence.end,
        }
        for party in terms.parties
    ]
    return document


def _evidence_item(finding: Finding[object]) -> dict[str, Any]:
    item: dict[str, Any] = {"status": finding.status.value}
    if finding.evidence is not None:
        item |= {
            "text": finding.evidence.text,
            "start": finding.evidence.start,
            "end": finding.evidence.end,
        }
    return item


def _finding[T](item: dict[str, Any], value: T | None) -> Finding[T]:
    status = FindingStatus(item.get("status", FindingStatus.UNVERIFIED.value))
    evidence = Evidence(item["text"], item["start"], item["end"]) if "text" in item else None
    if status is not FindingStatus.FOUND:
        return Finding(status, None, evidence)
    return Finding(status, value, evidence)
