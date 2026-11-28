import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    ForeignKey,
    ForeignKeyConstraint,
    Identity,
    Index,
    Numeric,
    Text,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from contract_analyzer.core.enums import (
    ContractStatus,
    DeliveryStatus,
    ExtractionStatus,
    ExtractionStrategy,
    UsageKind,
    check_values,
)
from contract_analyzer.core.ids import new_id
from contract_analyzer.core.terms import FIELD_NAMES
from contract_analyzer.db.base import Base, TenantScoped


def _created_at() -> Mapped[datetime]:
    return mapped_column(server_default=func.now())


def _contract_fk(name: str) -> ForeignKeyConstraint:
    """Child rows reference (contract, tenant), so a row can never belong to another tenant."""
    return ForeignKeyConstraint(
        ["contract_id", "tenant_id"],
        ["contracts.id", "contracts.tenant_id"],
        ondelete="CASCADE",
        name=name,
    )


class Tenant(Base):
    __tablename__ = "tenants"
    __table_args__ = (
        CheckConstraint("length(name) BETWEEN 1 AND 200", name="name_length"),
        CheckConstraint("monthly_budget_usd >= 0", name="budget_not_negative"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    name: Mapped[str]
    # NULL means no monthly spending limit.
    monthly_budget_usd: Mapped[Decimal | None] = mapped_column(Numeric(12, 2))
    created_at: Mapped[datetime] = _created_at()


class ApiKey(Base):
    __tablename__ = "api_keys"
    __table_args__ = (
        CheckConstraint("length(prefix) = 12", name="prefix_length"),
        CheckConstraint("length(key_hash) = 32", name="hash_is_sha256"),
        CheckConstraint("cardinality(scopes) > 0", name="has_scopes"),
        Index("api_keys_by_tenant", "tenant_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    tenant_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tenants.id", ondelete="CASCADE"))
    name: Mapped[str]
    prefix: Mapped[str] = mapped_column(unique=True)
    key_hash: Mapped[bytes]
    scopes: Mapped[list[str]] = mapped_column(ARRAY(Text))
    created_at: Mapped[datetime] = _created_at()
    last_used_at: Mapped[datetime | None]
    revoked_at: Mapped[datetime | None]


class Contract(TenantScoped, Base):
    __tablename__ = "contracts"
    __table_args__ = (
        ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),
        UniqueConstraint("tenant_id", "sha256", name="contracts_one_per_file"),
        UniqueConstraint("id", "tenant_id", name="contracts_id_tenant_key"),
        CheckConstraint(f"status IN ({check_values(ContractStatus)})", name="status_known"),
        CheckConstraint("size_bytes > 0", name="size_positive"),
        CheckConstraint("length(sha256) = 32", name="sha256_length"),
        CheckConstraint("char_count = length(text)", name="char_count_matches"),
        Index("contracts_page_by_created", "tenant_id", text("created_at DESC"), text("id DESC")),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    title: Mapped[str]
    filename: Mapped[str]
    content_type: Mapped[str]
    size_bytes: Mapped[int]
    sha256: Mapped[bytes]
    text: Mapped[str] = mapped_column(deferred=True)
    char_count: Mapped[int]
    status: Mapped[str] = mapped_column(default=ContractStatus.PROCESSING.value)
    error: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class ContractChunk(TenantScoped, Base):
    """A slice of a contract's text; the text itself is read from contracts.text by offsets."""

    __tablename__ = "contract_chunks"
    __table_args__ = (
        _contract_fk("contract_chunks_contract_fkey"),
        UniqueConstraint("contract_id", "ordinal", name="contract_chunks_one_per_position"),
        CheckConstraint("char_start >= 0 AND char_end > char_start", name="span_valid"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    contract_id: Mapped[uuid.UUID]
    ordinal: Mapped[int]
    section: Mapped[str | None]
    char_start: Mapped[int]
    char_end: Mapped[int]


class Extraction(TenantScoped, Base):
    __tablename__ = "extractions"
    __table_args__ = (
        _contract_fk("extractions_contract_fkey"),
        CheckConstraint(f"status IN ({check_values(ExtractionStatus)})", name="status_known"),
        CheckConstraint(f"strategy IN ({check_values(ExtractionStrategy)})", name="strategy_known"),
        Index("extractions_by_contract", "contract_id", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    contract_id: Mapped[uuid.UUID]
    status: Mapped[str] = mapped_column(default=ExtractionStatus.QUEUED.value)
    provider: Mapped[str]
    model: Mapped[str]
    prompt_version: Mapped[str]
    # NULL until the run has chosen between the full text and excerpts.
    strategy: Mapped[str | None]
    input_tokens: Mapped[int | None]
    output_tokens: Mapped[int | None]
    cost_usd: Mapped[Decimal | None]
    latency_ms: Mapped[int | None]
    unverified_fields: Mapped[list[str]] = mapped_column(ARRAY(Text), server_default=text("'{}'"))
    error: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None]


class ContractTermsRow(TenantScoped, Base):
    """The latest successful extraction of a contract.

    Clause columns are true (found), false (absent) or NULL (claimed but not verified);
    the evidence column holds each field's status and the quote that supports it.
    """

    __tablename__ = "contract_terms"
    __table_args__ = (
        _contract_fk("contract_terms_contract_fkey"),
        CheckConstraint("renewal_notice_days >= 0", name="notice_not_negative"),
        Index("contract_terms_by_expiration", "tenant_id", "expiration_date"),
        Index("contract_terms_extraction_id_idx", "extraction_id"),
    )

    contract_id: Mapped[uuid.UUID] = mapped_column(primary_key=True)
    extraction_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("extractions.id", ondelete="CASCADE")
    )
    parties: Mapped[list[str]] = mapped_column(ARRAY(Text))
    agreement_date: Mapped[date | None]
    effective_date: Mapped[date | None]
    expiration_date: Mapped[date | None]
    governing_law: Mapped[str | None]
    auto_renewal: Mapped[bool | None]
    renewal_notice_days: Mapped[int | None]
    termination_for_convenience: Mapped[bool | None]
    anti_assignment: Mapped[bool | None]
    change_of_control: Mapped[bool | None]
    non_compete: Mapped[bool | None]
    exclusivity: Mapped[bool | None]
    liability_cap: Mapped[bool | None]
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB)
    updated_at: Mapped[datetime] = mapped_column(server_default=func.now(), onupdate=func.now())


class TermCorrection(TenantScoped, Base):
    __tablename__ = "term_corrections"
    __table_args__ = (
        _contract_fk("term_corrections_contract_fkey"),
        CheckConstraint(
            "field IN (" + ", ".join(f"'{name}'" for name in FIELD_NAMES) + ")",
            name="field_known",
        ),
        Index("term_corrections_by_contract", "contract_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    contract_id: Mapped[uuid.UUID]
    field: Mapped[str]
    value: Mapped[Any] = mapped_column(JSONB)
    note: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()


class WebhookEndpoint(TenantScoped, Base):
    __tablename__ = "webhook_endpoints"
    __table_args__ = (
        ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),
        UniqueConstraint("id", "tenant_id", name="webhook_endpoints_id_tenant_key"),
        CheckConstraint("length(url) <= 2000", name="url_length"),
        CheckConstraint("cardinality(events) > 0", name="has_events"),
        Index("webhook_endpoints_by_tenant", "tenant_id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    url: Mapped[str]
    events: Mapped[list[str]] = mapped_column(ARRAY(Text))
    # The signing secret, encrypted with WEBHOOK_SECRET_KEY (AES-256-GCM, nonce first).
    secret_ciphertext: Mapped[bytes]
    created_at: Mapped[datetime] = _created_at()


class WebhookDelivery(TenantScoped, Base):
    __tablename__ = "webhook_deliveries"
    __table_args__ = (
        ForeignKeyConstraint(
            ["endpoint_id", "tenant_id"],
            ["webhook_endpoints.id", "webhook_endpoints.tenant_id"],
            ondelete="CASCADE",
            name="webhook_deliveries_endpoint_fkey",
        ),
        UniqueConstraint("endpoint_id", "event_id", name="webhook_deliveries_once_per_endpoint"),
        CheckConstraint(f"status IN ({check_values(DeliveryStatus)})", name="status_known"),
        CheckConstraint("attempts >= 0", name="attempts_not_negative"),
        Index(
            "webhook_deliveries_due",
            "next_attempt_at",
            postgresql_where=text(f"status = '{DeliveryStatus.PENDING.value}'"),
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=new_id)
    endpoint_id: Mapped[uuid.UUID]
    event_id: Mapped[uuid.UUID]
    event_type: Mapped[str]
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB)
    status: Mapped[str] = mapped_column(default=DeliveryStatus.PENDING.value)
    attempts: Mapped[int] = mapped_column(default=0)
    next_attempt_at: Mapped[datetime] = mapped_column(server_default=func.now())
    last_status_code: Mapped[int | None]
    last_error: Mapped[str | None]
    created_at: Mapped[datetime] = _created_at()
    delivered_at: Mapped[datetime | None]


class UsageEvent(TenantScoped, Base):
    __tablename__ = "usage_events"
    __table_args__ = (
        ForeignKeyConstraint(["tenant_id"], ["tenants.id"], ondelete="CASCADE"),
        CheckConstraint(f"kind IN ({check_values(UsageKind)})", name="kind_known"),
        CheckConstraint("input_tokens >= 0 AND output_tokens >= 0", name="tokens_not_negative"),
        Index("usage_events_by_tenant_time", "tenant_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(always=True), primary_key=True)
    kind: Mapped[str]
    provider: Mapped[str]
    model: Mapped[str]
    input_tokens: Mapped[int]
    output_tokens: Mapped[int]
    # NULL when the model has no listed price.
    cost_usd: Mapped[Decimal | None]
    created_at: Mapped[datetime] = _created_at()


TENANT_TABLES: tuple[str, ...] = (
    Contract.__tablename__,
    ContractChunk.__tablename__,
    Extraction.__tablename__,
    ContractTermsRow.__tablename__,
    TermCorrection.__tablename__,
    WebhookEndpoint.__tablename__,
    WebhookDelivery.__tablename__,
    UsageEvent.__tablename__,
)
