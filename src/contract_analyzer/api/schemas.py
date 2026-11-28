import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from contract_analyzer.core.enums import (
    ContractStatus,
    DeliveryStatus,
    ExtractionStatus,
    ExtractionStrategy,
    UsageKind,
    WebhookEvent,
)
from contract_analyzer.core.terms import ContractTerms, Evidence, Finding, FindingStatus

type FieldName = Literal[
    "parties",
    "agreement_date",
    "effective_date",
    "expiration_date",
    "governing_law",
    "auto_renewal",
    "renewal_notice_days",
    "termination_for_convenience",
    "anti_assignment",
    "change_of_control",
    "non_compete",
    "exclusivity",
    "liability_cap",
]


class _Out(BaseModel):
    model_config = ConfigDict(from_attributes=True)


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceOut(_Out):
    text: str
    start: int
    end: int


class FindingOut(_Out):
    status: FindingStatus
    value: date | int | bool | str | None
    evidence: EvidenceOut | None


class PartyOut(_Out):
    name: str
    role: str | None
    evidence: EvidenceOut


class TermsOut(_Out):
    parties: list[PartyOut]
    agreement_date: FindingOut
    effective_date: FindingOut
    expiration_date: FindingOut
    governing_law: FindingOut
    auto_renewal: FindingOut
    renewal_notice_days: FindingOut
    termination_for_convenience: FindingOut
    anti_assignment: FindingOut
    change_of_control: FindingOut
    non_compete: FindingOut
    exclusivity: FindingOut
    liability_cap: FindingOut

    @classmethod
    def from_terms(cls, terms: ContractTerms) -> "TermsOut":
        def evidence(item: Evidence | None) -> EvidenceOut | None:
            return EvidenceOut(text=item.text, start=item.start, end=item.end) if item else None

        def finding(item: Finding[object]) -> FindingOut:
            value = item.value if isinstance(item.value, date | int | bool | str) else None
            return FindingOut(status=item.status, value=value, evidence=evidence(item.evidence))

        return cls(
            parties=[
                PartyOut(
                    name=party.name,
                    role=party.role,
                    evidence=EvidenceOut(
                        text=party.evidence.text,
                        start=party.evidence.start,
                        end=party.evidence.end,
                    ),
                )
                for party in terms.parties
            ],
            agreement_date=finding(terms.agreement_date),
            effective_date=finding(terms.effective_date),
            expiration_date=finding(terms.expiration_date),
            governing_law=finding(terms.governing_law),
            auto_renewal=finding(terms.auto_renewal),
            renewal_notice_days=finding(terms.renewal_notice_days),
            termination_for_convenience=finding(terms.termination_for_convenience),
            anti_assignment=finding(terms.anti_assignment),
            change_of_control=finding(terms.change_of_control),
            non_compete=finding(terms.non_compete),
            exclusivity=finding(terms.exclusivity),
            liability_cap=finding(terms.liability_cap),
        )


class ExtractionOut(_Out):
    id: uuid.UUID
    status: ExtractionStatus
    provider: str
    model: str
    prompt_version: str
    strategy: ExtractionStrategy | None
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: Decimal | None
    latency_ms: int | None
    unverified_fields: list[str]
    error: str | None
    created_at: datetime
    finished_at: datetime | None


class ContractOut(_Out):
    id: uuid.UUID
    title: str
    filename: str
    content_type: str
    size_bytes: int
    char_count: int
    status: ContractStatus
    error: str | None
    created_at: datetime
    updated_at: datetime


class ContractDetailOut(ContractOut):
    terms: TermsOut | None
    extractions: list[ExtractionOut]


class ContractPageOut(_Out):
    items: list[ContractOut]
    next_cursor: str | None = Field(description="Pass as `cursor` to get the next page.")


class ExtractionIn(_In):
    provider: Literal["openai", "anthropic", "gemini"] | None = Field(
        None, description="Defaults to the server's LLM_PROVIDER."
    )


class CorrectionIn(_In):
    field: FieldName
    value: JsonValue = Field(description="The correct value, typed like the field; null if absent.")
    note: str | None = Field(None, max_length=1000)


class CorrectionOut(_Out):
    id: uuid.UUID
    field: str
    value: JsonValue
    note: str | None
    created_at: datetime


class SearchIn(_In):
    query: str = Field(min_length=2, max_length=500)
    contract_ids: list[uuid.UUID] | None = Field(None, max_length=50)
    limit: int = Field(5, ge=1, le=20)


class SearchHitOut(_Out):
    contract_id: uuid.UUID
    contract_title: str
    chunk_id: uuid.UUID
    section: str | None
    start: int
    end: int
    text: str
    score: float


class QuestionIn(_In):
    question: str = Field(min_length=3, max_length=2000)
    contract_ids: list[uuid.UUID] | None = Field(
        None, max_length=50, description="Answer only from these contracts."
    )


class CitationOut(_Out):
    id: str
    kind: Literal["clause", "terms"]
    contract_id: uuid.UUID
    contract_title: str
    section: str | None
    text: str


class TokenUsageOut(_Out):
    input_tokens: int
    output_tokens: int


class AnswerOut(_Out):
    answer: str
    grounded: bool = Field(description="Every citation points at a source the tools returned.")
    citations: list[CitationOut]
    unknown_citations: list[str]
    steps: int
    usage: TokenUsageOut
    cost_usd: Decimal | None


class WebhookIn(_In):
    url: str = Field(min_length=8, max_length=2000)
    events: list[WebhookEvent] = Field(min_length=1)


class WebhookOut(_Out):
    id: uuid.UUID
    url: str
    events: list[WebhookEvent]
    created_at: datetime


class WebhookCreatedOut(WebhookOut):
    secret: str = Field(description="Signing secret (Standard Webhooks). Shown only once.")


class DeliveryOut(_Out):
    id: uuid.UUID
    event_id: uuid.UUID
    event_type: WebhookEvent
    status: DeliveryStatus
    attempts: int
    last_status_code: int | None
    last_error: str | None
    next_attempt_at: datetime
    delivered_at: datetime | None
    created_at: datetime


class UsageLineOut(_Out):
    kind: UsageKind
    provider: str
    model: str
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal


class UsageOut(_Out):
    period_start: datetime
    budget_usd: Decimal | None
    cost_usd: Decimal
    lines: list[UsageLineOut]
