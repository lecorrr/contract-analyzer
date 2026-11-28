from enum import StrEnum


class ContractStatus(StrEnum):
    PROCESSING = "processing"
    READY = "ready"
    FAILED = "failed"


class ExtractionStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class ExtractionStrategy(StrEnum):
    FULL_TEXT = "full_text"
    EXCERPTS = "excerpts"


class DeliveryStatus(StrEnum):
    PENDING = "pending"
    DELIVERED = "delivered"
    FAILED = "failed"


class UsageKind(StrEnum):
    EXTRACTION = "extraction"
    QUESTION = "question"
    EMBEDDING = "embedding"


class Scope(StrEnum):
    CONTRACTS_READ = "contracts:read"
    CONTRACTS_WRITE = "contracts:write"
    QUESTIONS_ASK = "questions:ask"
    WEBHOOKS_MANAGE = "webhooks:manage"


class WebhookEvent(StrEnum):
    EXTRACTION_SUCCEEDED = "extraction.succeeded"
    EXTRACTION_FAILED = "extraction.failed"


def check_values(enum: type[StrEnum]) -> str:
    """SQL list of an enum's values for a CHECK constraint, e.g. "'a', 'b'"."""
    return ", ".join(f"'{member.value}'" for member in enum)
