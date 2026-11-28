import uuid
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

from sqlalchemy import delete, func, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from contract_analyzer.core.enums import DeliveryStatus, WebhookEvent
from contract_analyzer.core.ids import new_id
from contract_analyzer.db.models import WebhookDelivery, WebhookEndpoint

_MAX_ERROR_CHARS = 500


async def add_endpoint(
    session: AsyncSession,
    *,
    endpoint_id: uuid.UUID,
    tenant_id: uuid.UUID,
    url: str,
    events: Sequence[WebhookEvent],
    secret_ciphertext: bytes,
) -> WebhookEndpoint:
    endpoint = WebhookEndpoint(
        id=endpoint_id,
        tenant_id=tenant_id,
        url=url,
        events=[event.value for event in events],
        secret_ciphertext=secret_ciphertext,
    )
    session.add(endpoint)
    await session.flush()
    return endpoint


async def list_endpoints(session: AsyncSession) -> list[WebhookEndpoint]:
    result = await session.execute(
        select(WebhookEndpoint).order_by(WebhookEndpoint.created_at, WebhookEndpoint.id)
    )
    return list(result.scalars())


async def get_endpoint(session: AsyncSession, endpoint_id: uuid.UUID) -> WebhookEndpoint | None:
    result = await session.execute(select(WebhookEndpoint).where(WebhookEndpoint.id == endpoint_id))
    return result.scalar_one_or_none()


async def delete_endpoint(session: AsyncSession, endpoint_id: uuid.UUID) -> bool:
    result = await session.execute(
        delete(WebhookEndpoint)
        .where(WebhookEndpoint.id == endpoint_id)
        .returning(WebhookEndpoint.id)
    )
    return result.scalar_one_or_none() is not None


async def queue_event(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    event: WebhookEvent,
    event_id: uuid.UUID,
    payload: dict[str, Any],
) -> list[uuid.UUID]:
    """Store one delivery per subscribed endpoint in the caller's transaction (an outbox).

    Queuing the same event twice is a no-op, so a retried job does not notify twice.
    """
    result = await session.execute(
        select(WebhookEndpoint.id).where(WebhookEndpoint.events.contains([event.value]))
    )
    rows = [
        {
            "id": new_id(),
            "tenant_id": tenant_id,
            "endpoint_id": endpoint_id,
            "event_id": event_id,
            "event_type": event.value,
            "payload": payload,
            "status": DeliveryStatus.PENDING.value,
            "attempts": 0,
        }
        for endpoint_id in result.scalars()
    ]
    if not rows:
        return []
    inserted = await session.execute(
        insert(WebhookDelivery)
        .values(rows)
        .on_conflict_do_nothing(constraint="webhook_deliveries_once_per_endpoint")
        .returning(WebhookDelivery.id)
    )
    return list(inserted.scalars())


async def claim_one(session: AsyncSession, delivery_id: uuid.UUID, *, lease: timedelta) -> bool:
    """Lease one due delivery; false when it is not due or another worker holds it."""
    result = await session.execute(
        update(WebhookDelivery)
        .where(
            WebhookDelivery.id == delivery_id,
            WebhookDelivery.status == DeliveryStatus.PENDING.value,
            WebhookDelivery.next_attempt_at <= func.now(),
        )
        .values(next_attempt_at=func.now() + lease)
        .returning(WebhookDelivery.id)
    )
    return result.scalar_one_or_none() is not None


async def claim_due(
    session: AsyncSession, *, batch_size: int, lease: timedelta
) -> list[tuple[uuid.UUID, uuid.UUID]]:
    """Lease due deliveries of every tenant; returns (delivery id, tenant id) pairs.

    Runs a SECURITY DEFINER function, the one cross-tenant query in the service.
    A leased delivery becomes due again if the worker dies before recording the attempt.
    """
    result = await session.execute(
        text("SELECT id, tenant_id FROM claim_due_webhook_deliveries(:batch_size, :lease)"),
        {"batch_size": batch_size, "lease": lease},
    )
    return [(row.id, row.tenant_id) for row in result]


async def load_pending(
    session: AsyncSession, delivery_id: uuid.UUID
) -> tuple[WebhookDelivery, WebhookEndpoint] | None:
    result = await session.execute(
        select(WebhookDelivery, WebhookEndpoint)
        .join(WebhookEndpoint, WebhookEndpoint.id == WebhookDelivery.endpoint_id)
        .where(
            WebhookDelivery.id == delivery_id,
            WebhookDelivery.status == DeliveryStatus.PENDING.value,
        )
    )
    row = result.one_or_none()
    return (row[0], row[1]) if row is not None else None


async def record_attempt(
    session: AsyncSession,
    delivery_id: uuid.UUID,
    *,
    status_code: int | None,
    error: str | None,
    next_attempt_at: datetime | None,
) -> None:
    """Record one attempt.

    No error means delivered; otherwise the delivery is retried at next_attempt_at, or
    marked failed when there is none.
    """
    if error is None:
        status, delivered_at = DeliveryStatus.DELIVERED, func.now()
    else:
        status = DeliveryStatus.PENDING if next_attempt_at is not None else DeliveryStatus.FAILED
        delivered_at = None
    values: dict[str, Any] = {
        "status": status.value,
        "attempts": WebhookDelivery.attempts + 1,
        "last_status_code": status_code,
        "last_error": error[:_MAX_ERROR_CHARS] if error else None,
        "delivered_at": delivered_at,
    }
    if next_attempt_at is not None:
        values["next_attempt_at"] = next_attempt_at
    await session.execute(
        update(WebhookDelivery).where(WebhookDelivery.id == delivery_id).values(values)
    )


async def list_deliveries(session: AsyncSession, endpoint_id: uuid.UUID) -> list[WebhookDelivery]:
    result = await session.execute(
        select(WebhookDelivery)
        .where(WebhookDelivery.endpoint_id == endpoint_id)
        .order_by(WebhookDelivery.created_at.desc())
        .limit(50)
    )
    return list(result.scalars())
