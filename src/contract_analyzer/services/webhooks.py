import asyncio
import ipaddress
import json
import logging
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

import httpx
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer import __version__
from contract_analyzer.core import webhook_signing
from contract_analyzer.core.enums import WebhookEvent
from contract_analyzer.core.errors import InvalidInputError, NotFoundError
from contract_analyzer.core.ids import new_id
from contract_analyzer.db import webhooks as webhooks_db
from contract_analyzer.db.models import WebhookDelivery, WebhookEndpoint
from contract_analyzer.db.session import system_session, tenant_session
from contract_analyzer.metrics import WEBHOOK_DELIVERIES
from contract_analyzer.services.secretbox import SecretBox

logger = logging.getLogger(__name__)

RETRY_DELAYS = (
    timedelta(seconds=30),
    timedelta(minutes=2),
    timedelta(minutes=10),
    timedelta(hours=1),
    timedelta(hours=6),
)
_LEASE = timedelta(minutes=2)
_BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal")


@dataclass(frozen=True, slots=True)
class NewEndpoint:
    endpoint: WebhookEndpoint
    secret: str


def validate_endpoint_url(url: str, *, allow_private: bool) -> str:
    """Accept https URLs to public hosts only (http and private hosts when allow_private)."""
    parts = urlsplit(url.strip())
    if parts.scheme != "https" and not (allow_private and parts.scheme == "http"):
        raise InvalidInputError("webhook URL must use https")
    host = (parts.hostname or "").lower()
    if not host or parts.username or parts.password:
        raise InvalidInputError("webhook URL needs a host and no credentials")
    if not allow_private:
        if host == "localhost" or host.endswith(_BLOCKED_HOST_SUFFIXES):
            raise InvalidInputError("webhook URL must point to a public host")
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            address = None
        if address is not None and not address.is_global:
            raise InvalidInputError("webhook URL must point to a public address")
    return parts.geturl()


async def check_destination(url: str, *, allow_private: bool) -> None:
    """Refuse to connect when the host resolves to a private address (SSRF)."""
    if allow_private:
        return
    parts = urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    infos = await asyncio.get_running_loop().getaddrinfo(parts.hostname, port)
    for *_, sockaddr in infos:
        if not ipaddress.ip_address(sockaddr[0]).is_global:
            raise InvalidInputError(f"{parts.hostname} resolves to a non-public address")


async def create_endpoint(
    session: AsyncSession,
    secret_box: SecretBox,
    *,
    tenant_id: uuid.UUID,
    url: str,
    events: Sequence[WebhookEvent],
    allow_private: bool,
) -> NewEndpoint:
    url = validate_endpoint_url(url, allow_private=allow_private)
    if not events:
        raise InvalidInputError("subscribe to at least one event")
    # The id is chosen here so the ciphertext can be bound to its row.
    endpoint_id = new_id()
    secret = webhook_signing.generate_secret()
    endpoint = await webhooks_db.add_endpoint(
        session,
        endpoint_id=endpoint_id,
        tenant_id=tenant_id,
        url=url,
        events=events,
        secret_ciphertext=secret_box.encrypt(secret, context=endpoint_id.bytes),
    )
    return NewEndpoint(endpoint, secret)


class WebhookEndpoints:
    """Tenant-facing management of webhook endpoints."""

    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        secret_box: SecretBox,
        *,
        allow_private: bool,
    ) -> None:
        self._sessionmaker = sessionmaker
        self._secret_box = secret_box
        self._allow_private = allow_private

    async def create(
        self, tenant_id: uuid.UUID, url: str, events: Sequence[WebhookEvent]
    ) -> NewEndpoint:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            return await create_endpoint(
                session,
                self._secret_box,
                tenant_id=tenant_id,
                url=url,
                events=events,
                allow_private=self._allow_private,
            )

    async def all(self, tenant_id: uuid.UUID) -> list[WebhookEndpoint]:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            return await webhooks_db.list_endpoints(session)

    async def delete(self, tenant_id: uuid.UUID, endpoint_id: uuid.UUID) -> None:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            if not await webhooks_db.delete_endpoint(session, endpoint_id):
                raise NotFoundError("webhook endpoint not found")

    async def deliveries(
        self, tenant_id: uuid.UUID, endpoint_id: uuid.UUID
    ) -> list[WebhookDelivery]:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            if await webhooks_db.get_endpoint(session, endpoint_id) is None:
                raise NotFoundError("webhook endpoint not found")
            return await webhooks_db.list_deliveries(session, endpoint_id)


def event_payload(
    event: WebhookEvent, occurred_at: datetime, data: dict[str, Any]
) -> dict[str, Any]:
    return {"type": event.value, "timestamp": occurred_at.isoformat(), "data": data}


async def queue_event(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    event: WebhookEvent,
    event_id: uuid.UUID,
    occurred_at: datetime,
    data: dict[str, Any],
) -> list[uuid.UUID]:
    return await webhooks_db.queue_event(
        session,
        tenant_id=tenant_id,
        event=event,
        event_id=event_id,
        payload=event_payload(event, occurred_at, data),
    )


class WebhookSender:
    def __init__(
        self,
        http: httpx.AsyncClient,
        sessionmaker: async_sessionmaker[AsyncSession],
        secret_box: SecretBox,
        *,
        max_attempts: int,
        allow_private: bool,
        clock: Callable[[], datetime],
    ) -> None:
        self._http = http
        self._sessionmaker = sessionmaker
        self._secret_box = secret_box
        self._max_attempts = max_attempts
        self._allow_private = allow_private
        self._clock = clock

    async def deliver(self, tenant_id: uuid.UUID, delivery_id: uuid.UUID) -> None:
        """Send one queued delivery now, unless another worker already holds it."""
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            claimed = await webhooks_db.claim_one(session, delivery_id, lease=_LEASE)
        if claimed:
            await self._send(tenant_id, delivery_id)

    async def dispatch_due(self, *, batch_size: int = 50) -> int:
        """Send deliveries that are due: retries, and any whose immediate job was lost."""
        async with system_session(self._sessionmaker) as session:
            due = await webhooks_db.claim_due(session, batch_size=batch_size, lease=_LEASE)
        async with asyncio.TaskGroup() as group:
            for delivery_id, tenant_id in due:
                group.create_task(self._send(tenant_id, delivery_id))
        return len(due)

    async def _send(self, tenant_id: uuid.UUID, delivery_id: uuid.UUID) -> None:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            loaded = await webhooks_db.load_pending(session, delivery_id)
            if loaded is None:
                return
            delivery, endpoint = loaded
            secret = self._secret_box.decrypt(endpoint.secret_ciphertext, context=endpoint.id.bytes)
            attempt = delivery.attempts + 1
            message_id = str(delivery.event_id)
            body = json.dumps(delivery.payload, separators=(",", ":")).encode()
            url = endpoint.url

        status_code, error = await self._post(url, secret, message_id, body)
        next_attempt_at = None
        if error is not None and attempt < self._max_attempts:
            next_attempt_at = self._clock() + RETRY_DELAYS[min(attempt, len(RETRY_DELAYS)) - 1]
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            await webhooks_db.record_attempt(
                session,
                delivery_id,
                status_code=status_code,
                error=error,
                next_attempt_at=next_attempt_at,
            )
        outcome = "delivered" if error is None else ("retry" if next_attempt_at else "failed")
        WEBHOOK_DELIVERIES.labels(outcome).inc()
        logger.info(
            "webhook delivery %s attempt %d: %s",
            delivery_id,
            attempt,
            outcome,
            extra={"tenant_id": str(tenant_id), "status_code": status_code},
        )

    async def _post(
        self, url: str, secret: str, message_id: str, body: bytes
    ) -> tuple[int | None, str | None]:
        timestamp = int(self._clock().timestamp())
        headers = {
            "content-type": "application/json",
            "user-agent": f"contract-analyzer-webhooks/{__version__}",
            "webhook-id": message_id,
            "webhook-timestamp": str(timestamp),
            "webhook-signature": webhook_signing.sign(secret, message_id, timestamp, body),
        }
        try:
            await check_destination(url, allow_private=self._allow_private)
            async with self._http.stream("POST", url, content=body, headers=headers) as response:
                if response.is_success:
                    return response.status_code, None
                return response.status_code, f"HTTP {response.status_code}"
        except InvalidInputError as e:
            return None, str(e)
        except (httpx.HTTPError, OSError) as e:
            return None, f"{type(e).__name__}: {e}"
