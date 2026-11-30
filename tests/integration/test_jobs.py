import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from arq.constants import retry_key_prefix
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.usage import Usage
from contract_analyzer.services.jobs import PROCESS_CONTRACT
from tests.factories import terms_payload
from tests.integration.conftest import Harness, Tenant
from tests.integration.test_contracts_api import upload


async def subscribe(harness: Harness, tenant: Tenant, events: list[str]) -> str:
    response = await harness.client.post(
        "/v1/webhooks",
        json={"url": "https://hooks.example.com/x", "events": events},
        headers=tenant.headers,
    )
    endpoint_id: str = response.json()["id"]
    return endpoint_id


async def test_a_transient_provider_error_is_retried_by_the_worker(harness: Harness) -> None:
    tenant = await harness.tenant()
    harness.chat.structured.extend([ProviderError("HTTP 429", transient=True), terms_payload()])
    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)

    await harness.run_jobs()
    # arq deferred the retry by 30 seconds; make it due now.
    await _make_deferred_jobs_due(harness)
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    assert detail["status"] == "ready"


async def test_a_permanent_error_fails_the_run_and_notifies(harness: Harness) -> None:
    tenant = await harness.tenant()
    await subscribe(harness, tenant, ["extraction.failed"])
    harness.chat.structured.append(ProviderError("HTTP 401: invalid key", transient=False))

    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    assert detail["status"] == "failed"
    assert detail["error"] == "HTTP 401: invalid key"
    assert detail["extractions"][0]["status"] == "failed"
    (request,) = harness.receiver.requests
    assert json.loads(request.content)["type"] == "extraction.failed"


async def test_tokens_of_unusable_replies_count_toward_the_budget(harness: Harness) -> None:
    tenant = await harness.tenant(budget=Decimal("25.00"))
    harness.chat.structured.extend(
        [
            ProviderOutputError("cut off", usage=Usage(1000, 200)),
            ProviderOutputError("cut off again", usage=Usage(1000, 200)),
        ]
    )

    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    usage = (await harness.client.get("/v1/usage", headers=tenant.headers)).json()
    assert detail["status"] == "failed"
    assert Decimal(usage["cost_usd"]) == Decimal("0.003300")


async def test_a_run_counts_the_unusable_reply_it_retried_after(harness: Harness) -> None:
    tenant = await harness.tenant(budget=Decimal("25.00"))
    harness.chat.structured.extend(
        [ProviderOutputError("cut off", usage=Usage(1000, 200)), terms_payload()]
    )

    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    usage = (await harness.client.get("/v1/usage", headers=tenant.headers)).json()
    assert detail["status"] == "ready"
    assert Decimal(detail["extractions"][0]["cost_usd"]) == Decimal("0.003300")
    assert Decimal(usage["cost_usd"]) == Decimal("0.003300")


async def test_a_failed_delivery_is_retried_by_the_dispatcher(
    harness: Harness, owner_engine: AsyncEngine
) -> None:
    tenant = await harness.tenant()
    endpoint_id = await subscribe(harness, tenant, ["extraction.succeeded"])
    harness.receiver.statuses.append(500)
    harness.chat.structured.append(terms_payload())
    await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    deliveries_url = f"/v1/webhooks/{endpoint_id}/deliveries"
    (first,) = (await harness.client.get(deliveries_url, headers=tenant.headers)).json()
    assert (first["status"], first["attempts"], first["last_status_code"]) == ("pending", 1, 500)
    retry_at = datetime.fromisoformat(first["next_attempt_at"])
    assert timedelta(seconds=25) < retry_at - datetime.now(UTC) <= timedelta(seconds=31)

    async with owner_engine.begin() as connection:
        await connection.execute(
            text("UPDATE webhook_deliveries SET next_attempt_at = now() - interval '1 second'")
        )
    sent = await harness.container.webhook_sender.dispatch_due()

    (retried,) = (await harness.client.get(deliveries_url, headers=tenant.headers)).json()
    assert sent == 1
    assert (retried["status"], retried["attempts"]) == ("delivered", 2)
    assert len(harness.receiver.requests) == 2
    assert harness.receiver.requests[0].headers["webhook-id"] == retried["event_id"]


async def test_the_dispatcher_ignores_deliveries_that_are_not_due(harness: Harness) -> None:
    tenant = await harness.tenant()
    await subscribe(harness, tenant, ["extraction.succeeded"])
    harness.receiver.statuses.append(503)
    harness.chat.structured.append(terms_payload())
    await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    assert await harness.container.webhook_sender.dispatch_due() == 0
    assert len(harness.receiver.requests) == 1


@pytest.mark.parametrize("settings_overrides", [{"worker_job_deadline_s": 0.5}])
async def test_a_job_past_its_deadline_fails_and_can_be_run_again(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant = await harness.tenant()

    async def hangs(**_request: object) -> None:
        await asyncio.sleep(60)

    monkeypatch.setattr(harness.chat, "generate_structured", hangs)
    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    location = created.headers["location"]
    detail = (await harness.client.get(location, headers=tenant.headers)).json()
    assert (detail["status"], detail["error"]) == ("failed", "the job did not finish within 0.5 s")

    monkeypatch.undo()
    harness.chat.structured.append(terms_payload())
    again = await harness.client.post(f"{location}/extractions", json={}, headers=tenant.headers)
    await harness.run_jobs()

    assert again.status_code == 202
    detail = (await harness.client.get(location, headers=tenant.headers)).json()
    assert detail["status"] == "ready"


async def test_a_job_cut_short_on_every_try_is_recorded_as_failed(harness: Harness) -> None:
    tenant = await harness.tenant()
    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    location = created.headers["location"]
    (extraction,) = (await harness.client.get(location, headers=tenant.headers)).json()[
        "extractions"
    ]
    # arq counts a try when it starts one; four that never finished, as after crashes.
    await harness.container.redis.set(f"{retry_key_prefix}{PROCESS_CONTRACT}:{extraction['id']}", 4)

    await harness.run_jobs()

    detail = (await harness.client.get(location, headers=tenant.headers)).json()
    assert (detail["status"], detail["error"]) == (
        "failed",
        "the job stopped 4 times before finishing",
    )
    assert harness.chat.calls == []


async def _make_deferred_jobs_due(harness: Harness) -> None:
    redis = harness.container.redis
    queued = await redis.zrange("arq:queue", 0, -1, withscores=True)
    for job_id, _ in queued:
        await redis.zadd("arq:queue", {job_id: 0})
