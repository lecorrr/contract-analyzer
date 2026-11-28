import asyncio
import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from redis.exceptions import ConnectionError as RedisConnectionError

from contract_analyzer import cli, worker
from contract_analyzer.container import build_container
from contract_analyzer.llm.instrumented import InstrumentedChatModel
from contract_analyzer.settings import Settings
from tests.factories import terms_payload
from tests.integration.conftest import WEBHOOK_KEY, DatabaseUrls, Harness
from tests.integration.test_contracts_api import create_ready_contract, upload


async def run_cli(monkeypatch: pytest.MonkeyPatch, database: DatabaseUrls, *args: str) -> str:
    monkeypatch.setenv("DATABASE_URL", database.app)
    output = StringIO()

    def call() -> int:
        with redirect_stdout(output):
            return cli.main(list(args))

    assert await asyncio.to_thread(call) == 0
    return output.getvalue().strip()


async def test_admin_commands_create_a_tenant_and_a_working_key(
    harness: Harness, database: DatabaseUrls, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant_id = await run_cli(
        monkeypatch, database, "create-tenant", "Acme Legal", "--monthly-budget", "50"
    )
    key = await run_cli(monkeypatch, database, "create-key", tenant_id, "--scope", "contracts:read")

    allowed = await harness.client.get("/v1/contracts", headers={"Authorization": f"Bearer {key}"})
    refused = await harness.client.post(
        "/v1/contracts", files=upload(), headers={"Authorization": f"Bearer {key}"}
    )
    await run_cli(monkeypatch, database, "revoke-key", key.split("_")[1])
    revoked = await harness.client.get("/v1/contracts", headers={"Authorization": f"Bearer {key}"})

    assert (allowed.status_code, refused.status_code, revoked.status_code) == (200, 403, 401)


async def test_corrections_export_as_evaluation_cases(
    harness: Harness, database: DatabaseUrls, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)
    await harness.client.post(
        f"/v1/contracts/{contract_id}/corrections",
        json={"field": "governing_law", "value": "Delaware", "note": "amended"},
        headers=tenant.headers,
    )
    output = tmp_path / "cases.jsonl"

    await run_cli(
        monkeypatch, database, "export-corrections", str(tenant.id), "--output", str(output)
    )

    (case,) = [json.loads(line) for line in output.read_text().splitlines()]
    assert case["contract_id"] == contract_id
    assert (case["field"], case["expected"], case["origin"]) == (
        "governing_law",
        "Delaware",
        "reviewer-correction",
    )


async def test_rerunning_while_still_processing_is_a_conflict(harness: Harness) -> None:
    tenant = await harness.tenant()
    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)

    response = await harness.client.post(
        f"{created.headers['location']}/extractions", json={}, headers=tenant.headers
    )

    assert response.status_code == 409


async def test_when_the_queue_is_down_the_upload_fails_visibly(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant = await harness.tenant()

    async def refuse(*args: Any, **kwargs: Any) -> None:
        raise RedisConnectionError("connection refused")

    monkeypatch.setattr(harness.container.redis, "enqueue_job", refuse)
    response = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    monkeypatch.undo()
    listed = (await harness.client.get("/v1/contracts", headers=tenant.headers)).json()

    assert response.status_code == 503
    assert listed["items"][0]["status"] == "failed"
    assert "could not queue processing" in listed["items"][0]["error"]


async def test_a_crashed_run_fails_the_contract_and_can_be_run_again(harness: Harness) -> None:
    tenant = await harness.tenant()
    harness.chat.structured.append(ValueError("unexpected bug"))
    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()
    failed = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()

    harness.chat.structured.append(terms_payload())
    await harness.client.post(
        f"{created.headers['location']}/extractions", json={}, headers=tenant.headers
    )
    await harness.run_jobs()
    ready = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()

    assert (failed["status"], failed["error"]) == ("failed", "internal error")
    assert ready["status"] == "ready"


async def test_the_container_wires_every_configured_provider(
    database: DatabaseUrls, redis_url: str, qdrant_url: str
) -> None:
    settings = Settings(
        _env_file=None,
        database_url=database.app,
        redis_url=redis_url,
        qdrant_url=qdrant_url,
        qdrant_collection="wiring_test",
        openai_api_key=SecretStr("sk-unused"),
        anthropic_api_key=SecretStr("sk-ant-unused"),
        gemini_api_key=SecretStr("g-unused"),
        webhook_secret_key=SecretStr(WEBHOOK_KEY),
    )

    async with build_container(settings) as container:
        models = {name: (type(m).__name__, m.model) for name, m in container.chat_models.items()}
        assert all(isinstance(m, InstrumentedChatModel) for m in container.chat_models.values())
        embedder = container.retriever.embedder
        assert (embedder.provider, embedder.model, embedder.dimensions) == (
            "openai",
            "text-embedding-3-small",
            768,
        )
        assert await container.index.is_ready()
        await container.qdrant.delete_collection("wiring_test")

    assert models == {
        "openai": ("InstrumentedChatModel", "gpt-5.4-mini"),
        "anthropic": ("InstrumentedChatModel", "claude-haiku-5-5"),
        "gemini": ("InstrumentedChatModel", "gemini-3.5-flash"),
    }


async def test_worker_startup_builds_and_shutdown_closes_the_container(settings: Settings) -> None:
    # The real embedder has other dimensions than the test one, so it needs its own collection.
    worker_settings = settings.model_copy(update={"qdrant_collection": "worker_startup_test"})
    ctx: dict[str, Any] = {"settings": worker_settings}

    await worker.startup(ctx)
    container = ctx["container"]
    assert container.settings is worker_settings
    await container.qdrant.delete_collection("worker_startup_test")
    await worker.shutdown(ctx)
