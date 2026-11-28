import asyncio
import os
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
from qdrant_client import AsyncQdrantClient

from contract_analyzer.core.sparse import encode_document, encode_query
from contract_analyzer.search.index import ChunkVectors, ContractIndex, IndexConfigError
from tests.integration.conftest import DatabaseUrls, Harness

TENANT_A = uuid.UUID("01900000-0000-7000-8000-00000000000a")
TENANT_B = uuid.UUID("01900000-0000-7000-8000-00000000000b")


async def test_health_reports_every_dependency(harness: Harness) -> None:
    live = await harness.client.get("/health/live")
    ready = await harness.client.get("/health/ready")

    assert live.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {
        "status": "ok",
        "checks": {"database": "ok", "redis": "ok", "qdrant": "ok"},
    }


async def test_metrics_label_requests_by_route_template(harness: Harness) -> None:
    tenant = await harness.tenant()
    await harness.client.get(f"/v1/contracts/{uuid.uuid4()}", headers=tenant.headers)

    metrics = (await harness.client.get("/metrics")).text

    assert 'route="/v1/contracts/{contract_id}",status="404"' in metrics
    assert "ca_llm_request_duration_seconds" in metrics


async def test_every_response_carries_a_request_id(harness: Harness) -> None:
    given = await harness.client.get("/health/live", headers={"X-Request-ID": "trace-123"})
    rejected = await harness.client.get("/health/live", headers={"X-Request-ID": "bad id\n"})

    assert given.headers["x-request-id"] == "trace-123"
    assert len(rejected.headers["x-request-id"]) == 32


async def test_unknown_routes_answer_with_a_problem(harness: Harness) -> None:
    response = await harness.client.get("/v1/nothing-here")

    assert response.status_code == 404
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "http_error"


def vectors(contract_id: uuid.UUID, text: str) -> ChunkVectors:
    dense = [1.0 if i == len(text) % 8 else 0.1 for i in range(8)]
    return ChunkVectors(uuid.uuid4(), contract_id, 0, dense, encode_document(text))


@pytest.fixture
async def index(qdrant_url: str) -> AsyncIterator[ContractIndex]:
    if qdrant_url == ":memory:":
        client = AsyncQdrantClient(location=":memory:")
    else:
        client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
    collection = f"index_test_{uuid.uuid4().hex[:8]}"
    index = ContractIndex(client, collection)
    await index.ensure_collection(8)
    yield index
    await client.delete_collection(collection)
    await client.close()


async def test_the_index_never_returns_another_tenants_chunks(index: ContractIndex) -> None:
    contract_a, contract_b = uuid.uuid4(), uuid.uuid4()
    await index.upsert(TENANT_A, [vectors(contract_a, "governing law of New York")])
    await index.upsert(TENANT_B, [vectors(contract_b, "governing law of New York")])
    query = encode_query("governing law")

    hits_a = await index.search(TENANT_A, [0.1] * 8, query, contract_ids=None, limit=5)
    scoped = await index.search(TENANT_A, [0.1] * 8, query, contract_ids=[contract_b], limit=5)
    empty_scope = await index.search(TENANT_A, [0.1] * 8, query, contract_ids=[], limit=5)

    assert [hit.contract_id for hit in hits_a] == [contract_a]
    assert scoped == []
    assert empty_scope == []


async def test_deleting_a_contract_removes_only_its_vectors(index: ContractIndex) -> None:
    keep, drop = uuid.uuid4(), uuid.uuid4()
    await index.upsert(
        TENANT_A, [vectors(keep, "exclusive distributor"), vectors(drop, "exclusive")]
    )

    await index.delete_contract(TENANT_A, drop)
    hits = await index.search(
        TENANT_A, [0.1] * 8, encode_query("exclusive"), contract_ids=None, limit=5
    )

    assert [hit.contract_id for hit in hits] == [keep]


async def test_a_collection_another_process_created_first_is_accepted(
    qdrant_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if qdrant_url == ":memory:":
        pytest.skip("the race needs a Qdrant server shared by two processes")
    client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
    collection = f"race_test_{uuid.uuid4().hex[:8]}"
    try:
        await ContractIndex(client, collection).ensure_collection(8)
        # The API and the worker start together: both see no collection, then both create it.
        monkeypatch.setattr(client, "collection_exists", AsyncMock(return_value=False))

        await ContractIndex(client, collection).ensure_collection(8)

        monkeypatch.undo()
        assert await ContractIndex(client, collection).is_ready()
    finally:
        await client.delete_collection(collection)
        await client.close()


async def test_a_dimension_change_is_refused_instead_of_corrupting_the_index(
    index: ContractIndex,
) -> None:
    with pytest.raises(IndexConfigError, match="has dense size 8 but EMBEDDING_DIMENSIONS is 16"):
        await index.ensure_collection(16)


async def test_migrations_match_the_models_and_downgrade_cleanly(database: DatabaseUrls) -> None:
    env = os.environ | {"MIGRATIONS_DATABASE_URL": database.owner}

    def alembic(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "alembic", *args],
            check=False,
            capture_output=True,
            text=True,
            env=env,
        )

    check = await asyncio.to_thread(alembic, "check")
    assert check.returncode == 0, check.stdout + check.stderr
    for step in (("downgrade", "base"), ("upgrade", "head")):
        result = await asyncio.to_thread(alembic, *step)
        assert result.returncode == 0, result.stderr
