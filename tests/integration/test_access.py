import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from contract_analyzer.core.enums import Scope
from contract_analyzer.db.session import tenant_session
from contract_analyzer.services import auth
from tests.integration.conftest import Harness
from tests.integration.test_contracts_api import create_ready_contract, upload


async def test_requests_without_a_valid_key_get_401(harness: Harness) -> None:
    missing = await harness.client.get("/v1/contracts")
    wrong = await harness.client.get(
        "/v1/contracts", headers={"Authorization": "Bearer ca_000000000000_" + "x" * 43}
    )

    for response in (missing, wrong):
        assert response.status_code == 401
        assert response.headers["www-authenticate"] == "Bearer"
        assert response.json()["code"] == "unauthorized"


async def test_a_revoked_key_stops_working(harness: Harness) -> None:
    tenant = await harness.tenant()
    prefix = tenant.api_key.split("_")[1]

    assert await auth.revoke_api_key(harness.container.sessionmaker, prefix)
    response = await harness.client.get("/v1/contracts", headers=tenant.headers)

    assert response.status_code == 401


@pytest.mark.parametrize(
    ("method", "path", "scope"),
    [
        ("POST", "/v1/contracts", Scope.CONTRACTS_WRITE),
        ("POST", "/v1/questions", Scope.QUESTIONS_ASK),
        ("GET", "/v1/webhooks", Scope.WEBHOOKS_MANAGE),
    ],
)
async def test_a_key_without_the_scope_gets_403(
    harness: Harness, method: str, path: str, scope: Scope
) -> None:
    tenant = await harness.tenant(scopes=[Scope.CONTRACTS_READ])

    response = await harness.client.request(method, path, headers=tenant.headers)

    assert response.status_code == 403
    assert scope.value in response.json()["detail"]


CROSS_TENANT_ROUTES = [
    ("GET", "/v1/contracts/{id}", None),
    ("DELETE", "/v1/contracts/{id}", None),
    ("POST", "/v1/contracts/{id}/extractions", {}),
    ("GET", "/v1/contracts/{id}/extractions", None),
    ("POST", "/v1/contracts/{id}/corrections", {"field": "exclusivity", "value": True}),
]


@pytest.mark.parametrize(("method", "path", "body"), CROSS_TENANT_ROUTES)
async def test_another_tenants_contract_is_not_found(
    harness: Harness, method: str, path: str, body: dict[str, object] | None
) -> None:
    owner = await harness.tenant()
    intruder = await harness.tenant()
    contract_id = await create_ready_contract(harness, owner)

    response = await harness.client.request(
        method, path.format(id=contract_id), json=body, headers=intruder.headers
    )

    assert response.status_code == 404
    still_there = await harness.client.get(f"/v1/contracts/{contract_id}", headers=owner.headers)
    assert still_there.status_code == 200


async def test_another_tenants_webhook_is_not_found(harness: Harness) -> None:
    owner = await harness.tenant()
    intruder = await harness.tenant()
    endpoint = (
        await harness.client.post(
            "/v1/webhooks",
            json={"url": "https://hooks.example.com/a", "events": ["extraction.failed"]},
            headers=owner.headers,
        )
    ).json()

    for method, path in [
        ("DELETE", f"/v1/webhooks/{endpoint['id']}"),
        ("GET", f"/v1/webhooks/{endpoint['id']}/deliveries"),
    ]:
        response = await harness.client.request(method, path, headers=intruder.headers)
        assert response.status_code == 404


async def test_search_list_and_questions_only_see_the_callers_contracts(harness: Harness) -> None:
    owner = await harness.tenant()
    intruder = await harness.tenant()
    contract_id = await create_ready_contract(harness, owner)

    listed = await harness.client.get("/v1/contracts", headers=intruder.headers)
    searched = await harness.client.post(
        "/v1/search", json={"query": "governing law New York"}, headers=intruder.headers
    )
    scoped = await harness.client.post(
        "/v1/questions",
        json={"question": "What law governs?", "contract_ids": [contract_id]},
        headers=intruder.headers,
    )

    assert listed.json()["items"] == []
    assert searched.json() == []
    assert scoped.status_code == 422
    assert "unknown contract ids" in scoped.json()["detail"]


async def test_row_level_security_hides_other_tenants_even_from_raw_sql(harness: Harness) -> None:
    owner = await harness.tenant()
    other = await harness.tenant()
    await harness.client.post("/v1/contracts", files=upload(), headers=owner.headers)
    sessionmaker = harness.container.sessionmaker

    async with tenant_session(sessionmaker, other.id) as session:
        visible = await session.scalar(text("SELECT count(*) FROM contracts"))
    async with sessionmaker() as session:
        without_tenant = await session.scalar(text("SELECT count(*) FROM contracts"))
    async with tenant_session(sessionmaker, owner.id) as session:
        own = await session.scalar(text("SELECT count(*) FROM contracts"))

    assert (visible, without_tenant, own) == (0, 0, 1)


async def test_a_child_row_cannot_point_at_another_tenants_contract(harness: Harness) -> None:
    owner = await harness.tenant()
    other = await harness.tenant()
    created = await harness.client.post("/v1/contracts", files=upload(), headers=owner.headers)
    contract_id = uuid.UUID(created.json()["id"])

    with pytest.raises(IntegrityError, match="contract_chunks_contract_fkey"):
        async with tenant_session(harness.container.sessionmaker, other.id) as session:
            await session.execute(
                text(
                    "INSERT INTO contract_chunks (id, tenant_id, contract_id, ordinal, char_start, "
                    "char_end) VALUES (:id, :tenant, :contract, 0, 0, 10)"
                ),
                {"id": uuid.uuid4(), "tenant": other.id, "contract": contract_id},
            )
