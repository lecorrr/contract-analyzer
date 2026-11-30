import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import pytest
from qdrant_client import models as qm

from contract_analyzer.core import webhook_signing
from contract_analyzer.core.errors import ServiceUnavailableError
from contract_analyzer.core.terms import QuotedText
from tests.factories import CONTRACT_TEXT, terms_payload
from tests.integration.conftest import Harness, Tenant


def upload(text: str = CONTRACT_TEXT, name: str = "supply.txt") -> dict[str, Any]:
    return {"file": (name, text.encode(), "text/plain")}


async def create_ready_contract(harness: Harness, tenant: Tenant, text: str = CONTRACT_TEXT) -> str:
    harness.chat.structured.append(terms_payload())
    response = await harness.client.post(
        "/v1/contracts", files=upload(text), headers=tenant.headers
    )
    assert response.status_code == 201, response.text
    await harness.run_jobs()
    contract_id: str = response.json()["id"]
    return contract_id


async def test_upload_processes_the_contract_and_returns_grounded_terms(harness: Harness) -> None:
    tenant = await harness.tenant()
    harness.chat.structured.append(terms_payload())

    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    assert created.status_code == 201
    assert created.json()["status"] == "processing"
    assert created.headers["location"] == f"/v1/contracts/{created.json()['id']}"
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    assert detail["status"] == "ready"
    terms = detail["terms"]
    assert terms["governing_law"]["value"] == "New York"
    assert terms["renewal_notice_days"] == {
        "status": "found",
        "value": 60,
        "evidence": terms["renewal_notice_days"]["evidence"],
    }
    evidence = terms["agreement_date"]["evidence"]
    assert CONTRACT_TEXT[evidence["start"] : evidence["end"]] == evidence["text"]
    assert terms["non_compete"] == {"status": "absent", "value": None, "evidence": None}
    (extraction,) = detail["extractions"]
    assert extraction["status"] == "succeeded"
    assert extraction["strategy"] == "full_text"
    assert extraction["input_tokens"] == 1000
    assert Decimal(extraction["cost_usd"]) > 0


async def test_the_same_file_twice_returns_the_first_contract(harness: Harness) -> None:
    tenant = await harness.tenant()
    first = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)

    second = await harness.client.post(
        "/v1/contracts", files=upload(name="copy.txt"), headers=tenant.headers
    )

    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]


async def test_unverified_fields_are_stored_as_null_and_reported(harness: Harness) -> None:
    tenant = await harness.tenant()
    wrong = terms_payload(
        governing_law=QuotedText(value="Delaware", quote="governed by the laws of Delaware state")
    )
    harness.chat.structured.extend([wrong, wrong])

    created = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)
    await harness.run_jobs()

    detail = (await harness.client.get(created.headers["location"], headers=tenant.headers)).json()
    assert detail["terms"]["governing_law"] == {
        "status": "unverified",
        "value": None,
        "evidence": None,
    }
    assert detail["extractions"][0]["unverified_fields"] == ["governing_law"]


async def test_extraction_can_be_rerun_with_another_provider(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)
    harness.gemini.structured.append(terms_payload())

    response = await harness.client.post(
        f"/v1/contracts/{contract_id}/extractions",
        json={"provider": "gemini"},
        headers=tenant.headers,
    )
    assert response.status_code == 202
    await harness.run_jobs()

    extractions = (
        await harness.client.get(f"/v1/contracts/{contract_id}/extractions", headers=tenant.headers)
    ).json()
    assert [(e["provider"], e["status"]) for e in extractions] == [
        ("gemini", "succeeded"),
        ("openai", "succeeded"),
    ]


async def test_a_provider_without_a_key_is_refused(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)

    response = await harness.client.post(
        f"/v1/contracts/{contract_id}/extractions",
        json={"provider": "anthropic"},
        headers=tenant.headers,
    )

    assert response.status_code == 422
    assert "provider 'anthropic' is not configured" in response.json()["detail"]


async def test_contracts_are_paged_newest_first_with_a_cursor(harness: Harness) -> None:
    tenant = await harness.tenant()
    ids = []
    for number in range(5):
        text = f"CONTRACT {number}\nThe parties agree to terms number {number}."
        response = await harness.client.post(
            "/v1/contracts", files=upload(text), headers=tenant.headers
        )
        ids.append(response.json()["id"])

    seen: list[str] = []
    cursor = None
    while True:
        params: dict[str, Any] = {"limit": 2} | ({"cursor": cursor} if cursor else {})
        page = (
            await harness.client.get("/v1/contracts", params=params, headers=tenant.headers)
        ).json()
        seen.extend(item["id"] for item in page["items"])
        cursor = page["next_cursor"]
        if cursor is None:
            break

    assert seen == list(reversed(ids))


async def test_delete_removes_the_contract_and_its_search_entries(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)

    deleted = await harness.client.delete(f"/v1/contracts/{contract_id}", headers=tenant.headers)
    search = await harness.client.post(
        "/v1/search", json={"query": "governing law New York"}, headers=tenant.headers
    )

    assert deleted.status_code == 204
    assert search.json() == []
    missing = await harness.client.get(f"/v1/contracts/{contract_id}", headers=tenant.headers)
    assert missing.status_code == 404


async def test_search_finds_passages_by_keyword_and_meaning(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)

    hits = (
        await harness.client.post(
            "/v1/search",
            json={"query": "which state's law governs", "limit": 3},
            headers=tenant.headers,
        )
    ).json()

    assert hits[0]["contract_id"] == contract_id
    assert "laws of the State of New York" in hits[0]["text"]
    assert hits[0]["section"] == "5. Governing Law"


@pytest.mark.parametrize("data", [b"", b"\xff\xfe not utf-8"])
async def test_unreadable_uploads_are_refused_with_a_problem(harness: Harness, data: bytes) -> None:
    tenant = await harness.tenant()

    response = await harness.client.post(
        "/v1/contracts", files={"file": ("x.txt", data, "text/plain")}, headers=tenant.headers
    )

    assert response.status_code == 422
    assert response.headers["content-type"] == "application/problem+json"
    assert response.json()["code"] == "invalid_input"


async def vector_count(harness: Harness, contract_id: str) -> int:
    contract = qm.FieldCondition(key="contract_id", match=qm.MatchValue(value=contract_id))
    result = await harness.container.qdrant.count(
        harness.container.settings.qdrant_collection,
        count_filter=qm.Filter(must=[contract]),
        exact=True,
    )
    return result.count


async def test_a_delete_that_failed_at_the_index_is_finished_by_a_retry(
    harness: Harness, monkeypatch: pytest.MonkeyPatch
) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)
    url = f"/v1/contracts/{contract_id}"
    retriever = harness.container.retriever
    working = retriever.remove_contract

    async def unavailable(*_ids: object) -> None:
        raise ServiceUnavailableError("the search index is unavailable")

    indexed = await vector_count(harness, contract_id)
    monkeypatch.setattr(retriever, "remove_contract", unavailable)
    first = await harness.client.delete(url, headers=tenant.headers)
    monkeypatch.setattr(retriever, "remove_contract", working)
    second = await harness.client.delete(url, headers=tenant.headers)

    assert indexed > 0
    assert (first.status_code, second.status_code) == (503, 404)
    assert await vector_count(harness, contract_id) == 0


@pytest.mark.parametrize("settings_overrides", [{"max_upload_mb": 1}])
async def test_uploads_over_the_size_limit_are_refused(harness: Harness) -> None:
    tenant = await harness.tenant()

    response = await harness.client.post(
        "/v1/contracts",
        files={"file": ("big.txt", b"x" * (1024 * 1024 + 1), "text/plain")},
        headers=tenant.headers,
    )

    assert response.status_code == 413
    assert response.json()["code"] == "too_large"


@pytest.mark.parametrize("settings_overrides", [{"max_upload_mb": 1}])
async def test_an_oversized_upload_is_cut_off_before_the_api_key_is_checked(
    harness: Harness,
) -> None:
    boundary = "contract-analyzer-test"
    sent = 0

    async def streamed_body() -> AsyncIterator[bytes]:
        nonlocal sent
        yield (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
            'filename="big.txt"\r\nContent-Type: text/plain\r\n\r\n'
        ).encode()
        for _ in range(32):
            sent += 256 * 1024
            yield b"x" * (256 * 1024)
        yield f"\r\n--{boundary}--\r\n".encode()

    response = await harness.client.post(
        "/v1/contracts",
        content=streamed_body(),
        headers={"content-type": f"multipart/form-data; boundary={boundary}"},
    )

    assert response.status_code == 413
    assert response.json()["code"] == "too_large"
    assert sent <= 2 * 1024 * 1024


async def test_a_json_body_over_a_megabyte_is_refused_before_the_api_key_is_checked(
    harness: Harness,
) -> None:
    body = b'{"question": "' + b"x" * (2 * 1024 * 1024) + b'"}'

    response = await harness.client.post(
        "/v1/questions", content=body, headers={"content-type": "application/json"}
    )

    # A declared length over the limit is answered by Starlette's limiter itself, in plain
    # text, before routing reaches the authentication dependency.
    assert response.status_code == 413


async def test_corrections_are_validated_against_the_field_type(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)
    url = f"/v1/contracts/{contract_id}/corrections"

    bad = await harness.client.post(
        url, json={"field": "renewal_notice_days", "value": "sixty"}, headers=tenant.headers
    )
    good = await harness.client.post(
        url,
        json={"field": "renewal_notice_days", "value": 90, "note": "amended in 2025"},
        headers=tenant.headers,
    )

    assert bad.status_code == 422
    assert good.status_code == 201
    assert good.json()["value"] == 90


async def test_usage_reports_this_months_cost_by_model(harness: Harness) -> None:
    tenant = await harness.tenant(budget=Decimal("25.00"))
    await create_ready_contract(harness, tenant)

    usage = (await harness.client.get("/v1/usage", headers=tenant.headers)).json()

    assert Decimal(usage["budget_usd"]) == Decimal("25.00")
    kinds = {line["kind"] for line in usage["lines"]}
    assert kinds == {"extraction"}
    assert Decimal(usage["cost_usd"]) == Decimal("0.001650")


async def test_a_spent_budget_stops_new_uploads(harness: Harness) -> None:
    tenant = await harness.tenant(budget=Decimal("0.00"))

    response = await harness.client.post("/v1/contracts", files=upload(), headers=tenant.headers)

    assert response.status_code == 429
    assert response.json()["code"] == "budget_exceeded"
    assert int(response.headers["retry-after"]) > 0


async def test_webhooks_are_signed_and_delivered_after_processing(harness: Harness) -> None:
    tenant = await harness.tenant()
    created = (
        await harness.client.post(
            "/v1/webhooks",
            json={"url": "https://hooks.example.com/contracts", "events": ["extraction.succeeded"]},
            headers=tenant.headers,
        )
    ).json()
    listed = (await harness.client.get("/v1/webhooks", headers=tenant.headers)).json()

    contract_id = await create_ready_contract(harness, tenant)

    assert "secret" not in listed[0]
    (request,) = harness.receiver.requests
    body = request.content
    assert webhook_signing.verify(
        created["secret"],
        request.headers["webhook-id"],
        int(request.headers["webhook-timestamp"]),
        body,
        request.headers["webhook-signature"],
        now=int(request.headers["webhook-timestamp"]),
    )
    event = json.loads(body)
    assert event["type"] == "extraction.succeeded"
    assert event["data"]["contract_id"] == contract_id
    deliveries = (
        await harness.client.get(f"/v1/webhooks/{created['id']}/deliveries", headers=tenant.headers)
    ).json()
    assert deliveries[0]["status"] == "delivered"
