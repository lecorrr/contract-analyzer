import json
from typing import Any

import pytest

from contract_analyzer.core.errors import ProviderError
from contract_analyzer.llm.scripted import ScriptedTurn
from contract_analyzer.llm.types import ToolCall
from tests.integration.conftest import Harness
from tests.integration.test_contracts_api import create_ready_contract


def parse_sse(body: str) -> list[tuple[str, Any]]:
    events = []
    for block in body.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in fields:
            events.append((fields["event"], json.loads(fields["data"])))
    return events


def script_answer(harness: Harness, answer: str) -> None:
    search = ToolCall("call_1", "search_clauses", json.dumps({"query": "governing law"}))
    harness.chat.turns.extend([ScriptedTurn("", (search,)), ScriptedTurn(answer)])


async def test_a_question_is_answered_from_the_contracts_with_citations(harness: Harness) -> None:
    tenant = await harness.tenant()
    contract_id = await create_ready_contract(harness, tenant)
    script_answer(harness, "New York law governs the supply agreement [S1].")

    response = await harness.client.post(
        "/v1/questions", json={"question": "Which law governs?"}, headers=tenant.headers
    )

    answer = response.json()
    assert response.status_code == 200
    assert answer["grounded"] is True
    assert answer["steps"] == 2
    citation = answer["citations"][0]
    assert (citation["id"], citation["kind"], citation["contract_id"]) == (
        "S1",
        "clause",
        contract_id,
    )
    tool_result = harness.chat.calls[-1].messages[-1].content
    assert '<source id="S1" contract="SUPPLY AGREEMENT"' in tool_result
    usage = (await harness.client.get("/v1/usage", headers=tenant.headers)).json()
    assert {line["kind"] for line in usage["lines"]} == {"extraction", "question"}


async def test_the_stream_sends_tool_delta_and_done_events(harness: Harness) -> None:
    tenant = await harness.tenant()
    await create_ready_contract(harness, tenant)
    script_answer(harness, "New York law governs [S1].")

    response = await harness.client.post(
        "/v1/questions/stream", json={"question": "Which law governs?"}, headers=tenant.headers
    )

    assert response.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(response.text)
    kinds = [kind for kind, _ in events]
    assert kinds[0] == "tool"
    assert kinds[-1] == "done"
    streamed = "".join(data["text"] for kind, data in events if kind == "delta")
    assert streamed == "New York law governs [S1]."
    assert events[-1][1]["citations"][0]["id"] == "S1"


async def test_a_provider_failure_mid_stream_ends_with_an_error_event(harness: Harness) -> None:
    tenant = await harness.tenant()
    harness.chat.turns.append(ProviderError("openai: HTTP 503", transient=True))

    response = await harness.client.post(
        "/v1/questions/stream", json={"question": "Which law governs?"}, headers=tenant.headers
    )

    assert response.status_code == 200
    assert parse_sse(response.text)[-1] == (
        "error",
        {"code": "provider_error", "detail": "openai: HTTP 503"},
    )


async def test_a_provider_failure_without_streaming_is_a_502(harness: Harness) -> None:
    tenant = await harness.tenant()
    harness.chat.turns.append(ProviderError("openai: HTTP 503", transient=True))

    response = await harness.client.post(
        "/v1/questions", json={"question": "Which law governs?"}, headers=tenant.headers
    )

    assert response.status_code == 502
    assert response.json()["code"] == "provider_error"


@pytest.mark.parametrize("settings_overrides", [{"question_rate_limit_per_minute": 2}])
async def test_questions_have_their_own_stricter_rate_limit(harness: Harness) -> None:
    tenant = await harness.tenant()
    for _ in range(2):
        harness.chat.turns.append(ScriptedTurn("The contracts do not say."))
        ok = await harness.client.post(
            "/v1/questions", json={"question": "Anything?"}, headers=tenant.headers
        )
        assert ok.status_code == 200

    limited = await harness.client.post(
        "/v1/questions", json={"question": "Anything?"}, headers=tenant.headers
    )
    listing = await harness.client.get("/v1/contracts", headers=tenant.headers)

    assert limited.status_code == 429
    assert limited.json()["code"] == "rate_limited"
    assert int(limited.headers["retry-after"]) >= 1
    assert limited.headers["ratelimit-remaining"] == "0"
    assert listing.status_code == 200
