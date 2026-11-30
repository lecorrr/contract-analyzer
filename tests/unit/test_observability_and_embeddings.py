import json
import logging
from typing import Any

import httpx2
import pytest
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from prometheus_client import REGISTRY

from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.embeddings.gemini_embeddings import GeminiEmbedder
from contract_analyzer.embeddings.hashing import HashingEmbedder
from contract_analyzer.embeddings.openai_embeddings import OpenAIEmbedder
from contract_analyzer.embeddings.types import EmbeddingTask
from contract_analyzer.llm.instrumented import InstrumentedChatModel
from contract_analyzer.llm.scripted import ScriptedChatModel, ScriptedTurn
from contract_analyzer.llm.types import Message
from contract_analyzer.logs import JsonFormatter, request_id
from tests.factories import terms_payload
from tests.unit.test_providers import Recorder, Reply, refuse_connection, reply


def test_json_logs_carry_the_request_id_and_only_allowed_extra_fields() -> None:
    record = logging.LogRecord(
        "contract_analyzer.test", logging.INFO, __file__, 1, "%s done", ("job",), None
    )
    record.tenant_id = "t-1"
    record.contract_text = "confidential clause"
    token = request_id.set("req-9")
    try:
        entry = json.loads(JsonFormatter().format(record))
    finally:
        request_id.reset(token)

    assert entry["message"] == "job done"
    assert entry["request_id"] == "req-9"
    assert entry["tenant_id"] == "t-1"
    assert "contract_text" not in entry
    assert entry["service"] == "contract-analyzer"


def test_json_logs_include_the_exception() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.LogRecord("x", logging.ERROR, __file__, 1, "failed", (), None)
        record.exc_info = __import__("sys").exc_info()

    entry = json.loads(JsonFormatter().format(record))

    assert "ValueError: boom" in entry["exception"]


def _count(labels: dict[str, str]) -> float:
    value = REGISTRY.get_sample_value("ca_llm_request_duration_seconds_count", labels)
    return value or 0.0


async def test_instrumented_models_record_latency_by_outcome() -> None:
    inner = ScriptedChatModel(provider="metrics-test", model="m1")
    inner.structured.extend([terms_payload(), ProviderError("down", transient=True)])
    inner.turns.append(ScriptedTurn("hi"))
    model = InstrumentedChatModel(inner)
    labels = {"provider": "metrics-test", "model": "m1"}

    await model.generate_structured(
        system="s", messages=[Message.user("u")], schema=type(terms_payload()), max_output_tokens=10
    )
    with pytest.raises(ProviderError):
        await model.generate_structured(
            system="s",
            messages=[Message.user("u")],
            schema=type(terms_payload()),
            max_output_tokens=10,
        )
    events = [
        e async for e in model.stream_turn(system="s", messages=[], tools=[], max_output_tokens=5)
    ]

    assert len(events) == 2
    assert _count(labels | {"operation": "structured", "outcome": "ok"}) == 1
    assert _count(labels | {"operation": "structured", "outcome": "transient_error"}) == 1
    assert _count(labels | {"operation": "stream", "outcome": "ok"}) == 1


def openai_embedder(recorder: Recorder) -> OpenAIEmbedder:
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://openai.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    return OpenAIEmbedder(client, "text-embedding-3-small", 4)


def gemini_embedder(recorder: Recorder) -> GeminiEmbedder:
    client = genai.Client(
        api_key="test",
        http_options=genai_types.HttpOptions(
            httpx_async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder))
        ),
    )
    return GeminiEmbedder(client, "gemini-embedding-001", 4)


def openai_embeddings(request: Any) -> Reply:
    inputs = json.loads(request.content)["input"]
    data = [
        {"object": "embedding", "index": i, "embedding": [float(i)] * 4}
        for i in reversed(range(len(inputs)))
    ]
    return reply(
        200,
        {
            "object": "list",
            "data": data,
            "model": "text-embedding-3-small",
            "usage": {"prompt_tokens": 3 * len(inputs), "total_tokens": 3 * len(inputs)},
        },
    )


async def test_openai_embeddings_keep_input_order_and_batch_large_inputs() -> None:
    recorder = Recorder(openai_embeddings)

    result = await openai_embedder(recorder).embed(
        [f"text {i}" for i in range(130)], EmbeddingTask.DOCUMENT
    )

    assert len(recorder.bodies) == 2
    assert recorder.bodies[0]["dimensions"] == 4
    assert result.vectors[1] == [1.0] * 4
    assert result.vectors[129] == [1.0] * 4
    assert result.billed_tokens == 390


@pytest.mark.parametrize(
    ("error", "transient"),
    [
        ({"message": "slow down"}, True),
        (
            {
                "message": "You exceeded your current quota",
                "type": "insufficient_quota",
                "code": "insufficient_quota",
            },
            False,
        ),
    ],
)
async def test_openai_embeddings_retry_a_rate_limit_but_not_a_used_up_quota(
    error: dict[str, str], transient: bool
) -> None:
    recorder = Recorder(lambda _: reply(429, {"error": error}))

    with pytest.raises(ProviderError, match="openai embeddings: HTTP 429") as raised:
        await openai_embedder(recorder).embed(["a"], EmbeddingTask.QUERY)
    assert raised.value.transient is transient


async def test_gemini_embeddings_use_retrieval_task_types() -> None:
    recorder = Recorder(
        lambda _: reply(200, {"embeddings": [{"values": [0.5] * 4}, {"values": [0.25] * 4}]})
    )

    result = await gemini_embedder(recorder).embed(
        ["passage one", "passage two"], EmbeddingTask.DOCUMENT
    )

    assert result.vectors == [[0.5] * 4, [0.25] * 4]
    request = recorder.body["requests"][0]
    assert request["taskType"] == "RETRIEVAL_DOCUMENT"
    assert request["outputDimensionality"] == 4
    assert result.billed_tokens > 0


@pytest.mark.parametrize(("retry_delay", "transient"), [("13s", True), ("30838.849619592s", False)])
async def test_gemini_embeddings_retry_a_rate_limit_but_not_a_used_up_quota(
    retry_delay: str, transient: bool
) -> None:
    retry_info = {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
    error = {"code": 429, "message": "You exceeded your current quota", "details": [retry_info]}
    recorder = Recorder(lambda _: reply(429, {"error": error}))

    with pytest.raises(ProviderError, match="gemini embeddings: HTTP 429") as raised:
        await gemini_embedder(recorder).embed(["a"], EmbeddingTask.QUERY)
    assert raised.value.transient is transient


async def test_gemini_embeddings_retry_a_connection_error() -> None:
    with pytest.raises(ProviderError, match="gemini embeddings: ConnectError") as raised:
        await gemini_embedder(Recorder(refuse_connection)).embed(["a"], EmbeddingTask.QUERY)
    assert raised.value.transient is True


async def test_gemini_embeddings_that_do_not_match_the_input_are_refused() -> None:
    recorder = Recorder(lambda _: reply(200, {"embeddings": [{"values": [0.5] * 4}]}))

    with pytest.raises(ProviderOutputError, match="does not match the input"):
        await gemini_embedder(recorder).embed(["one", "two"], EmbeddingTask.QUERY)


async def test_hashing_embeddings_are_unit_vectors_and_handle_empty_text() -> None:
    embedder = HashingEmbedder(dimensions=16)

    result = await embedder.embed(["termination notice", ""], EmbeddingTask.QUERY)

    assert sum(v * v for v in result.vectors[0]) == pytest.approx(1.0)
    assert result.vectors[1][0] == 1.0
