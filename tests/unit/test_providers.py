"""Adapters against each provider's wire format, through the official SDKs, with no network.

The responses follow the documented HTTP formats of each API, so these tests check our
parsing of SDK objects. The live tests in tests/live check the same calls on the real APIs.
"""

import json
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import httpx
import httpx2
import pytest
from anthropic import AsyncAnthropic, transform_schema
from google import genai
from google.genai import types as genai_types
from openai import AsyncOpenAI
from pydantic import BaseModel

from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.terms import TermsPayload
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.anthropic_chat import AnthropicChatModel
from contract_analyzer.llm.gemini_chat import GeminiChatModel
from contract_analyzer.llm.openai_chat import OpenAIChatModel
from contract_analyzer.llm.types import (
    ChatModel,
    Message,
    StreamEvent,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
)
from tests.factories import terms_payload


class Verdict(BaseModel):
    answer: str
    confident: bool


SEARCH_TOOL = ToolSpec(
    "search_clauses",
    "Search contract text.",
    {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
)


@dataclass(frozen=True)
class Reply:
    status: int = 200
    body: bytes = b""
    content_type: str = "application/json"


def reply(status: int, payload: object) -> Reply:
    return Reply(status, json.dumps(payload).encode())


def sse(*events: tuple[str | None, dict[str, Any] | str]) -> Reply:
    lines = []
    for event, data in events:
        if event:
            lines.append(f"event: {event}")
        lines.append(f"data: {data if isinstance(data, str) else json.dumps(data)}\n")
    return Reply(200, "\n".join(lines).encode(), "text/event-stream")


def refuse_connection(request: Any) -> Reply:
    raise httpx2.ConnectError("connection refused", request=request)


class Recorder:
    """A mock transport for httpx (OpenAI) and httpx2 (Anthropic, Gemini) alike."""

    def __init__(self, respond: Callable[[Any], Reply]) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self._respond = respond

    def __call__(self, request: Any) -> Any:
        self.paths.append(request.url.path)
        self.bodies.append(json.loads(request.content) if request.content else {})
        result = self._respond(request)
        module = httpx2 if isinstance(request, httpx2.Request) else httpx
        return module.Response(
            result.status, headers={"content-type": result.content_type}, content=result.body
        )

    @property
    def body(self) -> dict[str, Any]:
        return self.bodies[-1]


def openai_model(recorder: Recorder) -> OpenAIChatModel:
    client = AsyncOpenAI(
        api_key="test",
        base_url="https://openai.test/v1",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    return OpenAIChatModel(client, "gpt-5.4-mini")


def anthropic_model(recorder: Recorder) -> AnthropicChatModel:
    client = AsyncAnthropic(
        api_key="test",
        base_url="https://anthropic.test",
        max_retries=0,
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder)),
    )
    return AnthropicChatModel(client, "claude-haiku-5-5")


def gemini_model(recorder: Recorder) -> GeminiChatModel:
    client = genai.Client(
        api_key="test",
        http_options=genai_types.HttpOptions(
            httpx_async_client=httpx2.AsyncClient(transport=httpx2.MockTransport(recorder))
        ),
    )
    return GeminiChatModel(client, "gemini-3.8-flash")


async def collect(model: ChatModel, **kwargs: Any) -> list[StreamEvent]:
    defaults: dict[str, Any] = {
        "system": "Be brief.",
        "messages": [Message.user("Notice period?")],
        "tools": [SEARCH_TOOL],
        "max_output_tokens": 500,
    }
    return [event async for event in model.stream_turn(**(defaults | kwargs))]


def openai_completion(
    content: str, *, refusal: str | None = None, finish: str = "stop"
) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "created": 1,
        "model": "gpt-5.4-mini",
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "message": {"role": "assistant", "content": content, "refusal": refusal},
            }
        ],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 30,
            "total_tokens": 150,
            "prompt_tokens_details": {"cached_tokens": 100},
        },
    }


def openai_chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "gpt-5.4-mini",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class TestOpenAI:
    async def test_structured_output_is_requested_as_strict_json_schema(self) -> None:
        recorder = Recorder(
            lambda _: reply(200, openai_completion('{"answer": "60 days", "confident": true}'))
        )

        result = await openai_model(recorder).generate_structured(
            system="Extract.",
            messages=[Message.user("Text")],
            schema=Verdict,
            max_output_tokens=300,
        )

        assert result.value == Verdict(answer="60 days", confident=True)
        assert result.usage == Usage(120, 30, 100)
        body = recorder.body
        assert body["response_format"]["type"] == "json_schema"
        assert body["response_format"]["json_schema"]["strict"] is True
        assert body["max_completion_tokens"] == 300
        assert [m["role"] for m in body["messages"]] == ["system", "user"]

    @pytest.mark.parametrize(
        ("completion", "reason"),
        [
            (openai_completion("", refusal="I can't help."), "refused: I can't help"),
            (openai_completion('{"answer": "60', finish="length"), "length limit was reached"),
            (
                openai_completion('{"answer": 60, "confident": "maybe"}'),
                "does not match the schema",
            ),
        ],
    )
    async def test_an_unusable_reply_is_an_output_error_with_the_tokens_it_cost(
        self, completion: dict[str, Any], reason: str
    ) -> None:
        recorder = Recorder(lambda _: reply(200, completion))

        with pytest.raises(ProviderOutputError, match=reason) as raised:
            await openai_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.usage == Usage(120, 30, 100)

    @pytest.mark.parametrize(("status", "transient"), [(429, True), (503, True), (401, False)])
    async def test_http_errors_say_whether_a_retry_may_help(
        self, status: int, transient: bool
    ) -> None:
        recorder = Recorder(lambda _: reply(status, {"error": {"message": "no"}}))

        with pytest.raises(ProviderError, match=f"HTTP {status}") as raised:
            await openai_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is transient

    async def test_a_connection_error_is_transient(self) -> None:
        with pytest.raises(ProviderError, match="openai: Connection error") as raised:
            await openai_model(Recorder(refuse_connection)).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is True

    @pytest.mark.parametrize("code", ["insufficient_quota", "credit_balance_exhausted"])
    async def test_running_out_of_credit_is_not_worth_retrying(self, code: str) -> None:
        body = {"error": {"message": "You exceeded your current quota", "type": code, "code": code}}
        recorder = Recorder(lambda _: reply(429, body))

        with pytest.raises(ProviderError, match="exceeded your current quota") as raised:
            await openai_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is False

    async def test_stream_yields_text_then_the_tool_calls_and_usage(self) -> None:
        recorder = Recorder(
            lambda _: sse(
                (None, openai_chunk({"role": "assistant", "content": "Let me "})),
                (None, openai_chunk({"content": "check."})),
                (
                    None,
                    openai_chunk(
                        {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {"name": "search_clauses", "arguments": ""},
                                }
                            ]
                        }
                    ),
                ),
                (
                    None,
                    openai_chunk(
                        {"tool_calls": [{"index": 0, "function": {"arguments": '{"query": '}}]}
                    ),
                ),
                (
                    None,
                    openai_chunk(
                        {"tool_calls": [{"index": 0, "function": {"arguments": '"notice"}'}}]},
                        finish="tool_calls",
                    ),
                ),
                (
                    None,
                    openai_chunk({})
                    | {
                        "choices": [],
                        "usage": {"prompt_tokens": 40, "completion_tokens": 12, "total_tokens": 52},
                    },
                ),
                (None, "[DONE]"),
            )
        )

        events = await collect(openai_model(recorder))

        assert events[:2] == [TextDelta("Let me "), TextDelta("check.")]
        assert events[-1] == TurnComplete(
            "Let me check.",
            (ToolCall("call_1", "search_clauses", '{"query": "notice"}'),),
            Usage(40, 12, 0),
        )
        assert recorder.body["stream_options"] == {"include_usage": True}
        assert recorder.body["tools"][0]["function"]["name"] == "search_clauses"

    async def test_tool_history_is_sent_in_chat_completions_shape(self) -> None:
        recorder = Recorder(
            lambda _: sse((None, openai_chunk({"content": "Done."}, "stop")), (None, "[DONE]"))
        )
        call = ToolCall("call_1", "search_clauses", '{"query": "notice"}')
        history = [
            Message.user("Notice period?"),
            Message.assistant("", [call]),
            Message.tool_result(call, '<source id="S1">60 days</source>'),
        ]

        await collect(openai_model(recorder), messages=history, tool_choice="none")

        messages = recorder.body["messages"]
        assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"query": "notice"}'
        assert messages[3] == {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": '<source id="S1">60 days</source>',
        }
        assert recorder.body["tool_choice"] == "none"


def anthropic_message(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {
            "input_tokens": 50,
            "output_tokens": 20,
            "cache_read_input_tokens": 30,
            "cache_creation_input_tokens": 0,
        },
    }


def anthropic_text_stream(text: str) -> Reply:
    start = anthropic_message("") | {"content": [], "stop_reason": None}
    return sse(
        ("message_start", {"type": "message_start", "message": start}),
        (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
        ),
        (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": text},
            },
        ),
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                "usage": {"output_tokens": 5},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    )


class TestAnthropic:
    async def test_structured_output_uses_the_output_format(self) -> None:
        recorder = Recorder(
            lambda _: reply(200, anthropic_message('{"answer": "60 days", "confident": false}'))
        )

        result = await anthropic_model(recorder).generate_structured(
            system="Extract.",
            messages=[Message.user("Text")],
            schema=Verdict,
            max_output_tokens=300,
        )

        assert result.value == Verdict(answer="60 days", confident=False)
        assert result.usage == Usage(80, 20, 30)
        assert recorder.body["system"] == "Extract."
        assert recorder.body["output_config"] == {
            "format": {"type": "json_schema", "schema": transform_schema(Verdict)}
        }

    @pytest.mark.parametrize(
        ("message", "reason"),
        [
            (
                anthropic_message('{"answer": ') | {"stop_reason": "max_tokens"},
                r"does not match the schema \(stopped at max_tokens\)",
            ),
            (anthropic_message('{"answer": 60}'), "does not match the schema"),
            (anthropic_message("") | {"stop_reason": "refusal"}, "refused"),
        ],
    )
    async def test_an_unusable_reply_is_an_output_error_with_the_tokens_it_cost(
        self, message: dict[str, Any], reason: str
    ) -> None:
        recorder = Recorder(lambda _: reply(200, message))

        with pytest.raises(ProviderOutputError, match=reason) as raised:
            await anthropic_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.usage == Usage(80, 20, 30)

    async def test_a_connection_error_is_transient(self) -> None:
        with pytest.raises(ProviderError, match="anthropic: Connection error") as raised:
            await anthropic_model(Recorder(refuse_connection)).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is True

    @pytest.mark.parametrize(
        ("status", "kind", "transient"),
        [
            (429, "rate_limit_error", True),
            (529, "overloaded_error", True),
            (400, "invalid_request_error", False),
        ],
    )
    async def test_http_errors_say_whether_a_retry_may_help(
        self, status: int, kind: str, transient: bool
    ) -> None:
        body = {"type": "error", "error": {"type": kind, "message": "x"}}
        recorder = Recorder(lambda _: reply(status, body))

        with pytest.raises(ProviderError, match=f"anthropic: HTTP {status}") as raised:
            await anthropic_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is transient

    async def test_stream_yields_text_then_the_tool_use(self) -> None:
        start = {
            "type": "message_start",
            "message": anthropic_message("") | {"content": [], "stop_reason": None},
        }
        recorder = Recorder(
            lambda _: sse(
                ("message_start", start),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 0,
                        "content_block": {"type": "text", "text": ""},
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": "Checking."},
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": 1,
                        "content_block": {
                            "type": "tool_use",
                            "id": "toolu_1",
                            "name": "search_clauses",
                            "input": {},
                        },
                    },
                ),
                (
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 1,
                        "delta": {
                            "type": "input_json_delta",
                            "partial_json": '{"query": "notice"}',
                        },
                    },
                ),
                ("content_block_stop", {"type": "content_block_stop", "index": 1}),
                (
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {"stop_reason": "tool_use", "stop_sequence": None},
                        "usage": {"output_tokens": 25},
                    },
                ),
                ("message_stop", {"type": "message_stop"}),
            )
        )

        events = await collect(anthropic_model(recorder))

        assert events[0] == TextDelta("Checking.")
        final = events[-1]
        assert isinstance(final, TurnComplete)
        assert final.text == "Checking."
        assert final.tool_calls == (ToolCall("toolu_1", "search_clauses", '{"query": "notice"}'),)
        assert final.usage.output_tokens == 25

    async def test_consecutive_tool_results_merge_into_one_user_turn(self) -> None:
        recorder = Recorder(lambda _: anthropic_text_stream("Done."))
        first = ToolCall("toolu_1", "search_clauses", '{"query": "a"}')
        second = ToolCall("toolu_2", "search_clauses", '{"query": "b"}')
        history = [
            Message.user("Q"),
            Message.assistant("", [first, second]),
            Message.tool_result(first, "A"),
            Message.tool_result(second, "B"),
            Message.user("Answer now."),
        ]
        events = await collect(anthropic_model(recorder), messages=history, tool_choice="none")

        assert events[-1] == TurnComplete("Done.", (), Usage(80, 5, 30))
        messages = recorder.body["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant", "user"]
        assert [block["type"] for block in messages[2]["content"]] == [
            "tool_result",
            "tool_result",
            "text",
        ]
        assert recorder.body["tool_choice"] == {"type": "none"}


def gemini_response(parts: list[dict[str, Any]], finish: str | None = "STOP") -> dict[str, Any]:
    candidate: dict[str, Any] = {"content": {"role": "model", "parts": parts}}
    if finish is not None:
        candidate["finishReason"] = finish
    return {
        "candidates": [candidate],
        "usageMetadata": {
            "promptTokenCount": 70,
            "candidatesTokenCount": 15,
            "thoughtsTokenCount": 5,
            "cachedContentTokenCount": 20,
            "totalTokenCount": 90,
        },
    }


class TestGemini:
    async def test_structured_output_and_thinking_tokens_count_as_output(self) -> None:
        recorder = Recorder(
            lambda _: reply(
                200, gemini_response([{"text": '{"answer": "60 days", "confident": true}'}])
            )
        )

        result = await gemini_model(recorder).generate_structured(
            system="Extract.",
            messages=[Message.user("Text")],
            schema=Verdict,
            max_output_tokens=300,
        )

        assert result.value == Verdict(answer="60 days", confident=True)
        assert result.usage == Usage(70, 20, 20)
        assert recorder.paths[-1].endswith("gemini-3.8-flash:generateContent")
        assert recorder.body["generationConfig"]["responseMimeType"] == "application/json"

    async def test_the_extraction_schema_is_sent_as_json_schema(self) -> None:
        # The SDK turns a pydantic model into Gemini's OpenAPI-style schema, where
        # additionalProperties does not exist; the API refused the extraction schema with a 400.
        payload = terms_payload()
        recorder = Recorder(
            lambda _: reply(200, gemini_response([{"text": payload.model_dump_json()}]))
        )

        result = await gemini_model(recorder).generate_structured(
            system="Extract.",
            messages=[Message.user("Text")],
            schema=TermsPayload,
            max_output_tokens=4000,
        )

        config = recorder.body["generationConfig"]
        assert "responseSchema" not in config
        assert config["responseJsonSchema"] == TermsPayload.model_json_schema()
        assert result.value == payload

    @pytest.mark.parametrize(
        ("response", "reason"),
        [
            (gemini_response([{"text": '{"ans'}], "MAX_TOKENS"), "MAX_TOKENS"),
            (gemini_response([{"text": '{"answer": 60}'}]), "does not match the schema"),
        ],
    )
    async def test_an_unusable_reply_is_an_output_error_with_the_tokens_it_cost(
        self, response: dict[str, Any], reason: str
    ) -> None:
        recorder = Recorder(lambda _: reply(200, response))

        with pytest.raises(ProviderOutputError, match=reason) as raised:
            await gemini_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.usage == Usage(70, 20, 20)

    @pytest.mark.parametrize(("status", "transient"), [(408, True), (503, True), (400, False)])
    async def test_http_errors_say_whether_a_retry_may_help(
        self, status: int, transient: bool
    ) -> None:
        recorder = Recorder(lambda _: reply(status, {"error": {"code": status, "message": "no"}}))

        with pytest.raises(ProviderError, match=f"gemini: HTTP {status}") as raised:
            await gemini_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is transient

    async def test_a_connection_error_is_transient(self) -> None:
        with pytest.raises(ProviderError, match="gemini: ConnectError") as raised:
            await gemini_model(Recorder(refuse_connection)).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is True

    @pytest.mark.parametrize(
        "details",
        [
            {"retryDelay": "30838s"},
            ["30838s"],
            [{"@type": "type.googleapis.com/google.rpc.RetryInfo"}],
            [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "8h33m"}],
            [{"@type": "type.googleapis.com/google.rpc.QuotaFailure", "retryDelay": "30838s"}],
        ],
    )
    async def test_a_429_without_a_readable_retry_info_is_a_rate_limit(
        self, details: object
    ) -> None:
        error = {"code": 429, "message": "Resource exhausted", "details": details}
        recorder = Recorder(lambda _: reply(429, {"error": error}))

        with pytest.raises(ProviderError, match="HTTP 429") as raised:
            await gemini_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is True

    @pytest.mark.parametrize(
        ("retry_delay", "transient"),
        [(None, True), ("13s", True), ("300s", True), ("30838.849619592s", False)],
    )
    async def test_a_quota_used_up_for_hours_is_not_worth_retrying(
        self, retry_delay: str | None, transient: bool
    ) -> None:
        # The free tier's daily limit is a 429 like a rate limit, but asks for a wait of hours.
        error: dict[str, Any] = {
            "code": 429,
            "message": "You exceeded your current quota",
            "status": "RESOURCE_EXHAUSTED",
        }
        if retry_delay is not None:
            error["details"] = [
                {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": retry_delay}
            ]
        recorder = Recorder(lambda _: reply(429, {"error": error}))

        with pytest.raises(ProviderError, match="exceeded your current quota") as raised:
            await gemini_model(recorder).generate_structured(
                system="s", messages=[Message.user("t")], schema=Verdict, max_output_tokens=10
            )
        assert raised.value.transient is transient

    async def test_stream_keeps_the_thought_signature_and_sends_it_back(self) -> None:
        recorder = Recorder(
            lambda _: sse(
                (None, gemini_response([{"text": "Let me look."}], finish=None)),
                (
                    None,
                    gemini_response(
                        [
                            {
                                "functionCall": {
                                    "name": "search_clauses",
                                    "args": {"query": "notice"},
                                },
                                "thoughtSignature": "c2lnbmF0dXJl",
                            }
                        ]
                    ),
                ),
            )
        )
        model = gemini_model(recorder)

        events = await collect(model)

        final = events[-1]
        assert events[0] == TextDelta("Let me look.")
        assert isinstance(final, TurnComplete)
        (call,) = final.tool_calls
        assert (call.name, json.loads(call.arguments), call.signature) == (
            "search_clauses",
            {"query": "notice"},
            b"signature",
        )

        history = [
            Message.user("Q"),
            Message.assistant("", [call]),
            Message.tool_result(call, "S1"),
        ]
        await collect(model, messages=history)

        contents = recorder.body["contents"]
        assert contents[1]["parts"][0]["thoughtSignature"] == "c2lnbmF0dXJl"
        assert "id" not in contents[1]["parts"][0]["functionCall"]
        assert contents[2]["parts"][0]["functionResponse"]["name"] == "search_clauses"
