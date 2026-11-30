from collections.abc import AsyncIterator, Sequence

import openai
import pydantic
from openai import AsyncOpenAI
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionToolParam,
)

from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.types import (
    Message,
    Role,
    StreamEvent,
    Structured,
    TextDelta,
    ToolCall,
    ToolChoice,
    ToolSpec,
    TurnComplete,
)

_TRANSIENT_STATUS = frozenset({408, 409, 429})
# OpenAI answers 429 both for rate limits and for an empty prepaid balance; only the first
# goes away by waiting.
_OUT_OF_CREDIT = frozenset({"insufficient_quota", "credit_balance_exhausted"})


class OpenAIChatModel:
    """Chat Completions API; also works with OpenAI-compatible servers through base_url."""

    def __init__(self, client: AsyncOpenAI, model: str) -> None:
        self.provider = "openai"
        self.model = model
        self._client = client

    async def generate_structured[M: pydantic.BaseModel](
        self,
        *,
        system: str,
        messages: Sequence[Message],
        schema: type[M],
        max_output_tokens: int,
    ) -> Structured[M]:
        try:
            response = await self._client.chat.completions.with_raw_response.parse(
                model=self.model,
                messages=_to_openai(system, messages),
                response_format=schema,
                max_completion_tokens=max_output_tokens,
            )
        except openai.APIError as e:
            raise _provider_error(e) from e
        # Usage is read before the reply is parsed, so that a reply that cannot be used
        # still reports what it cost.
        usage = _raw_usage(response.http_response.json())
        try:
            completion = response.parse()
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as e:
            raise ProviderOutputError(f"openai: {e}", usage=usage) from e
        except pydantic.ValidationError as e:
            raise ProviderOutputError(
                f"openai: reply does not match the schema: {e}", usage=usage
            ) from e
        message = completion.choices[0].message
        if message.refusal:
            raise ProviderOutputError(f"openai refused: {message.refusal}", usage=usage)
        if message.parsed is None:
            raise ProviderOutputError("openai: reply has no structured output", usage=usage)
        return Structured(message.parsed, usage)

    async def stream_turn(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        try:
            async with self._client.chat.completions.stream(
                model=self.model,
                messages=_to_openai(system, messages),
                tools=[_tool(spec) for spec in tools] if tools else openai.omit,
                tool_choice=tool_choice if tools else openai.omit,
                max_completion_tokens=max_output_tokens,
                stream_options={"include_usage": True},
            ) as stream:
                async for event in stream:
                    if event.type == "content.delta":
                        yield TextDelta(event.delta)
                completion = await stream.get_final_completion()
        except openai.APIError as e:
            raise _provider_error(e) from e
        message = completion.choices[0].message
        calls = tuple(
            ToolCall(call.id, call.function.name, call.function.arguments)
            for call in message.tool_calls or ()
            if call.type == "function"
        )
        yield TurnComplete(message.content or "", calls, _usage(completion.usage))


def _to_openai(system: str, messages: Sequence[Message]) -> list[ChatCompletionMessageParam]:
    converted: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
    for message in messages:
        match message.role:
            case Role.USER:
                converted.append({"role": "user", "content": message.content})
            case Role.ASSISTANT:
                converted.append(_assistant_message(message))
            case Role.TOOL:
                converted.append(
                    {
                        "role": "tool",
                        "tool_call_id": message.tool_call_id or "",
                        "content": message.content,
                    }
                )
    return converted


def _assistant_message(message: Message) -> ChatCompletionAssistantMessageParam:
    converted: ChatCompletionAssistantMessageParam = {
        "role": "assistant",
        "content": message.content or None,
    }
    if message.tool_calls:
        converted["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {"name": call.name, "arguments": call.arguments},
            }
            for call in message.tool_calls
        ]
    return converted


def _tool(spec: ToolSpec) -> ChatCompletionToolParam:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": dict(spec.parameters),
        },
    }


def _raw_usage(body: object) -> Usage:
    usage = body.get("usage") if isinstance(body, dict) else None
    return _usage(CompletionUsage.model_validate(usage)) if usage else Usage()


def _usage(usage: CompletionUsage | None) -> Usage:
    if usage is None:
        return Usage()
    details = usage.prompt_tokens_details
    cached = (details.cached_tokens or 0) if details else 0
    return Usage(usage.prompt_tokens, usage.completion_tokens, cached)


def _provider_error(error: openai.APIError) -> ProviderError:
    if isinstance(error, openai.APIStatusError):
        out_of_credit = error.code in _OUT_OF_CREDIT or error.type in _OUT_OF_CREDIT
        retryable = error.status_code in _TRANSIENT_STATUS or error.status_code >= 500
        return ProviderError(
            f"openai: HTTP {error.status_code}: {error.message}",
            transient=retryable and not out_of_credit,
        )
    return ProviderError(f"openai: {error.message}", transient=True)
