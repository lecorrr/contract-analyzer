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
            completion = await self._client.chat.completions.parse(
                model=self.model,
                messages=_to_openai(system, messages),
                response_format=schema,
                max_completion_tokens=max_output_tokens,
            )
        except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as e:
            raise ProviderOutputError(f"openai: {e}") from e
        except pydantic.ValidationError as e:
            raise ProviderOutputError(f"openai: reply does not match the schema: {e}") from e
        except openai.APIError as e:
            raise _provider_error(e) from e
        message = completion.choices[0].message
        if message.refusal:
            raise ProviderOutputError(f"openai refused: {message.refusal}")
        if message.parsed is None:
            raise ProviderOutputError("openai: reply has no structured output")
        return Structured(message.parsed, _usage(completion.usage))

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
