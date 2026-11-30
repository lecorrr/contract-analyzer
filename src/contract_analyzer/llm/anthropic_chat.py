import json
from collections.abc import AsyncIterator, Sequence
from typing import Literal

import anthropic
import pydantic
from anthropic import AsyncAnthropic, transform_schema
from anthropic.types import (
    AssistantMessageParam,
    ContentBlockParam,
    JSONOutputFormatParam,
    MessageParam,
    OutputConfigParam,
    TextBlockParam,
    ToolChoiceAutoParam,
    ToolChoiceNoneParam,
    ToolChoiceParam,
    ToolParam,
    ToolResultBlockParam,
    ToolUseBlockParam,
    UserMessageParam,
)
from anthropic.types import Usage as AnthropicUsage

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

_TRANSIENT_STATUS = frozenset({408, 409, 429, 529})


class AnthropicChatModel:
    def __init__(self, client: AsyncAnthropic, model: str) -> None:
        self.provider = "anthropic"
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
        # The same request messages.parse() sends, but validated here, so that a reply that
        # cannot be used still reports what it cost.
        output_format = JSONOutputFormatParam(type="json_schema", schema=transform_schema(schema))
        try:
            message = await self._client.messages.create(
                model=self.model,
                max_tokens=max_output_tokens,
                system=system,
                messages=_to_anthropic(messages),
                output_config=OutputConfigParam(format=output_format),
            )
        except anthropic.APIError as e:
            raise _provider_error(e) from e
        usage = _usage(message.usage)
        if message.stop_reason == "refusal":
            raise ProviderOutputError("anthropic refused to answer", usage=usage)
        text = "".join(block.text for block in message.content if block.type == "text")
        try:
            value = schema.model_validate_json(text)
        except pydantic.ValidationError as e:
            raise ProviderOutputError(
                f"anthropic: reply does not match the schema (stopped at {message.stop_reason}):"
                f" {e}",
                usage=usage,
            ) from e
        return Structured(value, usage)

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
            async with self._client.messages.stream(
                model=self.model,
                max_tokens=max_output_tokens,
                system=system,
                messages=_to_anthropic(messages),
                tools=[_tool(spec) for spec in tools] if tools else anthropic.omit,
                tool_choice=_tool_choice(tool_choice) if tools else anthropic.omit,
            ) as stream:
                async for event in stream:
                    if event.type == "text":
                        yield TextDelta(event.text)
                final = await stream.get_final_message()
        except anthropic.APIError as e:
            raise _provider_error(e) from e
        text = "".join(block.text for block in final.content if block.type == "text")
        calls = tuple(
            ToolCall(block.id, block.name, json.dumps(block.input))
            for block in final.content
            if block.type == "tool_use"
        )
        yield TurnComplete(text, calls, _usage(final.usage))


def _to_anthropic(messages: Sequence[Message]) -> list[MessageParam]:
    """Convert messages; consecutive user-side messages (tool results) merge into one."""
    converted: list[MessageParam] = []
    for message in messages:
        role: Literal["user", "assistant"] = (
            "assistant" if message.role is Role.ASSISTANT else "user"
        )
        blocks = _blocks(message)
        previous = converted[-1] if converted else None
        if (
            previous is not None
            and previous["role"] == role
            and isinstance(previous["content"], list)
        ):
            previous["content"].extend(blocks)
        else:
            message_param: MessageParam = (
                AssistantMessageParam(role="assistant", content=blocks)
                if role == "assistant"
                else UserMessageParam(role="user", content=blocks)
            )
            converted.append(message_param)
    return converted


def _tool_choice(choice: ToolChoice) -> ToolChoiceParam:
    if choice == "none":
        return ToolChoiceNoneParam(type="none")
    return ToolChoiceAutoParam(type="auto")


def _blocks(message: Message) -> list[ContentBlockParam]:
    if message.role is Role.TOOL:
        result: ToolResultBlockParam = {
            "type": "tool_result",
            "tool_use_id": message.tool_call_id or "",
            "content": message.content,
        }
        return [result]
    blocks: list[ContentBlockParam] = []
    if message.content:
        text: TextBlockParam = {"type": "text", "text": message.content}
        blocks.append(text)
    for call in message.tool_calls:
        use: ToolUseBlockParam = {
            "type": "tool_use",
            "id": call.id,
            "name": call.name,
            "input": json.loads(call.arguments),
        }
        blocks.append(use)
    return blocks


def _tool(spec: ToolSpec) -> ToolParam:
    return {
        "name": spec.name,
        "description": spec.description,
        "input_schema": dict(spec.parameters),
    }


def _usage(usage: AnthropicUsage) -> Usage:
    cache_read = usage.cache_read_input_tokens or 0
    cache_write = usage.cache_creation_input_tokens or 0
    return Usage(usage.input_tokens + cache_read + cache_write, usage.output_tokens, cache_read)


def _provider_error(error: anthropic.APIError) -> ProviderError:
    if isinstance(error, anthropic.APIStatusError):
        transient = error.status_code in _TRANSIENT_STATUS or error.status_code >= 500
        return ProviderError(
            f"anthropic: HTTP {error.status_code}: {error.message}", transient=transient
        )
    return ProviderError(f"anthropic: {error.message}", transient=True)
