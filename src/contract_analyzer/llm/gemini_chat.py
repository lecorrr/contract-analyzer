import json
import re
from collections.abc import AsyncIterator, Sequence

import httpx
import httpx2
import pydantic
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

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

_TRANSIENT_STATUS = frozenset({408, 429})
# A 429 says in its RetryInfo how long to wait. Longer than a few minutes means a quota is used
# up, such as the free tier's daily limit, and the worker's retries cannot outwait it.
_LONGEST_RETRY_WAIT_S = 300
_DURATION = re.compile(r"(\d+(?:\.\d+)?)s")
# The SDK sends through httpx2 by default, or through httpx when given an httpx client.
TRANSPORT_ERRORS = (httpx.TransportError, httpx2.TransportError)
# Gemini does not always id its function calls; ours carry this prefix and are not sent back.
_LOCAL_ID_PREFIX = "gemini-local-"


class GeminiChatModel:
    def __init__(self, client: genai.Client, model: str) -> None:
        self.provider = "gemini"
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
        config = types.GenerateContentConfig(
            system_instruction=system,
            response_mime_type="application/json",
            # As JSON Schema: response_schema=schema would convert it to Gemini's OpenAPI-style
            # schema, which has no additionalProperties, and the API refuses a strict model.
            response_json_schema=schema.model_json_schema(),
            max_output_tokens=max_output_tokens,
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=self.model, contents=_to_gemini(messages), config=config
            )
        except (genai_errors.APIError, *TRANSPORT_ERRORS) as e:
            raise _provider_error(e) from e
        usage = _usage(response.usage_metadata)
        _check_finish(response, usage)
        try:
            value = schema.model_validate_json(response.text or "")
        except pydantic.ValidationError as e:
            raise ProviderOutputError(
                f"gemini: reply does not match the schema: {e}", usage=usage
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
        config = types.GenerateContentConfig(
            system_instruction=system,
            tools=[types.Tool(function_declarations=[_declaration(spec) for spec in tools])]
            if tools
            else None,
            tool_config=types.ToolConfig(
                function_calling_config=types.FunctionCallingConfig(
                    mode=types.FunctionCallingConfigMode.NONE
                    if tool_choice == "none"
                    else types.FunctionCallingConfigMode.AUTO
                )
            )
            if tools
            else None,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            max_output_tokens=max_output_tokens,
        )
        text: list[str] = []
        calls: list[ToolCall] = []
        usage = Usage()
        try:
            stream = await self._client.aio.models.generate_content_stream(
                model=self.model, contents=_to_gemini(messages), config=config
            )
            async for chunk in stream:
                if chunk.usage_metadata is not None:
                    usage = _usage(chunk.usage_metadata)
                for part in _parts(chunk):
                    if part.function_call is not None:
                        calls.append(_tool_call(part, len(calls)))
                    elif part.text and not part.thought:
                        text.append(part.text)
                        yield TextDelta(part.text)
        except (genai_errors.APIError, *TRANSPORT_ERRORS) as e:
            raise _provider_error(e) from e
        yield TurnComplete("".join(text), tuple(calls), usage)


def _to_gemini(messages: Sequence[Message]) -> list[types.Content]:
    contents: list[types.Content] = []
    for message in messages:
        role = "model" if message.role is Role.ASSISTANT else "user"
        parts = _message_parts(message)
        previous = contents[-1] if contents else None
        if message.role is Role.TOOL and previous is not None and _is_tool_results(previous):
            previous.parts = [*(previous.parts or []), *parts]
        else:
            contents.append(types.Content(role=role, parts=parts))
    return contents


def _is_tool_results(content: types.Content) -> bool:
    return bool(content.parts) and all(part.function_response for part in content.parts or [])


def _message_parts(message: Message) -> list[types.Part]:
    if message.role is Role.TOOL:
        response = types.FunctionResponse(
            id=_provider_id(message.tool_call_id),
            name=message.tool_name,
            response={"result": message.content},
        )
        return [types.Part(function_response=response)]
    parts = [types.Part.from_text(text=message.content)] if message.content else []
    for call in message.tool_calls:
        function_call = types.FunctionCall(
            id=_provider_id(call.id), name=call.name, args=json.loads(call.arguments)
        )
        parts.append(types.Part(function_call=function_call, thought_signature=call.signature))
    return parts


def _provider_id(call_id: str | None) -> str | None:
    if call_id is None or call_id.startswith(_LOCAL_ID_PREFIX):
        return None
    return call_id


def _tool_call(part: types.Part, index: int) -> ToolCall:
    call = part.function_call
    if call is None or not call.name:
        raise ProviderOutputError("gemini: function call without a name")
    return ToolCall(
        call.id or f"{_LOCAL_ID_PREFIX}{index}",
        call.name,
        json.dumps(call.args or {}),
        part.thought_signature,
    )


def _declaration(spec: ToolSpec) -> types.FunctionDeclaration:
    return types.FunctionDeclaration(
        name=spec.name,
        description=spec.description,
        parameters_json_schema=dict(spec.parameters),
    )


def _parts(response: types.GenerateContentResponse) -> list[types.Part]:
    if not response.candidates:
        return []
    content = response.candidates[0].content
    return list(content.parts or []) if content is not None else []


def _check_finish(response: types.GenerateContentResponse, usage: Usage) -> None:
    if not response.candidates:
        feedback = response.prompt_feedback
        reason = feedback.block_reason if feedback is not None else None
        raise ProviderOutputError(f"gemini: no candidates (block reason: {reason})", usage=usage)
    finish = response.candidates[0].finish_reason
    if finish is not None and finish is not types.FinishReason.STOP:
        raise ProviderOutputError(f"gemini: generation stopped with {finish.value}", usage=usage)


def _usage(metadata: types.GenerateContentResponseUsageMetadata | None) -> Usage:
    if metadata is None:
        return Usage()
    output = (metadata.candidates_token_count or 0) + (metadata.thoughts_token_count or 0)
    return Usage(metadata.prompt_token_count or 0, output, metadata.cached_content_token_count or 0)


def _provider_error(
    error: genai_errors.APIError | httpx.TransportError | httpx2.TransportError,
) -> ProviderError:
    if isinstance(error, TRANSPORT_ERRORS):
        return ProviderError(f"gemini: {error!r}", transient=True)
    transient = error.code in _TRANSIENT_STATUS or error.code >= 500
    if _retry_delay_s(error) > _LONGEST_RETRY_WAIT_S:
        transient = False
    return ProviderError(f"gemini: HTTP {error.code}: {error.message}", transient=transient)


def _retry_delay_s(error: genai_errors.APIError) -> float:
    """The wait the error's google.rpc.RetryInfo asks for, or 0 if it gives none."""
    body = error.details.get("error", {}) if isinstance(error.details, dict) else {}
    for detail in body.get("details") or []:
        if isinstance(detail, dict) and str(detail.get("@type", "")).endswith(".RetryInfo"):
            match = _DURATION.fullmatch(str(detail.get("retryDelay", "")))
            if match:
                return float(match.group(1))
    return 0.0
