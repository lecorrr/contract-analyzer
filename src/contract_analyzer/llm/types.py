from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol

from pydantic import BaseModel

type ToolChoice = Literal["auto", "none"]


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str
    # Opaque token some providers attach to a call and require back unchanged (Gemini).
    signature: bytes | None = None


@dataclass(frozen=True, slots=True)
class Message:
    role: Role
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    tool_name: str | None = None

    @classmethod
    def user(cls, content: str) -> "Message":
        return cls(Role.USER, content)

    @classmethod
    def assistant(cls, content: str, tool_calls: Sequence[ToolCall] = ()) -> "Message":
        return cls(Role.ASSISTANT, content, tuple(tool_calls))

    @classmethod
    def tool_result(cls, call: ToolCall, content: str) -> "Message":
        return cls(Role.TOOL, content, tool_call_id=call.id, tool_name=call.name)


@dataclass(frozen=True, slots=True)
class ToolSpec:
    name: str
    description: str
    parameters: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    def __add__(self, other: "Usage") -> "Usage":
        return Usage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            self.cached_input_tokens + other.cached_input_tokens,
        )


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str


@dataclass(frozen=True, slots=True)
class TurnComplete:
    text: str
    tool_calls: tuple[ToolCall, ...]
    usage: Usage


type StreamEvent = TextDelta | TurnComplete


@dataclass(frozen=True, slots=True)
class Structured[M: BaseModel]:
    value: M
    usage: Usage


class ChatModel(Protocol):
    provider: str
    model: str

    async def generate_structured[M: BaseModel](
        self,
        *,
        system: str,
        messages: Sequence[Message],
        schema: type[M],
        max_output_tokens: int,
    ) -> Structured[M]:
        """Return a reply validated against schema, or raise ProviderError."""
        ...

    def stream_turn(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        """Stream one model turn: TextDelta events, then exactly one TurnComplete.

        tool_choice "none" keeps the tools declared (history may hold tool calls) but
        makes the model answer in text.
        """
        ...
