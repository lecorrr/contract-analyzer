import re
from collections import deque
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field

from pydantic import BaseModel

from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.types import (
    Message,
    StreamEvent,
    Structured,
    TextDelta,
    ToolCall,
    ToolChoice,
    ToolSpec,
    TurnComplete,
)


@dataclass(frozen=True, slots=True)
class ScriptedTurn:
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    usage: Usage = field(default_factory=lambda: Usage(100, 20))


@dataclass(frozen=True, slots=True)
class RecordedCall:
    system: str
    messages: tuple[Message, ...]
    tools: tuple[ToolSpec, ...] = ()
    tool_choice: ToolChoice = "auto"


@dataclass
class ScriptedChatModel:
    """Replays queued replies in order. Used by tests and the evaluation harness's own tests."""

    provider: str = "scripted"
    model: str = "scripted-1"
    structured: deque[BaseModel | Exception] = field(default_factory=deque)
    turns: deque[ScriptedTurn | Exception] = field(default_factory=deque)
    calls: list[RecordedCall] = field(default_factory=list)

    async def generate_structured[M: BaseModel](
        self,
        *,
        system: str,
        messages: Sequence[Message],
        schema: type[M],
        max_output_tokens: int,
    ) -> Structured[M]:
        self.calls.append(RecordedCall(system, tuple(messages)))
        reply = self._next(self.structured)
        if not isinstance(reply, schema):
            raise TypeError(f"scripted reply is {type(reply).__name__}, expected {schema.__name__}")
        return Structured(reply, Usage(1000, 200))

    async def stream_turn(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        self.calls.append(RecordedCall(system, tuple(messages), tuple(tools), tool_choice))
        turn = self._next(self.turns)
        for piece in re.findall(r"\s*\S+\s*", turn.text):
            yield TextDelta(piece)
        yield TurnComplete(turn.text, turn.tool_calls, turn.usage)

    @staticmethod
    def _next[T](queue: deque[T | Exception]) -> T:
        if not queue:
            raise AssertionError("ScriptedChatModel ran out of scripted replies")
        reply = queue.popleft()
        if isinstance(reply, Exception):
            raise reply
        return reply
