from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

from contract_analyzer.core.citations import check_citations
from contract_analyzer.core.errors import ProviderOutputError
from contract_analyzer.core.prompts import ANSWER_NOW, assistant_system
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.types import (
    ChatModel,
    Message,
    TextDelta,
    ToolCall,
    ToolSpec,
    TurnComplete,
)
from contract_analyzer.services.tools import Source

_MAX_CALLS_PER_TURN = 4


@dataclass(frozen=True, slots=True)
class ToolStarted:
    step: int
    name: str
    arguments: str


@dataclass(frozen=True, slots=True)
class AnswerDelta:
    step: int
    text: str


@dataclass(frozen=True, slots=True)
class AnswerDone:
    answer: str
    citations: tuple[Source, ...]
    grounded: bool
    unknown_citations: tuple[str, ...]
    usage: Usage
    steps: int


type AssistantEvent = ToolStarted | AnswerDelta | AnswerDone


class Tools(Protocol):
    @property
    def specs(self) -> Sequence[ToolSpec]: ...

    @property
    def sources(self) -> Mapping[str, Source]: ...

    async def run(self, call: ToolCall) -> str: ...


async def answer_question(
    question: str,
    *,
    chat: ChatModel,
    tools: Tools,
    today: date,
    max_steps: int,
    max_output_tokens: int,
    on_usage: Callable[[Usage], Awaitable[None]],
) -> AsyncIterator[AssistantEvent]:
    """Answer with a bounded tool loop, streaming text as it is generated.

    After max_steps turns with tool calls, one last turn must answer from the sources
    already gathered. on_usage is awaited after every model turn, so tokens are recorded
    even when the client disconnects halfway.
    """
    system = assistant_system(today)
    messages = [Message.user(question)]
    usage = Usage()
    for step in range(1, max_steps + 2):
        last_turn = step > max_steps
        if last_turn:
            messages.append(Message.user(ANSWER_NOW))
        turn: TurnComplete | None = None
        async for event in chat.stream_turn(
            system=system,
            messages=messages,
            tools=tools.specs,
            max_output_tokens=max_output_tokens,
            tool_choice="none" if last_turn else "auto",
        ):
            if isinstance(event, TextDelta):
                yield AnswerDelta(step, event.text)
            else:
                turn = event
        if turn is None:
            raise ProviderOutputError(f"{chat.provider}: stream ended without a final turn")
        usage += turn.usage
        await on_usage(turn.usage)

        if last_turn or not turn.tool_calls:
            check = check_citations(turn.text, tools.sources.keys())
            cited = tuple(tools.sources[i] for i in check.cited if i in tools.sources)
            yield AnswerDone(turn.text, cited, check.grounded, check.unknown, usage, step)
            return

        calls = turn.tool_calls[:_MAX_CALLS_PER_TURN]
        messages.append(Message.assistant(turn.text, calls))
        for call in calls:
            yield ToolStarted(step, call.name, call.arguments)
            messages.append(Message.tool_result(call, await tools.run(call)))
