import uuid
from collections.abc import Mapping, Sequence
from datetime import date

import pytest

from contract_analyzer.core.errors import ProviderError
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.scripted import ScriptedChatModel, ScriptedTurn
from contract_analyzer.llm.types import Role, ToolCall, ToolSpec
from contract_analyzer.services.assistant import (
    AnswerDelta,
    AnswerDone,
    AssistantEvent,
    ToolStarted,
    answer_question,
)
from contract_analyzer.services.tools import Source

CONTRACT_ID = uuid.UUID("01900000-0000-7000-8000-000000000001")


class FakeTools:
    def __init__(self) -> None:
        self.runs: list[ToolCall] = []
        self._sources: dict[str, Source] = {}

    @property
    def specs(self) -> Sequence[ToolSpec]:
        return [ToolSpec("search_clauses", "Search.", {"type": "object"})]

    @property
    def sources(self) -> Mapping[str, Source]:
        return self._sources

    async def run(self, call: ToolCall) -> str:
        self.runs.append(call)
        source_id = f"S{len(self._sources) + 1}"
        self._sources[source_id] = Source(
            source_id, "clause", CONTRACT_ID, "Supply Agreement", "60 days' notice", "Renewal"
        )
        return f'<source id="{source_id}">60 days\' notice</source>'


def search(call_id: str) -> ToolCall:
    return ToolCall(call_id, "search_clauses", '{"query": "notice"}')


async def run(
    chat: ScriptedChatModel, tools: FakeTools, *, max_steps: int = 3
) -> tuple[list[AssistantEvent], list[Usage]]:
    recorded: list[Usage] = []

    async def on_usage(usage: Usage) -> None:
        recorded.append(usage)

    events = [
        event
        async for event in answer_question(
            "What notice stops the renewal?",
            chat=chat,
            tools=tools,
            today=date(2026, 11, 28),
            max_steps=max_steps,
            max_output_tokens=500,
            on_usage=on_usage,
        )
    ]
    return events, recorded


async def test_tool_results_feed_the_answer_and_citations_are_resolved() -> None:
    chat = ScriptedChatModel()
    chat.turns.extend(
        [
            ScriptedTurn("Searching.", (search("c1"),)),
            ScriptedTurn("Renewal stops with 60 days' notice [S1]."),
        ]
    )
    tools = FakeTools()

    events, usages = await run(chat, tools)

    assert isinstance(events[0], AnswerDelta)
    assert ToolStarted(1, "search_clauses", '{"query": "notice"}') in events
    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.grounded
    assert [source.id for source in done.citations] == ["S1"]
    assert done.steps == 2
    assert done.usage == Usage(200, 40)
    assert len(usages) == 2
    second_call = chat.calls[1].messages
    assert [m.role for m in second_call] == [Role.USER, Role.ASSISTANT, Role.TOOL]
    assert second_call[2].tool_call_id == "c1"


async def test_citations_to_sources_no_tool_returned_are_reported() -> None:
    chat = ScriptedChatModel()
    chat.turns.append(ScriptedTurn("It is 90 days [S4]."))

    events, _ = await run(chat, FakeTools())

    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert not done.grounded
    assert done.unknown_citations == ("S4",)
    assert done.citations == ()


async def test_after_the_step_budget_the_model_must_answer_without_tools() -> None:
    chat = ScriptedChatModel()
    chat.turns.extend(
        [
            ScriptedTurn("", (search("c1"),)),
            ScriptedTurn("", (search("c2"),)),
            ScriptedTurn("From what I found: 60 days [S1].", (search("c3"),)),
        ]
    )
    tools = FakeTools()

    events, _ = await run(chat, tools, max_steps=2)

    done = events[-1]
    assert isinstance(done, AnswerDone)
    assert done.steps == 3
    assert [call.id for call in tools.runs] == ["c1", "c2"]
    assert chat.calls[-1].tool_choice == "none"
    assert chat.calls[-1].messages[-1].content.startswith("You have used all your tool calls")


async def test_at_most_four_tool_calls_run_per_turn() -> None:
    chat = ScriptedChatModel()
    chat.turns.extend(
        [
            ScriptedTurn("", tuple(search(f"c{i}") for i in range(6))),
            ScriptedTurn("Done [S1]."),
        ]
    )
    tools = FakeTools()

    await run(chat, tools)

    assert len(tools.runs) == 4
    assistant_turn = chat.calls[1].messages[1]
    assert len(assistant_turn.tool_calls) == 4


async def test_usage_of_finished_turns_is_recorded_even_when_a_later_turn_fails() -> None:
    chat = ScriptedChatModel()
    chat.turns.extend([ScriptedTurn("", (search("c1"),)), ProviderError("down", transient=True)])
    recorded: list[Usage] = []

    async def on_usage(usage: Usage) -> None:
        recorded.append(usage)

    stream = answer_question(
        "Q?",
        chat=chat,
        tools=FakeTools(),
        today=date(2026, 11, 28),
        max_steps=3,
        max_output_tokens=500,
        on_usage=on_usage,
    )
    with pytest.raises(ProviderError, match="down"):
        async for _ in stream:
            pass
    assert recorded == [Usage(100, 20)]
