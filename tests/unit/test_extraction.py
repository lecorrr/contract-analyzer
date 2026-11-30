from collections.abc import Sequence

import pytest

from contract_analyzer.core.enums import ExtractionStrategy
from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.core.prompts import EXCERPTS_NOTE
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import FIELD_SPECS, FindingStatus, QuotedText
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.scripted import ScriptedChatModel
from contract_analyzer.llm.types import Role
from contract_analyzer.services.extraction import extract_terms
from tests.factories import CONTRACT_TEXT, terms_payload


async def no_excerpts(queries: Sequence[str]) -> list[Span]:
    raise AssertionError("a contract that fits the budget must not be cut into excerpts")


class UsageLog:
    """Collects the usage extract_terms reports, in order."""

    def __init__(self) -> None:
        self.reported: list[Usage] = []

    async def __call__(self, usage: Usage) -> None:
        self.reported.append(usage)


async def test_a_short_contract_is_sent_whole_and_grounded_on_the_first_try() -> None:
    chat = ScriptedChatModel()
    chat.structured.append(terms_payload())

    outcome = await extract_terms(
        CONTRACT_TEXT,
        chat,
        max_input_tokens=10_000,
        max_output_tokens=2_000,
        find_excerpts=no_excerpts,
        on_usage=UsageLog(),
    )

    assert outcome.strategy is ExtractionStrategy.FULL_TEXT
    assert outcome.attempts == 1
    assert outcome.unverified == ()
    assert CONTRACT_TEXT in chat.calls[0].messages[0].content


async def test_unverifiable_quotes_get_one_retry_with_the_reasons() -> None:
    wrong = terms_payload(
        governing_law=QuotedText(value="Delaware", quote="the laws of the State of Delaware apply")
    )
    chat = ScriptedChatModel()
    chat.structured.extend([wrong, terms_payload()])

    outcome = await extract_terms(
        CONTRACT_TEXT,
        chat,
        max_input_tokens=10_000,
        max_output_tokens=2_000,
        find_excerpts=no_excerpts,
        on_usage=UsageLog(),
    )

    assert outcome.attempts == 2
    assert outcome.terms.governing_law.value == "New York"
    retry = chat.calls[1].messages
    assert [message.role for message in retry] == [Role.USER, Role.ASSISTANT, Role.USER]
    assert "governing_law: the quote is not in the contract" in retry[2].content


async def test_issues_left_after_the_retry_stay_unverified() -> None:
    wrong = terms_payload(
        governing_law=QuotedText(value="Delaware", quote="the laws of the State of Delaware apply")
    )
    chat = ScriptedChatModel()
    chat.structured.extend([wrong, wrong])

    outcome = await extract_terms(
        CONTRACT_TEXT,
        chat,
        max_input_tokens=10_000,
        max_output_tokens=2_000,
        find_excerpts=no_excerpts,
        on_usage=UsageLog(),
    )

    assert outcome.terms.governing_law.status is FindingStatus.UNVERIFIED
    assert [issue.field for issue in outcome.unverified] == ["governing_law"]
    assert outcome.terms.agreement_date.status is FindingStatus.FOUND


async def test_invalid_output_is_retried_once_then_raised() -> None:
    chat = ScriptedChatModel()
    chat.structured.extend([ProviderOutputError("cut off"), ProviderOutputError("cut off again")])

    with pytest.raises(ProviderOutputError, match="cut off again"):
        await extract_terms(
            CONTRACT_TEXT,
            chat,
            max_input_tokens=10_000,
            max_output_tokens=2_000,
            find_excerpts=no_excerpts,
            on_usage=UsageLog(),
        )
    assert "Your previous reply was not valid: cut off" in chat.calls[1].messages[0].content


async def test_every_reply_reports_its_tokens_usable_or_not() -> None:
    chat = ScriptedChatModel()
    chat.structured.extend(
        [ProviderOutputError("cut off", usage=Usage(900, 4000)), terms_payload()]
    )
    log = UsageLog()

    outcome = await extract_terms(
        CONTRACT_TEXT,
        chat,
        max_input_tokens=10_000,
        max_output_tokens=2_000,
        find_excerpts=no_excerpts,
        on_usage=log,
    )

    assert log.reported == [Usage(900, 4000), Usage(1000, 200)]
    assert outcome.usage == Usage(1900, 4200)


@pytest.mark.parametrize(
    "second",
    [
        ProviderOutputError("cut off again", usage=Usage(900, 4000)),
        ProviderError("HTTP 529: overloaded", transient=True),
    ],
)
async def test_tokens_already_spent_are_reported_before_a_failure(second: ProviderError) -> None:
    wrong = terms_payload(
        governing_law=QuotedText(value="Delaware", quote="the laws of the State of Delaware apply")
    )
    chat = ScriptedChatModel()
    chat.structured.extend([wrong, second])
    log = UsageLog()

    with pytest.raises(ProviderError, match=str(second)):
        await extract_terms(
            CONTRACT_TEXT,
            chat,
            max_input_tokens=10_000,
            max_output_tokens=2_000,
            find_excerpts=no_excerpts,
            on_usage=log,
        )
    spent = [Usage(1000, 200)]
    if isinstance(second, ProviderOutputError):
        spent.append(second.usage)
    assert log.reported == spent


async def test_a_long_contract_is_cut_to_its_first_page_and_retrieved_passages() -> None:
    filler = "Boilerplate that says nothing about the terms. " * 400
    text = CONTRACT_TEXT + filler + "\nSchedule B. Exclusivity: Buyer is the exclusive distributor."
    exclusivity_start = text.index("Schedule B")
    queries_seen: list[str] = []

    async def find_excerpts(queries: Sequence[str]) -> list[Span]:
        queries_seen.extend(queries)
        return [Span(exclusivity_start, len(text))]

    chat = ScriptedChatModel()
    chat.structured.append(terms_payload())

    outcome = await extract_terms(
        text,
        chat,
        max_input_tokens=2_000,
        max_output_tokens=2_000,
        find_excerpts=find_excerpts,
        on_usage=UsageLog(),
    )

    request = chat.calls[0].messages[0].content
    assert outcome.strategy is ExtractionStrategy.EXCERPTS
    assert queries_seen == [spec.search_query for spec in FIELD_SPECS]
    assert request.startswith(EXCERPTS_NOTE)
    assert "SUPPLY AGREEMENT" in request
    assert "Buyer is the exclusive distributor." in request
    assert filler not in request
