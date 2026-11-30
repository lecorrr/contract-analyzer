from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from contract_analyzer.core.budget import (
    chars_for_tokens,
    estimate_tokens,
    render_excerpts,
    select_excerpts,
)
from contract_analyzer.core.enums import ExtractionStrategy
from contract_analyzer.core.errors import ProviderOutputError
from contract_analyzer.core.prompts import (
    EXTRACTION_SYSTEM,
    extraction_request,
    grounding_feedback,
    invalid_output_feedback,
)
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import (
    FIELD_SPECS,
    ContractTerms,
    GroundingIssue,
    TermsPayload,
    ground_terms,
)
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.types import ChatModel, Message

# Parties and dates are almost always on the first page, so long contracts keep it whole.
_HEAD_CHARS = 4000
_MAX_ATTEMPTS = 2

type ExcerptFinder = Callable[[Sequence[str]], Awaitable[list[Span]]]
"""Given one search query per field, return candidate spans, most relevant first."""


@dataclass(frozen=True, slots=True)
class ExtractionLimits:
    max_input_tokens: int
    max_output_tokens: int


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    terms: ContractTerms
    unverified: tuple[GroundingIssue, ...]
    strategy: ExtractionStrategy
    usage: Usage
    attempts: int


async def extract_terms(
    text: str,
    chat: ChatModel,
    *,
    max_input_tokens: int,
    max_output_tokens: int,
    find_excerpts: ExcerptFinder,
    on_usage: Callable[[Usage], Awaitable[None]],
) -> ExtractionOutcome:
    """Extract and verify terms; one retry fixes invalid JSON or quotes that do not match.

    A contract that fits max_input_tokens goes to the model whole. A longer one is cut
    down to its first page plus the passages retrieved for each field. on_usage is awaited
    with the tokens of every reply as it arrives, usable or not, so a run that fails
    after a reply is still charged for it.
    """
    if estimate_tokens(text) <= max_input_tokens:
        strategy, context = ExtractionStrategy.FULL_TEXT, text
    else:
        strategy = ExtractionStrategy.EXCERPTS
        candidates = await find_excerpts([spec.search_query for spec in FIELD_SPECS])
        head = Span(0, min(len(text), _HEAD_CHARS))
        spans = select_excerpts([head, *candidates], chars_for_tokens(max_input_tokens))
        context = render_excerpts(text, spans)

    request = extraction_request(context, excerpts=strategy is ExtractionStrategy.EXCERPTS)
    messages = [Message.user(request)]
    usage = Usage()
    attempt = 1
    while True:
        try:
            reply = await chat.generate_structured(
                system=EXTRACTION_SYSTEM,
                messages=messages,
                schema=TermsPayload,
                max_output_tokens=max_output_tokens,
            )
        except ProviderOutputError as e:
            usage += e.usage
            await on_usage(e.usage)
            if attempt == _MAX_ATTEMPTS:
                raise
            messages = [Message.user(f"{request}\n\n{invalid_output_feedback(str(e))}")]
            attempt += 1
            continue
        usage += reply.usage
        await on_usage(reply.usage)
        grounded = ground_terms(reply.value, text)
        if not grounded.issues or attempt == _MAX_ATTEMPTS:
            return ExtractionOutcome(grounded.terms, grounded.issues, strategy, usage, attempt)
        messages = [
            *messages,
            Message.assistant(reply.value.model_dump_json()),
            Message.user(grounding_feedback(grounded.issues)),
        ]
        attempt += 1
