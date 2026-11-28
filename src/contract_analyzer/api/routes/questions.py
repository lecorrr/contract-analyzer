import logging
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse, ServerSentEvent

from contract_analyzer.api.dependencies import AskQuestions, ContainerDep
from contract_analyzer.api.schemas import AnswerOut, CitationOut, QuestionIn, TokenUsageOut
from contract_analyzer.core.errors import ContractAnalyzerError, ProviderError, ProviderOutputError
from contract_analyzer.llm.pricing import cost_usd
from contract_analyzer.services.assistant import AnswerDelta, AnswerDone, ToolStarted

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/questions", tags=["questions"])


@dataclass(frozen=True, slots=True)
class _Question:
    tenant_id: uuid.UUID
    text: str
    contract_ids: list[uuid.UUID] | None


async def _prepared(
    body: QuestionIn, container: ContainerDep, principal: AskQuestions
) -> _Question:
    # Runs before any response bytes are sent, so budget and scope errors keep their status.
    await container.questions.prepare(principal.tenant_id, body.contract_ids)
    return _Question(principal.tenant_id, body.question, body.contract_ids)


Prepared = Annotated[_Question, Depends(_prepared)]


@router.post("")
async def ask(question: Prepared, container: ContainerDep) -> AnswerOut:
    """Answer a question from the contracts, with citations, in one response."""
    async for event in container.questions.ask(
        question.tenant_id, question.text, question.contract_ids
    ):
        if isinstance(event, AnswerDone):
            return _answer(event, container.questions.model)
    raise ProviderOutputError("the assistant finished without an answer")


@router.post("/stream", response_class=EventSourceResponse)
async def ask_stream(question: Prepared, container: ContainerDep) -> AsyncIterator[ServerSentEvent]:
    """The same answer as server-sent events: `tool`, `delta`, then `done` (or `error`)."""
    try:
        async for event in container.questions.ask(
            question.tenant_id, question.text, question.contract_ids
        ):
            match event:
                case ToolStarted(step=step, name=name):
                    yield ServerSentEvent(event="tool", data={"step": step, "name": name})
                case AnswerDelta(step=step, text=text):
                    yield ServerSentEvent(event="delta", data={"step": step, "text": text})
                case AnswerDone():
                    answer = _answer(event, container.questions.model)
                    yield ServerSentEvent(event="done", data=answer)
    except ProviderError as e:
        logger.warning("model provider failed during a stream: %s", e)
        yield ServerSentEvent(event="error", data={"code": "provider_error", "detail": str(e)})
    except ContractAnalyzerError as e:
        yield ServerSentEvent(event="error", data={"code": "error", "detail": str(e)})


def _answer(done: AnswerDone, model: str) -> AnswerOut:
    return AnswerOut(
        answer=done.answer,
        grounded=done.grounded,
        citations=[
            CitationOut(
                id=source.id,
                kind=source.kind,
                contract_id=source.contract_id,
                contract_title=source.contract_title,
                section=source.section,
                text=source.text,
            )
            for source in done.citations
        ],
        unknown_citations=list(done.unknown_citations),
        steps=done.steps,
        usage=TokenUsageOut(
            input_tokens=done.usage.input_tokens, output_tokens=done.usage.output_tokens
        ),
        cost_usd=cost_usd(model, done.usage),
    )
