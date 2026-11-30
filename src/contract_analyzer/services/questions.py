import uuid
from collections.abc import AsyncIterator, Callable, Sequence
from datetime import datetime

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.enums import UsageKind
from contract_analyzer.core.errors import InvalidInputError
from contract_analyzer.core.usage import Usage
from contract_analyzer.db.models import Contract
from contract_analyzer.db.session import tenant_session
from contract_analyzer.llm.types import ChatModel
from contract_analyzer.services.assistant import AssistantEvent, answer_question
from contract_analyzer.services.retrieval import Retriever
from contract_analyzer.services.tools import ToolBox
from contract_analyzer.services.usage import (
    check_budget,
    record_embedding_usage,
    record_usage,
)


class QuestionService:
    def __init__(
        self,
        *,
        sessionmaker: async_sessionmaker[AsyncSession],
        retriever: Retriever,
        chat: ChatModel,
        max_steps: int,
        max_output_tokens: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._sessionmaker = sessionmaker
        self._retriever = retriever
        self._chat = chat
        self._max_steps = max_steps
        self._max_output_tokens = max_output_tokens
        self._clock = clock

    @property
    def model(self) -> str:
        return self._chat.model

    async def prepare(self, tenant_id: uuid.UUID, contract_ids: Sequence[uuid.UUID] | None) -> None:
        """Checks that must fail before a stream starts: budget and the requested scope."""
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            await check_budget(session, tenant_id, now=self._clock())
            if contract_ids:
                result = await session.execute(
                    select(Contract.id).where(Contract.id.in_(contract_ids))
                )
                missing = set(contract_ids) - set(result.scalars())
                if missing:
                    raise InvalidInputError(f"unknown contract ids: {sorted(map(str, missing))}")

    async def ask(
        self,
        tenant_id: uuid.UUID,
        question: str,
        contract_ids: Sequence[uuid.UUID] | None,
    ) -> AsyncIterator[AssistantEvent]:
        tools = ToolBox(
            tenant_id=tenant_id,
            scope=contract_ids,
            sessionmaker=self._sessionmaker,
            retriever=self._retriever,
        )

        async def record_turn(usage: Usage) -> None:
            await self._record(
                tenant_id, UsageKind.QUESTION, self._chat.provider, self._chat.model, usage
            )

        try:
            async for event in answer_question(
                question,
                chat=self._chat,
                tools=tools,
                today=self._clock().date(),
                max_steps=self._max_steps,
                max_output_tokens=self._max_output_tokens,
                on_usage=record_turn,
            ):
                yield event
        finally:
            embedder = self._retriever.embedder
            await record_embedding_usage(
                self._sessionmaker,
                tenant_id,
                provider=embedder.provider,
                model=embedder.model,
                tokens=tools.embedding_tokens,
            )

    async def _record(
        self, tenant_id: uuid.UUID, kind: UsageKind, provider: str, model: str, usage: Usage
    ) -> None:
        async with tenant_session(self._sessionmaker, tenant_id) as session:
            await record_usage(
                session, tenant_id, kind=kind, provider=provider, model=model, usage=usage
            )
