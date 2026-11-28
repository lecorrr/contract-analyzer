import time
from collections.abc import AsyncIterator, Sequence

from pydantic import BaseModel

from contract_analyzer.core.errors import ProviderError
from contract_analyzer.llm.types import (
    ChatModel,
    Message,
    StreamEvent,
    Structured,
    ToolChoice,
    ToolSpec,
)
from contract_analyzer.metrics import LLM_REQUEST_SECONDS


class InstrumentedChatModel:
    """Records latency and outcome of every call to the wrapped model."""

    def __init__(self, inner: ChatModel) -> None:
        self.provider = inner.provider
        self.model = inner.model
        self._inner = inner

    async def generate_structured[M: BaseModel](
        self,
        *,
        system: str,
        messages: Sequence[Message],
        schema: type[M],
        max_output_tokens: int,
    ) -> Structured[M]:
        started = time.perf_counter()
        outcome = "error"
        try:
            result = await self._inner.generate_structured(
                system=system, messages=messages, schema=schema, max_output_tokens=max_output_tokens
            )
            outcome = "ok"
            return result
        except ProviderError as e:
            outcome = "transient_error" if e.transient else "error"
            raise
        finally:
            self._observe("structured", outcome, started)

    async def stream_turn(
        self,
        *,
        system: str,
        messages: Sequence[Message],
        tools: Sequence[ToolSpec],
        max_output_tokens: int,
        tool_choice: ToolChoice = "auto",
    ) -> AsyncIterator[StreamEvent]:
        started = time.perf_counter()
        outcome = "error"
        try:
            async for event in self._inner.stream_turn(
                system=system,
                messages=messages,
                tools=tools,
                max_output_tokens=max_output_tokens,
                tool_choice=tool_choice,
            ):
                yield event
            outcome = "ok"
        except ProviderError as e:
            outcome = "transient_error" if e.transient else "error"
            raise
        finally:
            self._observe("stream", outcome, started)

    def _observe(self, operation: str, outcome: str, started: float) -> None:
        LLM_REQUEST_SECONDS.labels(self.provider, self.model, operation, outcome).observe(
            time.perf_counter() - started
        )
