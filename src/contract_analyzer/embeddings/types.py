from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class EmbeddingTask(StrEnum):
    DOCUMENT = "document"
    QUERY = "query"


@dataclass(frozen=True, slots=True)
class Embeddings:
    vectors: list[list[float]]
    billed_tokens: int


class Embedder(Protocol):
    provider: str
    model: str
    dimensions: int

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        """Return one vector per text, in order."""
        ...
