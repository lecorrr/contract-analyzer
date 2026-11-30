from collections.abc import Sequence
from itertools import batched

import openai
from openai import AsyncOpenAI

from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask
from contract_analyzer.provider_errors import openai_error

_BATCH = 128


class OpenAIEmbedder:
    def __init__(self, client: AsyncOpenAI, model: str, dimensions: int) -> None:
        self.provider = "openai"
        self.model = model
        self.dimensions = dimensions
        self._client = client

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        vectors: list[list[float]] = []
        tokens = 0
        for batch in batched(texts, _BATCH, strict=False):
            try:
                response = await self._client.embeddings.create(
                    model=self.model, input=list(batch), dimensions=self.dimensions
                )
            except openai.APIError as e:
                raise openai_error(e, source="openai embeddings") from e
            vectors.extend(item.embedding for item in sorted(response.data, key=lambda d: d.index))
            tokens += response.usage.prompt_tokens
        return Embeddings(vectors, tokens)
