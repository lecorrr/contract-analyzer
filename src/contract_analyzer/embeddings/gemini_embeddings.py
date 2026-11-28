from collections.abc import Sequence
from itertools import batched

import httpx
import httpx2
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from contract_analyzer.core.budget import estimate_tokens
from contract_analyzer.core.errors import ProviderError, ProviderOutputError
from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask

_BATCH = 100
# The SDK sends through httpx2 by default, or through httpx when given an httpx client.
_TRANSPORT_ERRORS = (httpx.TransportError, httpx2.TransportError)
_TASK_TYPES = {
    EmbeddingTask.DOCUMENT: "RETRIEVAL_DOCUMENT",
    EmbeddingTask.QUERY: "RETRIEVAL_QUERY",
}


class GeminiEmbedder:
    def __init__(self, client: genai.Client, model: str, dimensions: int) -> None:
        self.provider = "gemini"
        self.model = model
        self.dimensions = dimensions
        self._client = client

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        config = types.EmbedContentConfig(
            task_type=_TASK_TYPES[task], output_dimensionality=self.dimensions
        )
        vectors: list[list[float]] = []
        for batch in batched(texts, _BATCH, strict=False):
            try:
                response = await self._client.aio.models.embed_content(
                    model=self.model, contents=list(batch), config=config
                )
            except genai_errors.APIError as e:
                transient = e.code == 429 or e.code >= 500
                raise ProviderError(
                    f"gemini embeddings: HTTP {e.code}: {e.message}", transient=transient
                ) from e
            except _TRANSPORT_ERRORS as e:
                raise ProviderError(f"gemini embeddings: {e!r}", transient=True) from e
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch) or any(item.values is None for item in embeddings):
                raise ProviderOutputError("gemini embeddings: response does not match the input")
            vectors.extend(list(item.values or []) for item in embeddings)
        # The Gemini API does not report usage for embeddings, so tokens are estimated.
        return Embeddings(vectors, sum(estimate_tokens(text) for text in texts))
