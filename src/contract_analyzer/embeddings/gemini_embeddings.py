from collections.abc import Sequence
from itertools import batched

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from contract_analyzer.core.budget import estimate_tokens
from contract_analyzer.core.errors import ProviderOutputError
from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask
from contract_analyzer.provider_errors import GEMINI_TRANSPORT_ERRORS, gemini_error

_BATCH = 100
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
            except (genai_errors.APIError, *GEMINI_TRANSPORT_ERRORS) as e:
                raise gemini_error(e, source="gemini embeddings") from e
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch) or any(item.values is None for item in embeddings):
                raise ProviderOutputError("gemini embeddings: response does not match the input")
            vectors.extend(list(item.values or []) for item in embeddings)
        # The Gemini API does not report usage for embeddings, so tokens are estimated.
        return Embeddings(vectors, sum(estimate_tokens(text) for text in texts))
