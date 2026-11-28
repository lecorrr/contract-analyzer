import math
from collections.abc import Sequence

from contract_analyzer.core.sparse import term_index, terms
from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask


class HashingEmbedder:
    """Deterministic bag-of-words vectors with no network or model files, for tests."""

    def __init__(self, dimensions: int = 256) -> None:
        self.provider = "local"
        self.model = "hashing"
        self.dimensions = dimensions

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        return Embeddings([self._vector(text) for text in texts], 0)

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for term in terms(text):
            vector[term_index(term) % self.dimensions] += 1.0
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0:
            vector[0] = 1.0
            return vector
        return [value / norm for value in vector]
