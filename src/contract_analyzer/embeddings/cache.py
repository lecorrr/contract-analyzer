import hashlib
from array import array
from collections.abc import Sequence

from redis.asyncio import Redis

from contract_analyzer.embeddings.types import Embedder, Embeddings, EmbeddingTask


class CachedEmbedder:
    """Keeps vectors in Redis, keyed by model and text hash, so repeated texts are not re-billed."""

    def __init__(self, inner: Embedder, redis: Redis, *, ttl_s: int) -> None:
        self.provider = inner.provider
        self.model = inner.model
        self.dimensions = inner.dimensions
        self._inner = inner
        self._redis = redis
        self._ttl_s = ttl_s

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        if not texts:
            return Embeddings([], 0)
        keys = [self._key(text, task) for text in texts]
        cached: list[bytes | None] = await self._redis.mget(keys)
        vectors: list[list[float] | None] = [_decode(raw) for raw in cached]
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        tokens = 0
        if missing:
            fresh = await self._inner.embed([texts[index] for index in missing], task)
            tokens = fresh.billed_tokens
            async with self._redis.pipeline(transaction=False) as pipe:
                for index, vector in zip(missing, fresh.vectors, strict=True):
                    vectors[index] = vector
                    pipe.set(keys[index], array("f", vector).tobytes(), ex=self._ttl_s or None)
                await pipe.execute()
        return Embeddings([vector for vector in vectors if vector is not None], tokens)

    def _key(self, text: str, task: EmbeddingTask) -> str:
        digest = hashlib.sha256(text.encode()).hexdigest()
        return f"emb:{self.provider}:{self.model}:{self.dimensions}:{task}:{digest}"


def _decode(raw: bytes | None) -> list[float] | None:
    if raw is None:
        return None
    return array("f", raw).tolist()
