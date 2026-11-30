import hashlib
import uuid
from array import array
from collections.abc import Sequence

from redis.asyncio import Redis

from contract_analyzer.embeddings.types import Embedder, Embeddings, EmbeddingTask


class EmbeddingCache:
    """Keeps vectors in Redis so that a tenant is not billed twice for the same text.

    Keys carry the tenant. A vector shared between tenants would show up as a free request on
    the second tenant's bill, telling it that someone else had embedded that exact text.
    """

    def __init__(self, redis: Redis, *, ttl_s: int) -> None:
        self._redis = redis
        self._ttl_s = ttl_s

    async def embed(
        self,
        embedder: Embedder,
        tenant_id: uuid.UUID,
        texts: Sequence[str],
        task: EmbeddingTask,
    ) -> Embeddings:
        """One vector per text, in order; billed_tokens covers only the texts embedded now."""
        if not texts:
            return Embeddings([], 0)
        keys = [_key(embedder, tenant_id, text, task) for text in texts]
        cached: list[bytes | None] = await self._redis.mget(keys)
        vectors: list[list[float] | None] = [_decode(raw) for raw in cached]
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        tokens = 0
        if missing:
            fresh = await embedder.embed([texts[index] for index in missing], task)
            tokens = fresh.billed_tokens
            async with self._redis.pipeline(transaction=False) as pipe:
                for index, vector in zip(missing, fresh.vectors, strict=True):
                    vectors[index] = vector
                    pipe.set(keys[index], array("f", vector).tobytes(), ex=self._ttl_s or None)
                await pipe.execute()
        return Embeddings([vector for vector in vectors if vector is not None], tokens)


def _key(embedder: Embedder, tenant_id: uuid.UUID, text: str, task: EmbeddingTask) -> str:
    model = f"{embedder.provider}:{embedder.model}:{embedder.dimensions}"
    digest = hashlib.sha256(text.encode()).hexdigest()
    return f"emb:{tenant_id}:{model}:{task}:{digest}"


def _decode(raw: bytes | None) -> list[float] | None:
    if raw is None:
        return None
    return array("f", raw).tolist()
