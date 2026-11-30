import asyncio
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain, zip_longest

from contract_analyzer.core.spans import Span
from contract_analyzer.core.sparse import encode_document, encode_query
from contract_analyzer.embeddings.cache import EmbeddingCache
from contract_analyzer.embeddings.types import Embedder, Embeddings, EmbeddingTask
from contract_analyzer.search.index import ChunkVectors, ContractIndex, SearchHit


@dataclass(frozen=True, slots=True)
class ChunkInput:
    chunk_id: uuid.UUID
    ordinal: int
    section: str | None
    text: str


@dataclass(frozen=True, slots=True)
class SearchResult:
    hits: list[SearchHit]
    embedding_tokens: int


class Retriever:
    """Embeds chunks and queries, and keeps the hybrid index in step with the database."""

    def __init__(
        self, embedder: Embedder, index: ContractIndex, cache: EmbeddingCache | None = None
    ) -> None:
        self.embedder = embedder
        self._index = index
        self._cache = cache

    async def index_contract(
        self,
        tenant_id: uuid.UUID,
        contract_id: uuid.UUID,
        title: str,
        chunks: Sequence[ChunkInput],
    ) -> int:
        """Replace the contract's vectors; returns the embedding tokens billed."""
        embeddings = await self._embed(
            tenant_id, [_with_context(title, chunk) for chunk in chunks], EmbeddingTask.DOCUMENT
        )
        vectors = [
            ChunkVectors(
                chunk_id=chunk.chunk_id,
                contract_id=contract_id,
                ordinal=chunk.ordinal,
                dense=dense,
                sparse=encode_document(f"{chunk.section or ''}\n{chunk.text}"),
            )
            for chunk, dense in zip(chunks, embeddings.vectors, strict=True)
        ]
        await self._index.delete_contract(tenant_id, contract_id)
        await self._index.upsert(tenant_id, vectors)
        return embeddings.billed_tokens

    async def search(
        self,
        tenant_id: uuid.UUID,
        query: str,
        *,
        contract_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> SearchResult:
        embeddings = await self._embed(tenant_id, [query], EmbeddingTask.QUERY)
        hits = await self._index.search(
            tenant_id,
            embeddings.vectors[0],
            encode_query(query),
            contract_ids=contract_ids,
            limit=limit,
        )
        return SearchResult(hits, embeddings.billed_tokens)

    async def remove_contract(self, tenant_id: uuid.UUID, contract_id: uuid.UUID) -> None:
        await self._index.delete_contract(tenant_id, contract_id)

    async def _embed(
        self, tenant_id: uuid.UUID, texts: Sequence[str], task: EmbeddingTask
    ) -> Embeddings:
        if self._cache is None:
            return await self.embedder.embed(texts, task)
        return await self._cache.embed(self.embedder, tenant_id, texts, task)


def _with_context(title: str, chunk: ChunkInput) -> str:
    """Prefix a chunk with its contract and section, which embeds better than the bare text."""
    header = f"{title}\n{chunk.section}" if chunk.section else title
    return f"{header}\n\n{chunk.text}"


def excerpt_finder(
    retriever: Retriever,
    tenant_id: uuid.UUID,
    contract_id: uuid.UUID,
    chunk_spans: Mapping[uuid.UUID, Span],
    *,
    on_tokens: Callable[[int], Awaitable[None]],
    hits_per_query: int = 3,
) -> Callable[[Sequence[str]], Awaitable[list[Span]]]:
    """Search one contract for each field's query; spans come back round-robin by rank.

    Round-robin gives every field its best passage before any field gets its second, so a
    tight budget still covers all fields.
    """

    async def find(queries: Sequence[str]) -> list[Span]:
        async with asyncio.TaskGroup() as group:
            searches = [
                group.create_task(
                    retriever.search(
                        tenant_id, query, contract_ids=[contract_id], limit=hits_per_query
                    )
                )
                for query in queries
            ]
        results = [search.result() for search in searches]
        await on_tokens(sum(result.embedding_tokens for result in results))
        ranked = chain.from_iterable(zip_longest(*(result.hits for result in results)))
        return [
            chunk_spans[hit.chunk_id]
            for hit in ranked
            if hit is not None and hit.chunk_id in chunk_spans
        ]

    return find
