import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from http import HTTPStatus
from itertools import batched

from qdrant_client import AsyncQdrantClient
from qdrant_client import models as qm
from qdrant_client.http.exceptions import UnexpectedResponse

from contract_analyzer.core.errors import ContractAnalyzerError
from contract_analyzer.core.sparse import SparseVector

DENSE = "dense"
SPARSE = "sparse"
_UPSERT_BATCH = 256


class IndexConfigError(ContractAnalyzerError):
    pass


@dataclass(frozen=True, slots=True)
class ChunkVectors:
    chunk_id: uuid.UUID
    contract_id: uuid.UUID
    ordinal: int
    dense: list[float]
    sparse: SparseVector


@dataclass(frozen=True, slots=True)
class SearchHit:
    chunk_id: uuid.UUID
    contract_id: uuid.UUID
    score: float


class ContractIndex:
    """Chunk vectors in one Qdrant collection, partitioned by tenant through the payload.

    Every read and delete is filtered by tenant_id; there is no unfiltered query.
    """

    def __init__(self, client: AsyncQdrantClient, collection: str) -> None:
        self._client = client
        self._collection = collection

    async def ensure_collection(self, dimensions: int) -> None:
        """Create the collection and its payload indexes if missing.

        The API and the worker run this at the same time on a fresh deployment, so a
        collection created by the other process in between is accepted.
        """
        if not await self._client.collection_exists(self._collection):
            try:
                await self._client.create_collection(
                    self._collection,
                    vectors_config={
                        DENSE: qm.VectorParams(size=dimensions, distance=qm.Distance.COSINE)
                    },
                    sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
                )
            except UnexpectedResponse as e:
                if e.status_code != HTTPStatus.CONFLICT:
                    raise
        await self._check_dimensions(dimensions)
        await self._client.create_payload_index(
            self._collection,
            "tenant_id",
            field_schema=qm.KeywordIndexParams(type=qm.KeywordIndexType.KEYWORD, is_tenant=True),
        )
        await self._client.create_payload_index(
            self._collection, "contract_id", field_schema=qm.PayloadSchemaType.KEYWORD
        )

    async def upsert(self, tenant_id: uuid.UUID, chunks: Sequence[ChunkVectors]) -> None:
        for batch in batched(chunks, _UPSERT_BATCH, strict=False):
            points = [
                qm.PointStruct(
                    id=str(chunk.chunk_id),
                    vector={
                        DENSE: chunk.dense,
                        SPARSE: qm.SparseVector(
                            indices=list(chunk.sparse.indices), values=list(chunk.sparse.values)
                        ),
                    },
                    payload={
                        "tenant_id": str(tenant_id),
                        "contract_id": str(chunk.contract_id),
                        "ordinal": chunk.ordinal,
                    },
                )
                for chunk in batch
            ]
            await self._client.upsert(self._collection, points, wait=True)

    async def search(
        self,
        tenant_id: uuid.UUID,
        dense: list[float],
        sparse: SparseVector,
        *,
        contract_ids: Sequence[uuid.UUID] | None,
        limit: int,
    ) -> list[SearchHit]:
        """Hybrid search: dense and sparse candidates fused with reciprocal rank fusion."""
        if contract_ids is not None and not contract_ids:
            return []
        scope = _scope(tenant_id, contract_ids)
        candidates = max(limit * 4, 20)
        prefetch = [qm.Prefetch(query=dense, using=DENSE, limit=candidates, filter=scope)]
        if sparse.indices:
            sparse_query = qm.SparseVector(indices=list(sparse.indices), values=list(sparse.values))
            prefetch.append(
                qm.Prefetch(query=sparse_query, using=SPARSE, limit=candidates, filter=scope)
            )
        response = await self._client.query_points(
            self._collection,
            prefetch=prefetch,
            query=qm.FusionQuery(fusion=qm.Fusion.RRF),
            query_filter=scope,
            limit=limit,
            with_payload=["contract_id"],
        )
        return [
            SearchHit(
                uuid.UUID(str(point.id)), uuid.UUID(str(point.payload["contract_id"])), point.score
            )
            for point in response.points
            if point.payload is not None
        ]

    async def delete_contract(self, tenant_id: uuid.UUID, contract_id: uuid.UUID) -> None:
        await self._client.delete(
            self._collection,
            points_selector=qm.FilterSelector(filter=_scope(tenant_id, [contract_id])),
            wait=True,
        )

    async def is_ready(self) -> bool:
        return await self._client.collection_exists(self._collection)

    async def _check_dimensions(self, dimensions: int) -> None:
        info = await self._client.get_collection(self._collection)
        vectors = info.config.params.vectors
        existing = vectors.get(DENSE) if isinstance(vectors, dict) else None
        if existing is None or existing.size != dimensions:
            size = existing.size if existing is not None else "none"
            raise IndexConfigError(
                f"Qdrant collection {self._collection!r} has dense size {size} but "
                f"EMBEDDING_DIMENSIONS is {dimensions}; reindex into a new collection"
            )


def _scope(tenant_id: uuid.UUID, contract_ids: Sequence[uuid.UUID] | None) -> qm.Filter:
    conditions: list[qm.Condition] = [
        qm.FieldCondition(key="tenant_id", match=qm.MatchValue(value=str(tenant_id)))
    ]
    if contract_ids is not None:
        conditions.append(
            qm.FieldCondition(
                key="contract_id", match=qm.MatchAny(any=[str(c) for c in contract_ids])
            )
        )
    return qm.Filter(must=conditions)
