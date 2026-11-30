"""Embeddings are cached per tenant: a tenant pays once for a text, and only for its own texts."""

import uuid
from collections.abc import Sequence

import pytest

from contract_analyzer.embeddings.hashing import HashingEmbedder
from contract_analyzer.embeddings.types import Embeddings, EmbeddingTask
from tests.factories import CONTRACT_TEXT, terms_payload
from tests.integration.conftest import Harness

QUERY = "notice before the end of the term to stop the renewal"


class BillingEmbedder:
    """Hashing vectors billed at one token per word; keeps every text it was sent."""

    def __init__(self) -> None:
        self._vectors = HashingEmbedder()
        self.provider = "local"
        self.model = "billing"
        self.dimensions = self._vectors.dimensions
        self.sent: list[str] = []

    async def embed(self, texts: Sequence[str], task: EmbeddingTask) -> Embeddings:
        self.sent.extend(texts)
        embeddings = await self._vectors.embed(texts, task)
        return Embeddings(embeddings.vectors, sum(len(text.split()) for text in texts))


@pytest.fixture
def embedder() -> BillingEmbedder:
    return BillingEmbedder()


async def test_a_tenant_is_not_billed_again_for_a_text_it_embedded(
    harness: Harness, embedder: BillingEmbedder
) -> None:
    tenant = uuid.uuid4()
    retriever = harness.container.retriever

    first = await retriever.search(tenant, QUERY, contract_ids=None, limit=3)
    again = await retriever.search(tenant, QUERY, contract_ids=None, limit=3)

    assert first.embedding_tokens == len(QUERY.split())
    assert again.embedding_tokens == 0
    assert embedder.sent == [QUERY]


async def test_tenants_do_not_share_cached_embeddings(
    harness: Harness, embedder: BillingEmbedder
) -> None:
    retriever = harness.container.retriever

    for tenant in (uuid.uuid4(), uuid.uuid4()):
        result = await retriever.search(tenant, QUERY, contract_ids=None, limit=3)
        assert result.embedding_tokens == len(QUERY.split())

    assert embedder.sent == [QUERY, QUERY]


async def test_each_tenant_is_billed_for_indexing_its_own_copy_of_a_contract(
    harness: Harness, embedder: BillingEmbedder
) -> None:
    tenants = [await harness.tenant(), await harness.tenant()]
    for tenant in tenants:
        harness.chat.structured.append(terms_payload())
        created = await harness.client.post(
            "/v1/contracts",
            files={"file": ("supply.txt", CONTRACT_TEXT.encode(), "text/plain")},
            headers=tenant.headers,
        )
        assert created.status_code == 201, created.text
    await harness.run_jobs()

    for tenant in tenants:
        usage = (await harness.client.get("/v1/usage", headers=tenant.headers)).json()
        embedding = [line for line in usage["lines"] if line["kind"] == "embedding"]
        assert [(line["model"], line["requests"]) for line in embedding] == [("billing", 1)]
        assert embedding[0]["input_tokens"] > 0
