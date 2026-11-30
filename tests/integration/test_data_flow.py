"""One contract followed from upload to every place its text and offsets come back out.

Offsets are counted in code points everywhere. The preamble puts characters that take several
UTF-8 bytes, or two UTF-16 units, before every quote, so a layer that counted otherwise would
cut the wrong text. The decomposed é must reach storage composed, or the quote that contains
it would not match.
"""

import json
import unicodedata
import uuid
from typing import Any

from contract_analyzer.core.terms import ClauseFinding
from contract_analyzer.db import contracts as contracts_db
from contract_analyzer.db.session import tenant_session
from contract_analyzer.llm.types import ToolCall
from contract_analyzer.services.tools import ToolBox
from tests.factories import CONTRACT_TEXT, terms_payload
from tests.integration.conftest import Harness

PREAMBLE = "Liefervertrag für Zürich, 供货合同 \U0001f4c4 \U0001d11e\r\n"
LIABILITY = "Each party's total liability (responsabilite\u0301) under this Agreement"
UPLOADED = PREAMBLE + CONTRACT_TEXT.replace(
    "Each party's total liability under this Agreement", LIABILITY
)
STORED = unicodedata.normalize("NFC", UPLOADED).replace("\r\n", "\n")


def evidence_items(terms: dict[str, Any]) -> list[dict[str, Any]]:
    items = [party["evidence"] for party in terms["parties"]]
    items += [
        finding["evidence"]
        for name, finding in terms.items()
        if name != "parties" and finding["evidence"] is not None
    ]
    return items


async def test_offsets_hold_from_upload_to_the_api_search_and_tools(harness: Harness) -> None:
    tenant = await harness.tenant()
    liability = (
        "Each party's total liability (responsabilité) under this Agreement shall not exceed"
    )
    harness.chat.structured.append(
        terms_payload(liability_cap=ClauseFinding(present=True, quote=liability))
    )
    created = await harness.client.post(
        "/v1/contracts",
        files={"file": ("supply.txt", UPLOADED.encode(), "text/plain")},
        headers=tenant.headers,
    )
    await harness.run_jobs()
    contract_id = uuid.UUID(created.json()["id"])

    async with tenant_session(harness.container.sessionmaker, tenant.id) as session:
        contract = await contracts_db.get_contract(session, contract_id, with_text=True)
        chunks = await contracts_db.list_chunks(session, contract_id)
        cut_by_postgres = await contracts_db.chunk_texts(session, [chunk.id for chunk in chunks])
    assert contract is not None
    assert (contract.text, contract.char_count) == (STORED, len(STORED))
    assert [chunk.text for chunk in cut_by_postgres] == [
        STORED[chunk.char_start : chunk.char_end] for chunk in chunks
    ]

    detail = (
        await harness.client.get(f"/v1/contracts/{contract_id}", headers=tenant.headers)
    ).json()
    assert detail["status"] == "ready"
    assert detail["extractions"][0]["unverified_fields"] == []
    assert detail["terms"]["liability_cap"]["status"] == "found"
    for item in evidence_items(detail["terms"]):
        assert STORED[item["start"] : item["end"]] == item["text"]

    hits = (
        await harness.client.post(
            "/v1/search", json={"query": "total liability responsabilité"}, headers=tenant.headers
        )
    ).json()
    assert hits
    assert any("responsabilité" in hit["text"] for hit in hits)
    for hit in hits:
        assert STORED[hit["start"] : hit["end"]] == hit["text"]

    tools = ToolBox(
        tenant_id=tenant.id,
        scope=None,
        sessionmaker=harness.container.sessionmaker,
        retriever=harness.container.retriever,
    )
    search = json.dumps({"query": "total liability responsabilité"})
    await tools.run(ToolCall("call-1", "search_clauses", search))
    await tools.run(
        ToolCall("call-2", "get_contract_terms", json.dumps({"contract_id": str(contract_id)}))
    )
    clauses = [source.text for source in tools.sources.values() if source.kind == "clause"]
    (summary,) = [source.text for source in tools.sources.values() if source.kind == "terms"]
    assert clauses
    assert all(text in STORED for text in clauses)
    assert "quote: \"Each party's total liability (responsabilité)" in summary
