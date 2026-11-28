from fastapi import APIRouter

from contract_analyzer.api.dependencies import ContainerDep, ReadContracts
from contract_analyzer.api.schemas import SearchHitOut, SearchIn

router = APIRouter(tags=["search"])


@router.post("/search")
async def search(
    body: SearchIn, container: ContainerDep, principal: ReadContracts
) -> list[SearchHitOut]:
    """Hybrid (semantic and keyword) search over the text of the caller's contracts."""
    matches = await container.contracts.search(
        principal.tenant_id, body.query, contract_ids=body.contract_ids, limit=body.limit
    )
    return [
        SearchHitOut(
            contract_id=match.chunk.contract_id,
            contract_title=match.chunk.contract_title,
            chunk_id=match.chunk.chunk_id,
            section=match.chunk.section,
            start=match.chunk.start,
            end=match.chunk.end,
            text=match.chunk.text,
            score=match.score,
        )
        for match in matches
    ]
