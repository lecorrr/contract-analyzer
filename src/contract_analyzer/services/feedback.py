import uuid
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.db import contracts as contracts_db
from contract_analyzer.db.session import tenant_session


async def correction_cases(
    sessionmaker: async_sessionmaker[AsyncSession], tenant_id: uuid.UUID, *, since: datetime
) -> list[dict[str, object]]:
    """Reviewers' corrections in the shape of evaluation cases, oldest first."""
    async with tenant_session(sessionmaker, tenant_id) as session:
        corrections = await contracts_db.list_corrections(session, since=since)
    return [
        {
            "origin": "reviewer-correction",
            "contract_id": str(correction.contract_id),
            "field": correction.field,
            "expected": correction.value,
            "note": correction.note,
            "created_at": correction.created_at.isoformat(),
        }
        for correction in corrections
    ]
