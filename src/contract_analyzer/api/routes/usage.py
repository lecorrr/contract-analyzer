from decimal import Decimal

from fastapi import APIRouter

from contract_analyzer.api.dependencies import ContainerDep, ReadContracts
from contract_analyzer.api.schemas import UsageLineOut, UsageOut

router = APIRouter(tags=["usage"])


@router.get("/usage")
async def get_usage(container: ContainerDep, principal: ReadContracts) -> UsageOut:
    """Model and embedding usage this calendar month (UTC), with cost at list prices."""
    report = await container.contracts.usage(principal.tenant_id)
    lines = [UsageLineOut.model_validate(total) for total in report.totals]
    return UsageOut(
        period_start=report.period_start,
        budget_usd=report.budget_usd,
        cost_usd=sum((line.cost_usd for line in lines), Decimal(0)),
        lines=lines,
    )
