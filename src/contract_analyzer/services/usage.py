import logging
import uuid
from datetime import UTC, datetime
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.enums import UsageKind
from contract_analyzer.core.errors import BudgetExceededError, NotFoundError
from contract_analyzer.core.usage import Usage
from contract_analyzer.db import accounts
from contract_analyzer.db.session import tenant_session
from contract_analyzer.llm.pricing import cost_usd
from contract_analyzer.metrics import LLM_COST_USD, LLM_TOKENS

logger = logging.getLogger(__name__)


def month_start(now: datetime) -> datetime:
    return now.astimezone(UTC).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


def next_month_start(now: datetime) -> datetime:
    start = month_start(now)
    if start.month == 12:
        return start.replace(year=start.year + 1, month=1)
    return start.replace(month=start.month + 1)


async def check_budget(session: AsyncSession, tenant_id: uuid.UUID, *, now: datetime) -> None:
    """Refuse new model work once the tenant has spent its monthly budget."""
    tenant = await accounts.get_tenant(session, tenant_id)
    if tenant is None:
        raise NotFoundError(f"tenant {tenant_id} does not exist")
    if tenant.monthly_budget_usd is None:
        return
    spent = await accounts.cost_since(session, month_start(now))
    if spent >= tenant.monthly_budget_usd:
        retry_after = int((next_month_start(now) - now).total_seconds())
        raise BudgetExceededError(
            f"the monthly budget of ${tenant.monthly_budget_usd} is spent",
            retry_after_s=retry_after,
        )


async def record_embedding_usage(
    sessionmaker: async_sessionmaker[AsyncSession],
    tenant_id: uuid.UUID,
    *,
    provider: str,
    model: str,
    tokens: int,
) -> None:
    await record_usage_now(
        sessionmaker,
        tenant_id,
        kind=UsageKind.EMBEDDING,
        provider=provider,
        model=model,
        usage=Usage(tokens, 0),
    )


async def record_usage_now(
    sessionmaker: async_sessionmaker[AsyncSession],
    tenant_id: uuid.UUID,
    *,
    kind: UsageKind,
    provider: str,
    model: str,
    usage: Usage,
) -> None:
    """Record usage in a transaction of its own, so it stays counted if later work fails."""
    if usage == Usage():
        return
    async with tenant_session(sessionmaker, tenant_id) as session:
        await record_usage(
            session, tenant_id, kind=kind, provider=provider, model=model, usage=usage
        )


async def record_usage(
    session: AsyncSession,
    tenant_id: uuid.UUID,
    *,
    kind: UsageKind,
    provider: str,
    model: str,
    usage: Usage,
) -> Decimal | None:
    cost = cost_usd(model, usage)
    if cost is None:
        logger.warning("no price for model %s; usage recorded without cost", model)
    await accounts.record_usage(
        session,
        tenant_id=tenant_id,
        kind=kind,
        provider=provider,
        model=model,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cost_usd=cost,
    )
    LLM_TOKENS.labels(provider, model, kind, "input").inc(usage.input_tokens)
    LLM_TOKENS.labels(provider, model, kind, "output").inc(usage.output_tokens)
    if cost is not None:
        LLM_COST_USD.labels(provider, model, kind).inc(float(cost))
    return cost
