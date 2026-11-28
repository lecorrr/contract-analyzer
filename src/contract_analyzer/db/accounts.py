import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal

from sqlalchemy import func, or_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from contract_analyzer.core.enums import UsageKind
from contract_analyzer.db.models import ApiKey, Tenant, UsageEvent

_TOUCH_INTERVAL = timedelta(minutes=1)


@dataclass(frozen=True, slots=True)
class UsageTotal:
    kind: UsageKind
    provider: str
    model: str
    requests: int
    input_tokens: int
    output_tokens: int
    cost_usd: Decimal


async def create_tenant(
    session: AsyncSession, name: str, monthly_budget_usd: Decimal | None
) -> Tenant:
    tenant = Tenant(name=name, monthly_budget_usd=monthly_budget_usd)
    session.add(tenant)
    await session.flush()
    return tenant


async def get_tenant(session: AsyncSession, tenant_id: uuid.UUID) -> Tenant | None:
    return await session.get(Tenant, tenant_id)


async def add_api_key(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    name: str,
    prefix: str,
    key_hash: bytes,
    scopes: Sequence[str],
) -> ApiKey:
    key = ApiKey(
        tenant_id=tenant_id, name=name, prefix=prefix, key_hash=key_hash, scopes=list(scopes)
    )
    session.add(key)
    await session.flush()
    return key


async def find_active_key(session: AsyncSession, prefix: str) -> ApiKey | None:
    result = await session.execute(
        select(ApiKey).where(ApiKey.prefix == prefix, ApiKey.revoked_at.is_(None))
    )
    return result.scalar_one_or_none()


async def touch_key(session: AsyncSession, key_id: uuid.UUID) -> None:
    """Record use, at most once a minute per key to avoid a write on every request."""
    await session.execute(
        update(ApiKey)
        .where(
            ApiKey.id == key_id,
            or_(
                ApiKey.last_used_at.is_(None),
                ApiKey.last_used_at < func.now() - _TOUCH_INTERVAL,
            ),
        )
        .values(last_used_at=func.now())
    )


async def revoke_key(session: AsyncSession, prefix: str) -> bool:
    result = await session.execute(
        update(ApiKey)
        .where(ApiKey.prefix == prefix, ApiKey.revoked_at.is_(None))
        .values(revoked_at=func.now())
        .returning(ApiKey.id)
    )
    return result.scalar_one_or_none() is not None


async def record_usage(
    session: AsyncSession,
    *,
    tenant_id: uuid.UUID,
    kind: UsageKind,
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int,
    cost_usd: Decimal | None,
) -> None:
    session.add(
        UsageEvent(
            tenant_id=tenant_id,
            kind=kind.value,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost_usd,
        )
    )
    await session.flush()


async def cost_since(session: AsyncSession, since: datetime) -> Decimal:
    result = await session.execute(
        select(func.coalesce(func.sum(UsageEvent.cost_usd), 0)).where(
            UsageEvent.created_at >= since
        )
    )
    total: Decimal | None = result.scalar_one()
    return total or Decimal(0)


async def usage_since(session: AsyncSession, since: datetime) -> list[UsageTotal]:
    result = await session.execute(
        select(
            UsageEvent.kind,
            UsageEvent.provider,
            UsageEvent.model,
            func.count(),
            func.sum(UsageEvent.input_tokens),
            func.sum(UsageEvent.output_tokens),
            func.coalesce(func.sum(UsageEvent.cost_usd), 0),
        )
        .where(UsageEvent.created_at >= since)
        .group_by(UsageEvent.kind, UsageEvent.provider, UsageEvent.model)
        .order_by(UsageEvent.kind, UsageEvent.provider, UsageEvent.model)
    )
    return [
        UsageTotal(
            UsageKind(kind),
            provider,
            model,
            count,
            int(tokens_in or 0),
            int(tokens_out or 0),
            cost or Decimal(0),
        )
        for kind, provider, model, count, tokens_in, tokens_out, cost in result
    ]
