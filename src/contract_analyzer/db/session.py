import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import event, func, select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import ORMExecuteState, Session, with_loader_criteria

from contract_analyzer.db.base import TenantScoped

_TENANT_KEY = "tenant_id"


class TenantAwareSession(Session):
    """Adds the session's tenant to every ORM statement on TenantScoped tables."""


@event.listens_for(TenantAwareSession, "do_orm_execute")
def _scope_to_tenant(state: ORMExecuteState) -> None:
    if not (state.is_select or state.is_update or state.is_delete):
        return
    if state.is_column_load or state.is_relationship_load:
        return
    # A session without a tenant matches no tenant rows at all.
    tenant_id: uuid.UUID | None = state.session.info.get(_TENANT_KEY)
    state.statement = state.statement.options(
        with_loader_criteria(
            TenantScoped,
            lambda cls: cls.tenant_id == tenant_id,
            include_aliases=True,
        )
    )


def create_engine(url: str, *, pool_size: int = 10) -> AsyncEngine:
    return create_async_engine(
        url,
        pool_size=pool_size,
        pool_pre_ping=True,
        connect_args={"server_settings": {"application_name": "contract-analyzer"}},
    )


def create_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False, sync_session_class=TenantAwareSession)


@asynccontextmanager
async def tenant_session(
    sessionmaker: async_sessionmaker[AsyncSession], tenant_id: uuid.UUID
) -> AsyncIterator[AsyncSession]:
    """One transaction for one tenant, committed on success.

    The tenant is set for the ORM filter and, with set_config(..., is_local => true), for
    row-level security in this transaction only, so it never leaks to the next user of a
    pooled connection.
    """
    async with sessionmaker() as session, session.begin():
        session.info[_TENANT_KEY] = tenant_id
        await session.execute(select(func.set_config("app.tenant_id", str(tenant_id), True)))
        yield session


@asynccontextmanager
async def system_session(
    sessionmaker: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    """A transaction without a tenant: for tenants, API keys and other unscoped tables."""
    async with sessionmaker() as session, session.begin():
        yield session
