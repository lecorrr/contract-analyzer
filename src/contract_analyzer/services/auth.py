import hashlib
import hmac
import re
import secrets
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from contract_analyzer.core.enums import Scope
from contract_analyzer.db import accounts
from contract_analyzer.db.session import system_session

_KEY_FORMAT = re.compile(r"ca_([0-9a-f]{12})_[A-Za-z0-9_-]{43}")


@dataclass(frozen=True, slots=True)
class NewApiKey:
    """A freshly generated key; plaintext is shown once and never stored."""

    plaintext: str
    prefix: str
    key_hash: bytes


@dataclass(frozen=True, slots=True)
class Principal:
    tenant_id: uuid.UUID
    key_id: uuid.UUID
    scopes: frozenset[Scope]


def generate_api_key() -> NewApiKey:
    prefix = secrets.token_hex(6)
    plaintext = f"ca_{prefix}_{secrets.token_urlsafe(32)}"
    return NewApiKey(plaintext, prefix, hash_api_key(plaintext))


def hash_api_key(plaintext: str) -> bytes:
    # Keys carry 256 bits of randomness, so a fast hash is enough; no password KDF needed.
    return hashlib.sha256(plaintext.encode()).digest()


async def authenticate(
    sessionmaker: async_sessionmaker[AsyncSession], plaintext: str
) -> Principal | None:
    match = _KEY_FORMAT.fullmatch(plaintext)
    if match is None:
        return None
    async with system_session(sessionmaker) as session:
        key = await accounts.find_active_key(session, match.group(1))
        if key is None or not hmac.compare_digest(key.key_hash, hash_api_key(plaintext)):
            return None
        await accounts.touch_key(session, key.id)
        return Principal(key.tenant_id, key.id, frozenset(Scope(scope) for scope in key.scopes))


async def create_tenant(
    sessionmaker: async_sessionmaker[AsyncSession],
    name: str,
    *,
    monthly_budget_usd: Decimal | None,
) -> uuid.UUID:
    async with system_session(sessionmaker) as session:
        tenant = await accounts.create_tenant(session, name, monthly_budget_usd)
        return tenant.id


async def issue_api_key(
    sessionmaker: async_sessionmaker[AsyncSession],
    tenant_id: uuid.UUID,
    name: str,
    scopes: Iterable[Scope],
) -> NewApiKey:
    key = generate_api_key()
    async with system_session(sessionmaker) as session:
        await accounts.add_api_key(
            session,
            tenant_id=tenant_id,
            name=name,
            prefix=key.prefix,
            key_hash=key.key_hash,
            scopes=sorted(scope.value for scope in scopes),
        )
    return key


async def revoke_api_key(sessionmaker: async_sessionmaker[AsyncSession], prefix: str) -> bool:
    async with system_session(sessionmaker) as session:
        return await accounts.revoke_key(session, prefix)
