import asyncio
import base64
import os
import shutil
import subprocess
import sys
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from urllib.parse import quote, urlsplit

import asyncpg
import httpx
import pytest
from arq import create_pool
from arq.connections import RedisSettings
from arq.worker import Worker
from asgi_lifespan import LifespanManager
from qdrant_client import AsyncQdrantClient
from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from starlette.types import ASGIApp

from contract_analyzer.api.app import create_app
from contract_analyzer.container import Container, Overrides
from contract_analyzer.core.enums import Scope
from contract_analyzer.embeddings.hashing import HashingEmbedder
from contract_analyzer.embeddings.types import Embedder
from contract_analyzer.llm.scripted import ScriptedChatModel
from contract_analyzer.services import auth
from contract_analyzer.settings import Settings
from contract_analyzer.worker import WorkerSettings
from tests.conftest import ROOT, required_env

TEST_DATABASE = "contract_analyzer_test"
WEBHOOK_KEY = base64.b64encode(b"k" * 32).decode()


@dataclass(frozen=True)
class DatabaseUrls:
    owner: str
    app: str


@pytest.fixture(scope="session")
async def database() -> DatabaseUrls:
    """A fresh database with the production roles, migrated through the real CLI command."""
    admin_url = required_env("TEST_DATABASE_ADMIN_URL")
    psql = shutil.which("psql")
    if psql is None:
        pytest.fail("the integration tests need the psql client on PATH")
    admin = await asyncpg.connect(admin_url)
    try:
        await admin.execute(f"DROP DATABASE IF EXISTS {TEST_DATABASE} WITH (FORCE)")
        await admin.execute(f"CREATE DATABASE {TEST_DATABASE}")
    finally:
        await admin.close()
    # The roles are per server: on one that already has them (the Compose one), their
    # passwords stay what they are, so the tests must be told them.
    owner_password = os.environ.get("TEST_OWNER_PASSWORD") or "ca_owner"
    app_password = os.environ.get("TEST_APP_PASSWORD") or "ca_app"
    roles_sql = ROOT / "deploy" / "postgres" / "roles.sql"
    await _run(
        psql,
        admin_url,
        "--quiet",
        "-v",
        f"owner_password={owner_password}",
        "-v",
        f"app_password={app_password}",
        "-v",
        f"database={TEST_DATABASE}",
        "-f",
        str(roles_sql),
    )
    location = urlsplit(admin_url)
    server = f"{location.hostname}:{location.port or 5432}/{TEST_DATABASE}"
    urls = DatabaseUrls(
        owner=f"postgresql+asyncpg://ca_owner:{quote(owner_password, safe='')}@{server}",
        app=f"postgresql+asyncpg://ca_app:{quote(app_password, safe='')}@{server}",
    )
    await _run(
        sys.executable,
        "-m",
        "contract_analyzer.cli",
        "migrate",
        env=os.environ | {"MIGRATIONS_DATABASE_URL": urls.owner, "DATABASE_URL": urls.app},
    )
    return urls


async def _run(*command: str, env: dict[str, str] | None = None) -> None:
    result = await asyncio.to_thread(
        subprocess.run, command, check=False, capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        pytest.fail(f"{command[0]} failed:\n{result.stdout}\n{result.stderr}")


@pytest.fixture(scope="session")
async def owner_engine(database: DatabaseUrls) -> AsyncIterator[AsyncEngine]:
    engine = create_async_engine(database.owner)
    yield engine
    await engine.dispose()


@pytest.fixture(scope="session")
def redis_url() -> str:
    return required_env("TEST_REDIS_URL")


@pytest.fixture(scope="session")
def qdrant_url() -> str:
    """A Qdrant server when TEST_QDRANT_URL is set (always in CI), else the in-process engine."""
    url = os.environ.get("TEST_QDRANT_URL", "")
    if not url and os.environ.get("CI"):
        pytest.fail("TEST_QDRANT_URL is not set in the pipeline")
    return url or ":memory:"


@pytest.fixture(scope="session")
async def collection(qdrant_url: str) -> AsyncIterator[str]:
    name = f"test_{uuid.uuid4().hex[:12]}"
    yield name
    if qdrant_url != ":memory:":
        client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
        await client.delete_collection(name)
        await client.close()


@pytest.fixture(scope="session", autouse=True)
async def no_collections_left_behind(qdrant_url: str) -> AsyncIterator[None]:
    """Locally the tests share the Compose Qdrant, so each must remove what it creates."""
    if qdrant_url == ":memory:":
        yield
        return
    client = AsyncQdrantClient(url=qdrant_url, check_compatibility=False)
    before = await _collection_names(client)
    yield
    left_behind = await _collection_names(client) - before
    await client.close()
    assert not left_behind, f"tests left Qdrant collections behind: {sorted(left_behind)}"


async def _collection_names(client: AsyncQdrantClient) -> set[str]:
    return {collection.name for collection in (await client.get_collections()).collections}


@pytest.fixture(autouse=True)
async def clean_state(owner_engine: AsyncEngine, redis_url: str) -> None:
    async with owner_engine.begin() as connection:
        await connection.execute(text("TRUNCATE tenants CASCADE"))
    redis = Redis.from_url(redis_url)
    await redis.flushdb()
    await redis.aclose()


@pytest.fixture
def settings_overrides() -> dict[str, Any]:
    return {}


@pytest.fixture
def settings(
    database: DatabaseUrls,
    redis_url: str,
    qdrant_url: str,
    collection: str,
    settings_overrides: dict[str, Any],
) -> Settings:
    values: dict[str, Any] = {
        "database_url": database.app,
        "migrations_database_url": database.owner,
        "redis_url": redis_url,
        "qdrant_url": qdrant_url,
        "qdrant_collection": collection,
        "llm_provider": "openai",
        "openai_api_key": "unused-in-tests",
        "embedding_provider": "openai",
        "webhook_secret_key": WEBHOOK_KEY,
        "webhook_allow_private_urls": True,
        "rate_limit_per_minute": 1000,
        "question_rate_limit_per_minute": 1000,
        "worker_metrics_port": 0,
    }
    return Settings(_env_file=None, **(values | settings_overrides))


@dataclass
class WebhookReceiver:
    statuses: list[int] = field(default_factory=list)
    requests: list[httpx.Request] = field(default_factory=list)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        status = self.statuses.pop(0) if self.statuses else 200
        return httpx.Response(status)


@dataclass
class Harness:
    client: httpx.AsyncClient
    asgi_app: ASGIApp
    container: Container
    chat: ScriptedChatModel
    gemini: ScriptedChatModel
    receiver: WebhookReceiver
    redis_url: str

    async def run_jobs(self) -> None:
        """Run queued jobs to completion with the real arq worker, in this process."""
        pool = await create_pool(RedisSettings.from_dsn(self.redis_url))
        worker = Worker(
            functions=list(WorkerSettings.functions),
            redis_pool=pool,
            burst=True,
            poll_delay=0.01,
            handle_signals=False,
            ctx={"container": self.container},
            keep_result=0,
        )
        try:
            await worker.main()
        finally:
            await worker.close()

    async def tenant(
        self, *, scopes: list[Scope] | None = None, budget: Decimal | None = None
    ) -> "Tenant":
        sessionmaker = self.container.sessionmaker
        tenant_id = await auth.create_tenant(sessionmaker, "Test tenant", monthly_budget_usd=budget)
        key = await auth.issue_api_key(sessionmaker, tenant_id, "test", scopes or list(Scope))
        return Tenant(tenant_id, key.plaintext)


@dataclass(frozen=True)
class Tenant:
    id: uuid.UUID
    api_key: str

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"}


@pytest.fixture
def embedder() -> Embedder:
    return HashingEmbedder()


@pytest.fixture
async def harness(settings: Settings, redis_url: str, embedder: Embedder) -> AsyncIterator[Harness]:
    chat = ScriptedChatModel(provider="openai", model="gpt-5.4-mini")
    gemini = ScriptedChatModel(provider="gemini", model="gemini-3.5-flash")
    receiver = WebhookReceiver()
    webhook_http = httpx.AsyncClient(transport=httpx.MockTransport(receiver))
    app = create_app(
        settings,
        Overrides(
            chat_models={"openai": chat, "gemini": gemini},
            embedder=embedder,
            webhook_http=webhook_http,
        ),
    )
    async with (
        LifespanManager(app) as manager,
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=manager.app), base_url="http://testserver"
        ) as client,
    ):
        yield Harness(client, manager.app, app.state.container, chat, gemini, receiver, redis_url)
    await webhook_http.aclose()
