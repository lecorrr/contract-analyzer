import asyncio
from collections.abc import Awaitable

from fastapi import APIRouter, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from contract_analyzer.api.dependencies import ContainerDep
from contract_analyzer.container import Container

router = APIRouter(tags=["operations"])

_CHECK_TIMEOUT_S = 2.0


@router.get("/health/live")
async def live() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/health/ready")
async def ready(container: ContainerDep) -> JSONResponse:
    """Ready when PostgreSQL, Redis and Qdrant all answer within two seconds each."""
    checks = {
        "database": await _check(_database(container)),
        "redis": await _check(container.redis.ping()),
        "qdrant": await _check(container.index.is_ready()),
    }
    healthy = all(result == "ok" for result in checks.values())
    return JSONResponse(
        {"status": "ok" if healthy else "unavailable", "checks": checks}, 200 if healthy else 503
    )


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def _database(container: Container) -> bool:
    async with container.engine.connect() as connection:
        await connection.execute(text("SELECT 1"))
    return True


async def _check(probe: Awaitable[object]) -> str:
    try:
        async with asyncio.timeout(_CHECK_TIMEOUT_S):
            result = await probe
    except TimeoutError:
        return "timeout"
    except Exception as e:  # noqa: BLE001 (a readiness probe reports every failure as not ready)
        return f"error: {type(e).__name__}"
    return "ok" if result is not False else "error"
