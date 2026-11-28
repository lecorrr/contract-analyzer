import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from contract_analyzer import __version__
from contract_analyzer.api.middleware import RequestContextMiddleware
from contract_analyzer.api.problems import register_problem_handlers
from contract_analyzer.api.routes import contracts, health, questions, search, usage, webhooks
from contract_analyzer.container import Overrides, build_container
from contract_analyzer.settings import Settings

logger = logging.getLogger(__name__)

DESCRIPTION = """Extracts key terms from contracts, checks every value against a quote from
the contract text, and answers questions with cited sources.

Authenticate with `Authorization: Bearer <API key>`. Errors are RFC 9457 problem details."""


def create_app(settings: Settings | None = None, overrides: Overrides | None = None) -> FastAPI:
    """Build the API. Settings are read when the app starts, not when this module is imported."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or Settings()
        async with build_container(resolved, overrides) as container:
            app.state.container = container
            logger.info(
                "contract-analyzer %s API started (provider %s, model %s)",
                __version__,
                resolved.llm_provider,
                container.questions.model,
            )
            yield

    app = FastAPI(
        title="Contract Analyzer",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        redoc_url=None,
    )
    app.add_middleware(RequestContextMiddleware)
    register_problem_handlers(app)
    app.include_router(health.router)
    for module in (contracts, search, questions, webhooks, usage):
        app.include_router(module.router, prefix="/v1")
    return app
