import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from typing import Any

from arq import Retry, cron, func
from arq.connections import RedisSettings
from arq.cron import CronJob
from arq.typing import StartupShutdown, WorkerCoroutine
from arq.worker import Function, run_worker
from prometheus_client import start_http_server

from contract_analyzer import __version__
from contract_analyzer.container import build_container
from contract_analyzer.core.errors import ContractAnalyzerError, ProviderError
from contract_analyzer.metrics import JOB_SECONDS
from contract_analyzer.services.jobs import DELIVER_WEBHOOK, EXTRACT_CONTRACT, PROCESS_CONTRACT
from contract_analyzer.services.processing import ContractProcessor
from contract_analyzer.settings import JOB_TIMEOUT_S, Settings

logger = logging.getLogger(__name__)

type Context = dict[str, Any]

_MAX_TRIES = 4
_RETRY_BASE_S = 30


async def startup(ctx: Context) -> None:
    settings: Settings = ctx.get("settings") or Settings()
    stack = AsyncExitStack()
    ctx["container"] = await stack.enter_async_context(build_container(settings))
    ctx["stack"] = stack
    if settings.worker_metrics_port:
        start_http_server(settings.worker_metrics_port)
    logger.info("contract-analyzer %s worker started", __version__)


async def shutdown(ctx: Context) -> None:
    stack: AsyncExitStack = ctx["stack"]
    await stack.aclose()


async def process_contract(
    ctx: Context, tenant_id: str, contract_id: str, extraction_id: str
) -> None:
    processor: ContractProcessor = ctx["container"].processor
    await _contract_job(
        ctx, PROCESS_CONTRACT, processor.process, (tenant_id, contract_id, extraction_id)
    )


async def extract_contract(
    ctx: Context, tenant_id: str, contract_id: str, extraction_id: str
) -> None:
    processor: ContractProcessor = ctx["container"].processor
    await _contract_job(
        ctx, EXTRACT_CONTRACT, processor.extract, (tenant_id, contract_id, extraction_id)
    )


async def deliver_webhook(ctx: Context, tenant_id: str, delivery_id: str) -> None:
    await ctx["container"].webhook_sender.deliver(uuid.UUID(tenant_id), uuid.UUID(delivery_id))


async def dispatch_webhooks(ctx: Context) -> int:
    sent: int = await ctx["container"].webhook_sender.dispatch_due()
    return sent


async def _contract_job(
    ctx: Context,
    job: str,
    run: Callable[[uuid.UUID, uuid.UUID, uuid.UUID], Awaitable[None]],
    raw_ids: tuple[str, str, str],
) -> None:
    """Run a contract job; transient provider errors retry with backoff, others fail the run."""
    processor: ContractProcessor = ctx["container"].processor
    limit_s: float = ctx["container"].settings.worker_job_deadline_s
    tenant_id, contract_id, extraction_id = (uuid.UUID(value) for value in raw_ids)
    ids = (tenant_id, contract_id, extraction_id)
    log_fields = {"job": job, "tenant_id": raw_ids[0], "contract_id": raw_ids[1]}
    started = time.perf_counter()
    outcome = "error"
    deadline = asyncio.timeout(limit_s)
    try:
        if ctx["job_try"] > _MAX_TRIES:
            # Every earlier try was cut short before it could record an outcome, by a crash or
            # a restart; this one only records the failure.
            outcome = "failed"
            await processor.fail(*ids, f"the job stopped {_MAX_TRIES} times before finishing")
            return
        async with deadline:
            await run(*ids)
        outcome = "ok"
    except TimeoutError:
        outcome = "failed"
        if deadline.expired():
            reason = f"the job did not finish within {limit_s:g} s"
        else:
            logger.exception("%s crashed", job, extra=log_fields)
            reason = "internal error"
        await processor.fail(*ids, reason)
    except ProviderError as e:
        if e.transient and ctx["job_try"] < _MAX_TRIES:
            outcome = "retry"
            logger.warning("%s will retry: %s", job, e, extra=log_fields)
            raise Retry(defer=_RETRY_BASE_S * ctx["job_try"]) from e
        outcome = "failed"
        await processor.fail(*ids, str(e))
    except ContractAnalyzerError as e:
        outcome = "failed"
        await processor.fail(*ids, str(e))
    except Exception:
        logger.exception("%s crashed", job, extra=log_fields)
        await processor.fail(*ids, "internal error")
    finally:
        JOB_SECONDS.labels(job, outcome).observe(time.perf_counter() - started)


class WorkerSettings:
    functions: Sequence[WorkerCoroutine | Function] = (
        # One try more than the retries, so a job cut short on every try still gets to
        # record its failure instead of arq dropping it.
        func(
            process_contract,
            name=PROCESS_CONTRACT,
            max_tries=_MAX_TRIES + 1,
            timeout=JOB_TIMEOUT_S,
        ),
        func(
            extract_contract,
            name=EXTRACT_CONTRACT,
            max_tries=_MAX_TRIES + 1,
            timeout=JOB_TIMEOUT_S,
        ),
        func(deliver_webhook, name=DELIVER_WEBHOOK, max_tries=1, timeout=60),
    )
    cron_jobs: Sequence[CronJob] | None = (
        cron(dispatch_webhooks, second={0, 30}, run_at_startup=True, timeout=120),
    )
    on_startup: StartupShutdown | None = startup
    on_shutdown: StartupShutdown | None = shutdown
    keep_result: float = 3600


def run(settings: Settings) -> None:
    run_worker(
        WorkerSettings,
        redis_settings=RedisSettings.from_dsn(settings.redis_url),
        max_jobs=settings.worker_max_jobs,
        ctx={"settings": settings},
    )
