import asyncio
import uuid
from types import SimpleNamespace
from typing import Any

from arq.worker import Function

from contract_analyzer import worker
from contract_analyzer.services.jobs import EXTRACT_CONTRACT, PROCESS_CONTRACT
from contract_analyzer.settings import JOB_TIMEOUT_S

IDS = (str(uuid.uuid4()), str(uuid.uuid4()), str(uuid.uuid4()))


class RecordingProcessor:
    def __init__(self) -> None:
        self.failures: list[str] = []

    async def fail(
        self, tenant_id: uuid.UUID, contract_id: uuid.UUID, extraction_id: uuid.UUID, reason: str
    ) -> None:
        self.failures.append(reason)


def context(processor: RecordingProcessor, *, job_try: int = 1, deadline_s: float = 5) -> Any:
    settings = SimpleNamespace(worker_job_deadline_s=deadline_s)
    return {
        "container": SimpleNamespace(processor=processor, settings=settings),
        "job_try": job_try,
    }


async def test_a_job_past_its_deadline_is_recorded_as_failed() -> None:
    processor = RecordingProcessor()

    async def hangs(*_ids: uuid.UUID) -> None:
        await asyncio.sleep(60)

    await worker._contract_job(context(processor, deadline_s=0.05), PROCESS_CONTRACT, hangs, IDS)

    assert processor.failures == ["the job did not finish within 0.05 s"]


async def test_a_timeout_raised_inside_the_job_is_an_internal_error() -> None:
    processor = RecordingProcessor()

    async def times_out(*_ids: uuid.UUID) -> None:
        raise TimeoutError

    await worker._contract_job(context(processor), PROCESS_CONTRACT, times_out, IDS)

    assert processor.failures == ["internal error"]


async def test_the_try_after_the_last_retry_only_records_the_failure() -> None:
    processor = RecordingProcessor()
    runs: list[tuple[uuid.UUID, ...]] = []

    async def run(*ids: uuid.UUID) -> None:
        runs.append(ids)

    job_try = worker._MAX_TRIES + 1
    await worker._contract_job(context(processor, job_try=job_try), PROCESS_CONTRACT, run, IDS)

    assert runs == []
    assert processor.failures == [f"the job stopped {worker._MAX_TRIES} times before finishing"]


def test_arq_runs_contract_jobs_once_more_than_the_retries_and_stops_them_later() -> None:
    contract_jobs = [
        function
        for function in worker.WorkerSettings.functions
        if isinstance(function, Function) and function.name in (PROCESS_CONTRACT, EXTRACT_CONTRACT)
    ]

    assert len(contract_jobs) == 2
    for function in contract_jobs:
        assert function.max_tries == worker._MAX_TRIES + 1
        assert function.timeout_s == JOB_TIMEOUT_S
