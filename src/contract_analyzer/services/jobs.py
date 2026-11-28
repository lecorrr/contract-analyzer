from typing import Protocol

PROCESS_CONTRACT = "process_contract"
EXTRACT_CONTRACT = "extract_contract"
DELIVER_WEBHOOK = "deliver_webhook"


class JobQueue(Protocol):
    async def enqueue(self, function: str, *args: str, job_id: str) -> None:
        """Queue a job once per job_id; raise ServiceUnavailableError when the queue is down."""
        ...
