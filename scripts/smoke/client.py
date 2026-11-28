"""How the smoke test talks to a deployment: HTTP, SSE, webhooks and the admin CLI."""

import base64
import hmac
import json
import shutil
import socket
import subprocess
import threading
import time
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx


class SmokeError(Exception):
    """A check that cannot go on; the message says what was expected."""


class Api:
    """A client for one API key. Waits out rate limits unless told not to."""

    def __init__(self, base_url: str, key: str | None = None) -> None:
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        self._client = httpx.Client(base_url=base_url, headers=headers, timeout=180)

    def call(
        self, method: str, path: str, *, wait_on_limit: bool = True, **kwargs: Any
    ) -> httpx.Response:
        response = self._client.request(method, path, **kwargs)
        for _ in range(6):
            if not (wait_on_limit and problem_code(response) == "rate_limited"):
                break
            time.sleep(min(float(response.headers.get("Retry-After", "1")), 10.0))
            response = self._client.request(method, path, **kwargs)
        return response

    def stream(self, path: str, body: Mapping[str, Any]) -> Iterator[tuple[str, Any]]:
        with self._client.stream("POST", path, json=body) as response:
            if response.status_code != 200:
                response.read()
                raise SmokeError(f"{path}: HTTP {response.status_code} {describe(response)}")
            yield from sse_events(response.iter_lines())


@dataclass(frozen=True)
class Delivery:
    headers: dict[str, str]
    body: bytes


class WebhookInbox:
    """Receives webhooks on a random port of this container."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._deliveries: list[Delivery] = []
        inbox = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                inbox.add(Delivery({k.lower(): v for k, v in self.headers.items()}, body))
                self.send_response(204)
                self.end_headers()

            def log_message(self, format: str, *args: object) -> None:
                pass

        # All interfaces: the worker delivers to this container over the Compose network.
        self._server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)  # noqa: S104
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def url(self, host: str | None) -> str:
        address = host or socket.gethostbyname(socket.gethostname())
        return f"http://{address}:{self._server.server_port}/hook"

    def add(self, delivery: Delivery) -> None:
        with self._lock:
            self._deliveries.append(delivery)

    def deliveries(self) -> list[Delivery]:
        with self._lock:
            return list(self._deliveries)

    def close(self) -> None:
        self._server.shutdown()


def admin(*arguments: str) -> str:
    """Run the admin CLI the way an operator would; returns what it printed."""
    executable = shutil.which("contract-analyzer")
    if executable is None:
        raise SmokeError("the contract-analyzer command is not on PATH")
    result = subprocess.run(
        [executable, *arguments], capture_output=True, text=True, timeout=120, check=False
    )
    if result.returncode != 0:
        raise SmokeError(f"contract-analyzer {arguments[0]}: {result.stderr.strip()[-400:]}")
    return result.stdout.strip()


def problem_code(response: httpx.Response) -> str | None:
    if not response.headers.get("content-type", "").startswith("application/problem+json"):
        return None
    code = response.json().get("code")
    return str(code) if code is not None else None


def describe(response: httpx.Response) -> str:
    if response.headers.get("content-type", "").startswith("application/problem+json"):
        body = response.json()
        return f"{body.get('code')}: {body.get('detail')}"
    return response.text[:200]


def expect(response: httpx.Response, status: int, action: str) -> Any:
    if response.status_code != status:
        got = f"{response.status_code} {describe(response)}"
        raise SmokeError(f"{action}: expected HTTP {status}, got {got}")
    return response.json() if response.content else None


def sse_events(lines: Iterable[str]) -> Iterator[tuple[str, Any]]:
    """Server-sent events as (event name, decoded JSON data)."""
    event = "message"
    data: list[str] = []
    for line in lines:
        if line.startswith("event:"):
            event = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data.append(line.removeprefix("data:").removeprefix(" "))
        elif not line and data:
            yield event, json.loads("\n".join(data))
            event, data = "message", []
    if data:
        yield event, json.loads("\n".join(data))


def signature_valid(secret: str, headers: Mapping[str, str], body: bytes) -> bool:
    """Standard Webhooks verification, written independently of the service's signer."""
    key = base64.b64decode(secret.removeprefix("whsec_"))
    signed = f"{headers['webhook-id']}.{headers['webhook-timestamp']}.".encode() + body
    expected = "v1," + base64.b64encode(hmac.digest(key, signed, "sha256")).decode()
    signatures = headers["webhook-signature"].split()
    return any(hmac.compare_digest(expected, signature) for signature in signatures)
