"""End-to-end check of a running deployment, through its public interfaces only.

    make smoke                     # or: python -m smoke --help

Runs inside the Compose network. It creates its own tenants and API keys with the admin CLI,
uploads sample contracts in every supported format (one long enough to need excerpts), and
checks extraction and evidence, search, questions (plain and streamed), every configured
model provider, corrections, signed webhooks, the MCP server, tenant isolation, scopes, rate
limits, budgets, usage, metrics, deletion and key revocation.

A model answer that differs from what a sample contract says is a warning, not a failure: it
measures the model, not the service. The exit status is 1 if any check failed.
"""

import argparse
import asyncio
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from importlib.metadata import version
from pathlib import Path
from typing import Any, TextIO

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from .client import (
    Api,
    SmokeError,
    WebhookInbox,
    admin,
    describe,
    expect,
    problem_code,
    signature_valid,
)
from .samples import SAMPLES, Sample

PROVIDERS = ("openai", "anthropic", "gemini")
QUESTION = "Which of these contracts renew automatically, and how much notice stops a renewal?"
STREAM_QUESTION = "Which contract is governed by the laws of England and Wales, and who signed it?"
MCP_QUESTION = "Who are the parties to the supply agreement?"
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


class Outcome(StrEnum):
    PASS = "PASS"  # noqa: S105 - an outcome, not a password
    WARN = "WARN"
    FAIL = "FAIL"
    SKIP = "SKIP"


class Skipped(Exception):
    """A check that does not apply to this deployment or lost its precondition."""


@dataclass
class Uploaded:
    sample: Sample
    id: str
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class Run:
    api_url: str
    worker_metrics_url: str
    timeout_s: float
    webhook_host: str | None
    results: list[tuple[Outcome, str, str]] = field(default_factory=list)
    tenant: str = ""
    keys: dict[str, str] = field(default_factory=dict)
    uploaded: list[Uploaded] = field(default_factory=list)
    finished_extractions: int = 0
    inbox: WebhookInbox | None = None
    webhook_secret: str = ""
    webhook_id: str = ""
    _clients: dict[str | None, Api] = field(default_factory=dict, init=False, repr=False)

    def record(self, outcome: Outcome, check: str, detail: str) -> None:
        self.results.append((outcome, check, detail))
        print(f"{outcome:<5} {check:<11} {detail}", flush=True)

    def ok(self, check: str, detail: str) -> None:
        self.record(Outcome.PASS, check, detail)

    def warn(self, check: str, detail: str) -> None:
        self.record(Outcome.WARN, check, detail)

    def fail(self, check: str, detail: str) -> None:
        self.record(Outcome.FAIL, check, detail)

    def api(self, key_name: str | None = "main") -> Api:
        if key_name not in self._clients:
            key = self.keys[key_name] if key_name else None
            self._clients[key_name] = Api(self.api_url, key)
        return self._clients[key_name]

    def ready(self, suffix: str = "") -> Uploaded:
        for item in self.uploaded:
            if item.detail.get("status") == "ready" and item.sample.filename.endswith(suffix):
                return item
        raise Skipped(f"needs an extracted {suffix or 'contract'}, and none is ready")

    def failed(self) -> bool:
        return any(outcome is Outcome.FAIL for outcome, _, _ in self.results)

    def summary(self, elapsed_s: float) -> int:
        counts = Counter(outcome for outcome, _, _ in self.results)
        print(
            f"\n---- {counts[Outcome.PASS]} passed, {counts[Outcome.WARN]} warnings, "
            f"{counts[Outcome.FAIL]} failed, {counts[Outcome.SKIP]} skipped in {elapsed_s:.0f} s"
        )
        for outcome, check, detail in self.results:
            if outcome is not Outcome.PASS:
                print(f"{outcome:<5} {check:<11} {detail}")
        return 1 if counts[Outcome.FAIL] else 0


def normalized(text: str) -> str:
    return "".join(character for character in text.casefold() if character.isalnum())


def differences(sample: Sample, terms: Mapping[str, Any]) -> list[str]:
    """Fields where the extraction disagrees with what the sample contract says."""
    names = [normalized(party["name"]) for party in terms["parties"]]
    missing = [
        party
        for party in sample.parties
        if not any(normalized(party) in name or name in normalized(party) for name in names if name)
    ]
    found = [f"parties: missing {', '.join(missing)}"] if missing else []
    for name, wanted in sample.expected.items():
        finding = terms[name]
        if not _agrees(wanted, finding):
            got = f"{finding['status']} {finding['value']!r}"
            found.append(f"{name}: expected {wanted!r}, got {got}")
    return found


def _agrees(wanted: object, finding: Mapping[str, Any]) -> bool:
    if wanted is None or wanted is False:
        return bool(finding["status"] == "absent")
    if finding["status"] != "found":
        return False
    if isinstance(wanted, str) and not _ISO_DATE.fullmatch(wanted):
        return wanted.casefold() in str(finding["value"]).casefold()
    return bool(finding["value"] == wanted)


def evidence_problems(item: Uploaded) -> list[str]:
    """Quotes that are not in the uploaded text, or whose offsets do not point at them."""
    terms = item.detail["terms"]
    source = normalized(item.sample.text)
    exact = item.sample.filename.endswith(".txt")
    quotes = [(f"party {party['name']}", party["evidence"]) for party in terms["parties"]]
    quotes += [(name, value["evidence"]) for name, value in terms.items() if name != "parties"]
    problems = []
    for name, evidence in quotes:
        if evidence is None:
            continue
        if normalized(evidence["text"]) not in source:
            problems.append(f"{name}: quote not in the document")
        elif exact and item.sample.text[evidence["start"] : evidence["end"]] != evidence["text"]:
            problems.append(f"{name}: offsets do not point at the quote")
    return problems


def one_line(text: str, limit: int = 140) -> str:
    flat = " ".join(text.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def extraction_summary(extraction: Mapping[str, Any]) -> str:
    latency_s = (extraction["latency_ms"] or 0) / 1000
    tokens = f"{extraction['input_tokens']} in / {extraction['output_tokens']} out tokens"
    model = f"{extraction['provider']}/{extraction['model']}"
    return (
        f"{model}, {extraction['strategy']}, {tokens}, {latency_s:.1f} s, ${extraction['cost_usd']}"
    )


def create_accounts(run: Run) -> None:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run.tenant = admin("create-tenant", f"smoke {stamp}", "--monthly-budget", "5")
    run.keys["main"] = admin("create-key", run.tenant, "--name", "smoke")
    for name in ("read", "limit"):
        scoped = ("create-key", run.tenant, "--name", name, "--scope", "contracts:read")
        run.keys[name] = admin(*scoped)
    other = admin("create-tenant", f"smoke {stamp} other")
    run.keys["other"] = admin("create-key", other, "--name", "smoke")
    broke = admin("create-tenant", f"smoke {stamp} no budget", "--monthly-budget", "0")
    run.keys["broke"] = admin("create-key", broke, "--name", "smoke")
    run.ok("admin cli", f"3 tenants and 5 keys created; main tenant {run.tenant}")


def check_health(run: Run) -> None:
    api = run.api(None)
    expect(api.call("GET", "/health/live"), 200, "liveness")
    ready = expect(api.call("GET", "/health/ready"), 200, "readiness")
    checks = ", ".join(f"{name} {state}" for name, state in ready["checks"].items())
    run.ok("health", f"live and ready: {checks}")


def check_access(run: Run) -> None:
    read, unknown = run.api("read"), Api(run.api_url, "ca_000000000000_" + "x" * 43)
    tiny = {"file": ("scope.txt", b"A text that must not be stored.")}
    question = {"question": "Anything?"}
    cases = {
        "no key": (run.api(None).call("GET", "/v1/contracts"), 401),
        "unknown key": (unknown.call("GET", "/v1/contracts"), 401),
        "read-only upload": (read.call("POST", "/v1/contracts", files=tiny), 403),
        "read-only question": (read.call("POST", "/v1/questions", json=question), 403),
        "read-only list": (read.call("GET", "/v1/contracts"), 200),
    }
    wrong = [
        f"{case} {response.status_code} (want {want})"
        for case, (response, want) in cases.items()
        if response.status_code != want
    ]
    if wrong:
        run.fail("auth", "; ".join(wrong))
    else:
        run.ok("auth", "401 without a valid key, 403 outside the key's scopes, 200 within")


def register_webhook(run: Run) -> None:
    inbox = WebhookInbox()
    url = inbox.url(run.webhook_host)
    body = {"url": url, "events": ["extraction.succeeded", "extraction.failed"]}
    response = run.api().call("POST", "/v1/webhooks", json=body)
    if response.status_code == 422:
        inbox.close()
        hint = "set WEBHOOK_ALLOW_PRIVATE_URLS=true in .env to test webhooks locally"
        raise Skipped(f"refused {url} ({describe(response)}); {hint}")
    created = expect(response, 201, "creating a webhook")
    run.inbox, run.webhook_secret, run.webhook_id = inbox, created["secret"], created["id"]
    run.ok("webhooks", f"endpoint {url} registered; deliveries are checked later")


def check_budget(run: Run) -> None:
    sample = SAMPLES[0]
    files = {"file": (sample.filename, sample.content())}
    response = run.api("broke").call("POST", "/v1/contracts", files=files)
    if response.status_code == 429 and problem_code(response) == "budget_exceeded":
        retry = response.headers.get("Retry-After")
        run.ok("budget", f"a $0 budget gets 429 budget_exceeded, Retry-After {retry} s")
    else:
        run.fail(
            "budget", f"want 429 budget_exceeded, got {response.status_code} {describe(response)}"
        )


def upload_samples(run: Run) -> None:
    api = run.api()
    for sample in SAMPLES:
        files = {"file": (sample.filename, sample.content())}
        created = expect(api.call("POST", "/v1/contracts", files=files), 201, sample.filename)
        run.uploaded.append(Uploaded(sample, created["id"]))
    sizes = ", ".join(f"{sample.filename} ({len(sample.text):,} chars)" for sample in SAMPLES)
    run.ok("upload", f"201 for {sizes}")
    again = api.call("POST", "/v1/contracts", files={"file": ("copy.txt", SAMPLES[0].content())})
    junk = api.call("POST", "/v1/contracts", files={"file": ("photo.bin", bytes(range(256)) * 8)})
    same = again.status_code == 200 and again.json()["id"] == run.uploaded[0].id
    if same and junk.status_code == 422:
        run.ok(
            "upload", "the same file again returns the first contract (200); binary junk gets 422"
        )
    else:
        run.fail("upload", f"duplicate gave {again.status_code}, binary junk {junk.status_code}")


def wait_for_processing(run: Run) -> None:
    if not run.uploaded:
        raise Skipped("nothing was uploaded")
    api, started = run.api(), time.monotonic()
    pending = {item.id for item in run.uploaded}
    while pending and time.monotonic() - started < run.timeout_s:
        time.sleep(3)
        page = expect(api.call("GET", "/v1/contracts", params={"limit": 50}), 200, "listing")
        pending -= {item["id"] for item in page["items"] if item["status"] != "processing"}
    for item in run.uploaded:
        item.detail = expect(api.call("GET", f"/v1/contracts/{item.id}"), 200, "reading")
    run.finished_extractions += len(run.uploaded) - len(pending)
    elapsed = time.monotonic() - started
    if pending:
        late = ", ".join(item.sample.filename for item in run.uploaded if item.id in pending)
        run.fail("processing", f"still processing after {elapsed:.0f} s: {late}")
    else:
        done = f"{len(run.uploaded)} contracts parsed, indexed and extracted in {elapsed:.0f} s"
        run.ok("processing", done)


def check_extractions(run: Run) -> None:
    for item in run.uploaded:
        name, detail = item.sample.filename, item.detail
        runs = detail.get("extractions") or [{}]
        if detail.get("status") != "ready" or not detail.get("terms"):
            error = detail.get("error") or runs[0].get("error")
            run.fail("extraction", f"{name}: {detail.get('status')}: {error}")
            continue
        run.ok("extraction", f"{name}: {extraction_summary(runs[0])}")
        if item.sample.needs_excerpts and runs[0]["strategy"] != "excerpts":
            run.warn(
                "extraction", f"{name} was sent whole; EXTRACTION_MAX_INPUT_TOKENS is above it"
            )
        report_values(run, name, item.sample, detail["terms"])
        problems = evidence_problems(item)
        if problems:
            run.fail("evidence", f"{name}: " + "; ".join(problems))
        else:
            exact = " at their exact offsets" if name.endswith(".txt") else ""
            run.ok("evidence", f"{name}: every quote is in the document{exact}")
        if runs[0]["unverified_fields"]:
            run.warn("grounding", f"{name}: unverified {', '.join(runs[0]['unverified_fields'])}")


def report_values(run: Run, name: str, sample: Sample, terms: Mapping[str, Any]) -> None:
    wrong = differences(sample, terms)
    checked = len(sample.expected) + 1
    agreed = f"{checked - len(wrong)}/{checked} checked fields as the contract says"
    if wrong:
        run.warn("values", f"{name}: {agreed}; " + "; ".join(wrong))
    else:
        run.ok("values", f"{name}: {agreed}")


def check_listing(run: Run) -> None:
    api = run.api()
    first = expect(api.call("GET", "/v1/contracts", params={"limit": 2}), 200, "first page")
    if not first["next_cursor"]:
        raise SmokeError("a page of 2 has no next_cursor")
    params = {"limit": 2, "cursor": first["next_cursor"]}
    second = expect(api.call("GET", "/v1/contracts", params=params), 200, "second page")
    overlap = {item["id"] for item in first["items"]} & {item["id"] for item in second["items"]}
    contract = run.ready()
    history = expect(api.call("GET", f"/v1/contracts/{contract.id}/extractions"), 200, "history")
    if overlap or not second["items"]:
        run.fail("listing", f"cursor pages overlap or the second is empty: {overlap}")
    else:
        run.ok("listing", f"cursor pagination works; history lists {len(history)} run(s) with cost")


def check_search(run: Run) -> None:
    api, long_contract = run.api(), run.ready("distribution-agreement.txt")
    hits = expect(
        api.call("POST", "/v1/search", json={"query": "which law governs"}), 200, "search"
    )
    scoped_body = {
        "query": "notice before the end of the term to stop the renewal",
        "contract_ids": [long_contract.id],
        "limit": 3,
    }
    scoped = expect(api.call("POST", "/v1/search", json=scoped_body), 200, "filtered search")
    if not hits:
        raise SmokeError("search returned no passages")
    if any(hit["contract_id"] != long_contract.id for hit in scoped):
        raise SmokeError("a search filtered to one contract returned another contract's text")
    top = hits[0]
    run.ok(
        "search", f"{len(hits)} passages; top {top['contract_title']}: {one_line(top['text'], 60)}"
    )
    if not any("one hundred twenty" in hit["text"] for hit in scoped):
        run.warn("search", "the long contract's renewal clause is not in its top 3 passages")


def check_question(run: Run) -> None:
    run.ready()
    started = time.monotonic()
    response = run.api().call("POST", "/v1/questions", json={"question": QUESTION})
    answer = expect(response, 200, "asking a question")
    elapsed = time.monotonic() - started
    facts = f"{len(answer['citations'])} citations, {answer['steps']} steps, {elapsed:.1f} s"
    detail = f"{facts}, ${answer['cost_usd']}: {one_line(answer['answer'])}"
    if answer["citations"] and answer["grounded"] and not answer["unknown_citations"]:
        run.ok("question", detail)
    else:
        run.warn("question", f"not fully grounded {answer['unknown_citations']}: {detail}")


def check_stream(run: Run) -> None:
    run.ready()
    events = list(run.api().stream("/v1/questions/stream", {"question": STREAM_QUESTION}))
    names = [event for event, _ in events]
    if "error" in names:
        raise SmokeError(f"the stream sent an error event: {events[names.index('error')][1]}")
    if names[-1:] != ["done"]:
        raise SmokeError(f"the stream ended without a done event: {dict(Counter(names))}")
    tools = ", ".join(data["name"] for event, data in events if event == "tool") or "none"
    answer = one_line(events[-1][1]["answer"], 90)
    run.ok("stream", f"SSE tools: {tools}; {names.count('delta')} text deltas; done: {answer}")


def check_providers(run: Run) -> None:
    supply = run.ready("supply-agreement.txt")
    default = supply.detail["extractions"][0]["provider"]
    run.ok("providers", f"{default} made the extractions above (LLM_PROVIDER)")
    for provider in PROVIDERS:
        if provider != default:
            extract_with(run, supply, provider)


def extract_with(run: Run, supply: Uploaded, provider: str) -> None:
    api, path = run.api(), f"/v1/contracts/{supply.id}/extractions"
    response = api.call("POST", path, json={"provider": provider})
    if response.status_code == 422:
        run.record(Outcome.SKIP, "providers", f"{provider}: no {provider.upper()}_API_KEY set")
        return
    queued = expect(response, 202, f"re-extracting with {provider}")
    finished = wait_for_extraction(run, supply.id, queued["id"])
    run.finished_extractions += 1
    if finished["status"] != "succeeded":
        run.fail("providers", f"{provider}: {finished['status']}: {finished['error']}")
        return
    terms = expect(api.call("GET", f"/v1/contracts/{supply.id}"), 200, "reading")["terms"]
    run.ok("providers", f"{provider}: {extraction_summary(finished)}")
    report_values(run, f"{supply.sample.filename} by {provider}", supply.sample, terms)


def wait_for_extraction(run: Run, contract_id: str, extraction_id: str) -> dict[str, Any]:
    started = time.monotonic()
    while time.monotonic() - started < run.timeout_s:
        time.sleep(3)
        response = run.api().call("GET", f"/v1/contracts/{contract_id}/extractions")
        runs = expect(response, 200, "extraction history")
        current = next(item for item in runs if item["id"] == extraction_id)
        if current["status"] in ("succeeded", "failed"):
            return dict(current)
    raise SmokeError(f"extraction {extraction_id} did not finish in {run.timeout_s:.0f} s")


def check_corrections(run: Run) -> None:
    supply = run.ready("supply-agreement.txt")
    body = {"field": "renewal_notice_days", "value": 60, "note": "checked by the smoke test"}
    path = f"/v1/contracts/{supply.id}/corrections"
    expect(run.api().call("POST", path, json=body), 201, "adding a correction")
    with tempfile.TemporaryDirectory() as directory:
        output = Path(directory) / "corrections.jsonl"
        admin("export-corrections", run.tenant, "--output", str(output))
        cases = [json.loads(line) for line in output.read_text().splitlines() if line.strip()]
    if any(case.get("field") == "renewal_notice_days" for case in cases):
        run.ok("corrections", f"saved; export-corrections wrote {len(cases)} evaluation case(s)")
    else:
        run.fail("corrections", f"the export does not contain the correction: {cases}")


def check_webhooks(run: Run) -> None:
    if run.inbox is None:
        raise Skipped("no webhook endpoint was registered")
    inbox, started = run.inbox, time.monotonic()
    while time.monotonic() - started < 30:
        if (
            len({d.headers.get("webhook-id") for d in inbox.deliveries()})
            >= run.finished_extractions
        ):
            break
        time.sleep(1)
    inbox.close()
    deliveries = inbox.deliveries()
    unique = {delivery.headers.get("webhook-id"): delivery for delivery in deliveries}
    forged = [d for d in deliveries if not signature_valid(run.webhook_secret, d.headers, d.body)]
    types = dict(Counter(json.loads(delivery.body)["type"] for delivery in unique.values()))
    path = f"/v1/webhooks/{run.webhook_id}/deliveries"
    statuses = dict(
        Counter(item["status"] for item in expect(run.api().call("GET", path), 200, "log"))
    )
    expected = run.finished_extractions
    if len(unique) < expected:
        run.fail("webhooks", f"{len(unique)} of {expected} events arrived; delivery log {statuses}")
    elif forged:
        run.fail("webhooks", f"{len(forged)} deliveries failed signature verification")
    else:
        run.ok("webhooks", f"{len(unique)} events {types}, every signature valid; log {statuses}")


def check_mcp(run: Run) -> None:
    run.ready()
    executable = shutil.which("contract-analyzer-mcp")
    if executable is None:
        raise SmokeError("the contract-analyzer-mcp command is not on PATH")
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "mcp-server.log"
        with log.open("w") as errors:
            try:
                session = mcp_session(executable, run.api_url, run.keys["main"], errors)
                tools, wrong = asyncio.run(session)
            except Exception as e:
                errors.flush()
                said = one_line(log.read_text()[-300:])
                raise SmokeError(f"MCP session failed: {e!r}; the server said: {said}") from e
    if tools != ["ask", "get_contract", "list_contracts", "search_contracts"] or wrong:
        run.fail("mcp", f"tools {tools}; unexpected results: {wrong}")
    else:
        run.ok(
            "mcp", "4 tools over stdio; list, search and ask work; an unknown id is a tool error"
        )


async def mcp_session(
    executable: str, api_url: str, key: str, errors: TextIO
) -> tuple[list[str], list[str]]:
    env = {"CONTRACT_ANALYZER_URL": api_url, "CONTRACT_ANALYZER_API_KEY": key}
    server = StdioServerParameters(command=executable, env=env)
    calls: dict[str, tuple[dict[str, Any], bool]] = {
        "list_contracts": ({}, False),
        "search_contracts": ({"query": "limitation of liability", "limit": 3}, False),
        "ask": ({"question": MCP_QUESTION}, False),
        "get_contract": ({"contract_id": "00000000-0000-7000-8000-000000000000"}, True),
    }
    wrong = []
    async with (
        stdio_client(server, errlog=errors) as (read, write),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        tools = sorted(tool.name for tool in (await session.list_tools()).tools)
        for name, (arguments, should_fail) in calls.items():
            result = await session.call_tool(name, arguments)
            if bool(result.is_error) != should_fail:
                wrong.append(f"{name} is_error={result.is_error}")
    return tools, wrong


def check_isolation(run: Run) -> None:
    ours = {item.id for item in run.uploaded}
    target, other = run.ready().id, run.api("other")
    question = {"question": "What is the governing law?", "contract_ids": [target]}
    cases = {
        "read": (other.call("GET", f"/v1/contracts/{target}"), 404),
        "re-extract": (other.call("POST", f"/v1/contracts/{target}/extractions", json={}), 404),
        "delete": (other.call("DELETE", f"/v1/contracts/{target}"), 404),
        "ask about it": (other.call("POST", "/v1/questions", json=question), 422),
    }
    listed = expect(other.call("GET", "/v1/contracts"), 200, "listing")["items"]
    search = {"query": "governing law"}
    hits = expect(other.call("POST", "/v1/search", json=search), 200, "search")
    seen = [item["id"] for item in listed] + [hit["contract_id"] for hit in hits]
    leaks = sorted(set(seen) & ours)
    wrong = [
        f"{case} {response.status_code} (want {want})"
        for case, (response, want) in cases.items()
        if response.status_code != want
    ]
    if wrong or leaks:
        run.fail("isolation", f"{'; '.join(wrong)}; leaked ids {leaks}")
    else:
        run.ok(
            "isolation", "another tenant gets 404 for our contract and sees none in lists or search"
        )


def check_rate_limit(run: Run) -> None:
    api = run.api("limit")
    for count in range(1000):
        response = api.call("GET", "/v1/contracts", params={"limit": 1}, wait_on_limit=False)
        if response.status_code == 429:
            retry, code = response.headers.get("Retry-After"), problem_code(response)
            detail = f"429 {code} after {count} requests in a burst, Retry-After {retry} s"
            outcome = Outcome.PASS if retry and code == "rate_limited" else Outcome.FAIL
            run.record(outcome, "rate limit", detail)
            return
        expect(response, 200, "listing contracts")
    run.fail("rate limit", "no 429 after 1000 requests in a burst")


def check_usage(run: Run) -> None:
    usage = expect(run.api().call("GET", "/v1/usage"), 200, "usage")
    missing = {"extraction", "embedding", "question"} - {line["kind"] for line in usage["lines"]}
    lines = "; ".join(
        f"{line['kind']} {line['model']} x{line['requests']} ${line['cost_usd']}"
        for line in usage["lines"]
    )
    detail = f"${usage['cost_usd']} of ${usage['budget_usd']} this month: {lines}"
    if missing:
        run.fail("usage", f"no {', '.join(sorted(missing))} usage recorded; {detail}")
    else:
        run.ok("usage", detail)


def check_metrics(run: Run) -> None:
    exposed = {
        "api": httpx.get(f"{run.api_url}/metrics", timeout=10).text,
        "worker": httpx.get(run.worker_metrics_url, timeout=10).text,
    }
    wanted = {
        "api": ("ca_http_request_duration_seconds", "ca_llm_tokens_total", "ca_llm_cost_usd_total"),
        "worker": ("ca_job_duration_seconds", "ca_extracted_fields_total", "ca_llm_tokens_total"),
    }
    missing = [
        f"{process} {name}"
        for process, names in wanted.items()
        for name in names
        if name not in exposed[process]
    ]
    if missing:
        run.fail("metrics", "missing " + ", ".join(missing))
    else:
        run.ok("metrics", "API and worker expose request, job, token, cost and field metrics")


def check_delete(run: Run) -> None:
    target, api = run.ready("license-agreement.pdf"), run.api()
    expect(api.call("DELETE", f"/v1/contracts/{target.id}"), 204, "deleting a contract")
    gone = api.call("GET", f"/v1/contracts/{target.id}").status_code
    body = {"query": "laws of England and Wales", "limit": 10}
    hits = expect(api.call("POST", "/v1/search", json=body), 200, "search after delete")
    left = [hit for hit in hits if hit["contract_id"] == target.id]
    if gone == 404 and not left:
        run.ok("delete", "a deleted contract answers 404 and is gone from search")
    else:
        run.fail("delete", f"after delete: GET {gone}, {len(left)} passages still in search")


def check_revoke(run: Run) -> None:
    prefix = run.keys["read"].split("_")[1]
    admin("revoke-key", prefix)
    status = Api(run.api_url, run.keys["read"]).call("GET", "/v1/contracts").status_code
    outcome = Outcome.PASS if status == 401 else Outcome.FAIL
    run.record(outcome, "revoke", f"revoke-key {prefix}; the key now gets {status}")


# Nothing else can work if these fail, so the run stops there.
PRECONDITIONS: tuple[tuple[str, Callable[[Run], None]], ...] = (
    ("health", check_health),
    ("admin cli", create_accounts),
)
STEPS: tuple[tuple[str, Callable[[Run], None]], ...] = (
    ("auth", check_access),
    ("webhooks", register_webhook),
    ("budget", check_budget),
    ("upload", upload_samples),
    ("processing", wait_for_processing),
    ("extraction", check_extractions),
    ("listing", check_listing),
    ("search", check_search),
    ("question", check_question),
    ("stream", check_stream),
    ("providers", check_providers),
    ("corrections", check_corrections),
    ("webhooks", check_webhooks),
    ("mcp", check_mcp),
    ("isolation", check_isolation),
    ("rate limit", check_rate_limit),
    ("usage", check_usage),
    ("metrics", check_metrics),
    ("delete", check_delete),
    ("revoke", check_revoke),
)


def run_step(run: Run, name: str, step: Callable[[Run], None]) -> None:
    try:
        step(run)
    except Skipped as e:
        run.record(Outcome.SKIP, name, str(e))
    except SmokeError as e:
        run.fail(name, str(e))
    except Exception as e:  # noqa: BLE001 - one broken step must not hide the results of the rest
        run.fail(name, f"{type(e).__name__}: {e}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    environ = os.environ.get
    parser.add_argument("--api-url", default=environ("SMOKE_API_URL", "http://api:8000"))
    parser.add_argument(
        "--worker-metrics-url",
        default=environ("SMOKE_WORKER_METRICS_URL", "http://worker:9101/metrics"),
    )
    parser.add_argument("--timeout", type=float, default=300, help="seconds per extraction")
    parser.add_argument(
        "--webhook-host",
        default=environ("SMOKE_WEBHOOK_HOST"),
        help="address the worker can reach this script on (default: this host's address)",
    )
    args = parser.parse_args(argv)
    run = Run(args.api_url.rstrip("/"), args.worker_metrics_url, args.timeout, args.webhook_host)
    print(f"contract-analyzer {version('contract-analyzer')} smoke test, API {run.api_url}")
    started = time.monotonic()
    for name, step in PRECONDITIONS:
        run_step(run, name, step)
        if run.failed():
            return run.summary(time.monotonic() - started)
    for name, step in STEPS:
        run_step(run, name, step)
    return run.summary(time.monotonic() - started)
