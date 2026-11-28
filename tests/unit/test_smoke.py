from typing import Any

import pytest

from contract_analyzer.services.documents import DOCX, PDF, parse_document
from scripts.smoke.checks import Uploaded, differences, evidence_problems
from scripts.smoke.client import signature_valid, sse_events
from scripts.smoke.samples import SAMPLES, docx_document, pdf_document

SUPPLY = SAMPLES[0]


def as_text(normalised: str) -> str:
    return "".join(character for character in normalised.casefold() if character.isalnum())


@pytest.mark.parametrize(("build", "content_type"), [(pdf_document, PDF), (docx_document, DOCX)])
def test_generated_files_read_back_as_the_sample_text(build: Any, content_type: str) -> None:
    sample = next(item for item in SAMPLES if item.filename.endswith(".pdf"))

    parsed = parse_document(build(sample.text), "sample")

    assert parsed.content_type == content_type
    assert as_text(parsed.text) == as_text(sample.text)


def test_the_long_sample_is_long_enough_to_need_excerpts() -> None:
    long_sample = next(item for item in SAMPLES if item.needs_excerpts)

    assert len(long_sample.text) / 3.5 > 24_000


def test_webhook_signatures_follow_the_standard_webhooks_test_vector() -> None:
    headers = {
        "webhook-id": "msg_p5jXN8AQM9LWM0D4loKWxJek",
        "webhook-timestamp": "1614265330",
        "webhook-signature": "v1,bogus v1,g0hM9SsE+OTPJTGt/tmIKtSyZlE3uFJELVlNIOLJ1OE=",
    }
    secret = "whsec_MfKQ9r8GKYqrTwjUPD8ILPZIo2LaLaSw"

    assert signature_valid(secret, headers, b'{"test": 2432232314}')
    assert not signature_valid(secret, headers, b'{"test": 2432232315}')


def test_server_sent_events_are_split_into_names_and_json() -> None:
    lines = [": keep-alive", "", "event: tool", 'data: {"name": "search_clauses"}', ""]
    lines += ["event: delta", 'data: {"text": "Hello"}', "", "event: done", 'data: {"answer": 1}']

    events = list(sse_events(lines))

    assert events == [
        ("tool", {"name": "search_clauses"}),
        ("delta", {"text": "Hello"}),
        ("done", {"answer": 1}),
    ]


def finding(status: str, value: object = None, evidence: dict[str, Any] | None = None) -> Any:
    return {"status": status, "value": value, "evidence": evidence}


def supply_terms(**overrides: Any) -> dict[str, Any]:
    """Terms exactly as the supply sample says, in the API's response shape."""
    parties = [{"name": name, "role": None, "evidence": None} for name in SUPPLY.parties]
    fields = {
        name: finding("absent") if wanted is None or wanted is False else finding("found", wanted)
        for name, wanted in SUPPLY.expected.items()
    }
    return {"parties": parties, **fields} | overrides


def test_terms_that_match_the_sample_have_no_differences() -> None:
    assert differences(SUPPLY, supply_terms()) == []


def test_each_disagreement_with_the_sample_is_named() -> None:
    terms = supply_terms(
        renewal_notice_days=finding("found", 90),
        exclusivity=finding("found", True),
        governing_law=finding("unverified"),
        parties=[{"name": "Kestrel Components Inc.", "role": None, "evidence": None}],
    )

    assert differences(SUPPLY, terms) == [
        "parties: missing Larkspur Retail",
        "governing_law: expected 'New York', got unverified None",
        "renewal_notice_days: expected 60, got found 90",
        "exclusivity: expected False, got found True",
    ]


def test_evidence_offsets_that_miss_their_quote_are_reported() -> None:
    quote = "This Agreement is governed by the laws of the State of New York."
    start = SUPPLY.text.index(quote)
    good = {"text": quote, "start": start, "end": start + len(quote)}
    shifted = good | {"start": start + 1, "end": start + 1 + len(quote)}
    invented = {"text": "governed by the laws of Mars", "start": 0, "end": 10}

    def problems(evidence: dict[str, Any]) -> list[str]:
        terms = supply_terms(governing_law=finding("found", "New York", evidence))
        return evidence_problems(Uploaded(SUPPLY, "id", {"terms": terms}))

    assert problems(good) == []
    assert problems(shifted) == ["governing_law: offsets do not point at the quote"]
    assert problems(invented) == ["governing_law: quote not in the document"]
