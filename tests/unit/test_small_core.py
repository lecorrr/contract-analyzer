import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contract_analyzer.core import webhook_signing
from contract_analyzer.core.budget import (
    EXCERPT_SEPARATOR,
    estimate_tokens,
    render_excerpts,
    select_excerpts,
)
from contract_analyzer.core.citations import check_citations
from contract_analyzer.core.corrections import validate_correction
from contract_analyzer.core.errors import InvalidInputError
from contract_analyzer.core.ids import new_id
from contract_analyzer.core.pagination import Cursor, decode_cursor, encode_cursor
from contract_analyzer.core.spans import Span, merge_spans
from contract_analyzer.core.sparse import encode_document, encode_query, terms
from contract_analyzer.core.usage import Usage
from contract_analyzer.llm.pricing import PRICES, cost_usd
from contract_analyzer.services.usage import month_start, next_month_start
from contract_analyzer.settings import ProviderSettings


def test_ids_are_version_7_and_ordered_by_time() -> None:
    first = new_id()
    later = new_id()

    assert first.version == 7
    assert first.variant == uuid.RFC_4122
    assert first.int >> 80 <= later.int >> 80


def test_spans_merge_when_they_overlap_or_touch() -> None:
    assert merge_spans([Span(10, 20), Span(0, 5), Span(5, 8), Span(15, 30)]) == [
        Span(0, 8),
        Span(10, 30),
    ]


@pytest.mark.parametrize(("start", "end"), [(-1, 5), (5, 5), (6, 5)])
def test_empty_or_negative_spans_are_refused(start: int, end: int) -> None:
    with pytest.raises(ValueError, match="invalid span"):
        Span(start, end)


def test_excerpts_follow_priority_until_the_budget_then_document_order() -> None:
    chosen = select_excerpts([Span(50, 90), Span(0, 30), Span(100, 200)], max_chars=80)

    assert chosen == [Span(0, 30), Span(50, 90)]
    text = "a" * 30 + "b" * 20 + "c" * 40
    assert render_excerpts(text, chosen) == "a" * 30 + EXCERPT_SEPARATOR + "c" * 40


def test_token_estimate_rounds_up() -> None:
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 2


def test_citations_are_collected_in_order_and_unknown_ids_flagged() -> None:
    check = check_citations("Yes [S2], see also [S1, S7] and again [S2].", {"S1", "S2"})

    assert check.cited == ("S2", "S1", "S7")
    assert check.unknown == ("S7",)
    assert not check.grounded


def test_an_answer_without_citations_is_not_grounded() -> None:
    assert not check_citations("The contracts say nothing about this.", {"S1"}).grounded


def test_sparse_terms_are_stemmed_and_stopwords_dropped() -> None:
    assert terms("The Supplier shall terminate the agreements") == [
        "supplier",
        "termin",
        "agreement",
    ]


def test_sparse_vectors_are_sorted_and_repeat_terms_weigh_more() -> None:
    vector = encode_document("termination termination notice")
    query = encode_query("notice of termination")

    assert list(vector.indices) == sorted(vector.indices)
    weights = dict(zip(vector.indices, vector.values, strict=True))
    termination, notice = (encode_query(word).indices[0] for word in ("termination", "notice"))
    assert weights[termination] > weights[notice]
    assert set(query.indices) == {termination, notice}
    assert set(query.values) == {1.0}


def test_webhook_signature_matches_the_standard_webhooks_example() -> None:
    # Test vector from the Standard Webhooks specification repository.
    secret = "whsec_MfKQ9r8GKYqrTwjUPD8ILPZIo2LaLaSw"
    body = b'{"test": 2432232314}'

    signature = webhook_signing.sign(secret, "msg_p5jXN8AQM9LWM0D4loKWxJek", 1614265330, body)

    assert signature == "v1,g0hM9SsE+OTPJTGt/tmIKtSyZlE3uFJELVlNIOLJ1OE="


@given(body=st.binary(max_size=200), message_id=st.text(min_size=1, max_size=40))
def test_webhook_signatures_verify_and_reject_tampering(body: bytes, message_id: str) -> None:
    secret = webhook_signing.generate_secret()
    signature = webhook_signing.sign(secret, message_id, 1_700_000_000, body)

    assert webhook_signing.verify(
        secret, message_id, 1_700_000_000, body, signature, now=1_700_000_100
    )
    assert not webhook_signing.verify(
        secret, message_id, 1_700_000_000, body + b"x", signature, now=1_700_000_100
    )
    assert not webhook_signing.verify(
        secret, message_id, 1_700_000_000, body, signature, now=1_700_000_400
    )


def test_cursor_round_trips() -> None:
    cursor = Cursor(datetime(2026, 11, 28, 12, 30, tzinfo=UTC), new_id())

    assert decode_cursor(encode_cursor(cursor)) == cursor


@pytest.mark.parametrize("value", ["", "not-base64!", "eyJ0IjogMX0", "W10"])
def test_malformed_cursors_are_refused(value: str) -> None:
    with pytest.raises(InvalidInputError, match="cursor is malformed"):
        decode_cursor(value)


@pytest.mark.parametrize(
    ("field", "value", "stored"),
    [
        ("parties", [" Acme Corp "], ["Acme Corp"]),
        ("agreement_date", "2024-03-01", "2024-03-01"),
        ("expiration_date", None, None),
        ("governing_law", " New   York ", "New York"),
        ("renewal_notice_days", 90, 90),
        ("exclusivity", False, False),
    ],
)
def test_valid_corrections_are_normalised(field: str, value: object, stored: object) -> None:
    assert validate_correction(field, value) == stored


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("termination_date", True, "unknown field"),
        ("parties", None, "cannot be null"),
        ("parties", ["", "Acme"], "list of names"),
        ("agreement_date", "01/03/2024", "YYYY-MM-DD"),
        ("agreement_date", 20240301, "YYYY-MM-DD"),
        ("governing_law", "  ", "non-empty string"),
        ("renewal_notice_days", True, "whole number of days"),
        ("renewal_notice_days", -5, "whole number of days"),
        ("exclusivity", "yes", "true or false"),
    ],
)
def test_invalid_corrections_are_refused(field: str, value: object, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        validate_correction(field, value)


def test_cost_uses_cached_and_long_context_rates() -> None:
    assert cost_usd("gpt-5.4-mini", Usage(1_000_000, 1_000_000, 0)) == Decimal("5.25")
    assert cost_usd("gpt-5.4-mini", Usage(1_000_000, 0, 1_000_000)) == Decimal("0.075")
    # Haiku 5.5 bills the whole request at the higher rate past 100k prompt tokens.
    assert cost_usd("claude-haiku-5-5", Usage(200_000, 10_000, 0)) == Decimal("0.125")
    assert cost_usd("unlisted-model", Usage(10, 10, 0)) is None


def test_every_default_model_has_a_price() -> None:
    # Usage of an unpriced model is recorded at no cost, so budgets would not count it.
    fields = ProviderSettings.model_fields
    defaults = [field.default for name, field in fields.items() if name.endswith("_model")]

    assert len(defaults) == 5
    assert [model for model in defaults if model not in PRICES] == []


def test_month_boundaries_are_utc() -> None:
    now = datetime(2026, 12, 31, 23, 0, tzinfo=UTC) + timedelta(hours=2)
    assert month_start(now) == datetime(2027, 1, 1, tzinfo=UTC)
    assert next_month_start(datetime(2026, 12, 5, tzinfo=UTC)) == datetime(2027, 1, 1, tzinfo=UTC)
