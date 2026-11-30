import re

from hypothesis import assume, given
from hypothesis import strategies as st

from contract_analyzer.core.grounding import NormalizedText, locate_quote, normalize

DOCUMENT = (
    "12. Governing Law.\nThis Agreement shall be governed by\nthe laws of the State of "
    "New York, without regard to its conflict-of-law rules.\n\n13. Notices. All notices "
    "must be in writing."
)


def test_quote_matches_across_line_breaks_case_and_punctuation() -> None:
    quote = "this agreement shall be governed by the laws of the state of New York"

    span = locate_quote(NormalizedText(DOCUMENT), quote)

    assert span is not None
    assert DOCUMENT[span.start : span.end].startswith("This Agreement shall be governed")
    assert DOCUMENT[span.start : span.end].endswith("New York")


def test_quote_with_an_ellipsis_matches_its_parts_in_order() -> None:
    quote = "This Agreement shall be governed by ... conflict-of-law rules"

    span = locate_quote(NormalizedText(DOCUMENT), quote)

    assert span is not None
    assert DOCUMENT[span.end - len("rules") : span.end] == "rules"


def test_parts_in_the_wrong_order_do_not_match() -> None:
    quote = "conflict-of-law rules ... This Agreement shall be governed by"

    assert locate_quote(NormalizedText(DOCUMENT), quote) is None


def test_invented_text_does_not_match() -> None:
    quote = "This Agreement shall be governed by the laws of Delaware"

    assert locate_quote(NormalizedText(DOCUMENT), quote) is None


def test_quotes_too_short_to_prove_anything_are_refused() -> None:
    assert locate_quote(NormalizedText(DOCUMENT), "New York") is None
    assert locate_quote(NormalizedText(DOCUMENT), "the ... laws of the State") is None


def test_normalize_keeps_letters_and_digits_case_folded() -> None:
    assert normalize("Non-Compete, 30 Days!") == "noncompete30days"
    assert normalize("Straße") == normalize("STRASSE")


contract_like_text = st.text(
    alphabet="abcdefghijklmnopqrstuvwxyzABCDEFGHIJ0123456789 \n\t.,;:-'\"()\u00df\u00e9\u0407",
    min_size=40,
    max_size=400,
)


@given(document=contract_like_text, data=st.data())
def test_any_substring_with_enough_letters_is_found(document: str, data: st.DataObject) -> None:
    start = data.draw(st.integers(0, len(document) - 30))
    end = data.draw(st.integers(start + 30, len(document)))
    quote = document[start:end]
    assume(len(normalize(quote)) >= 12 and "..." not in quote and "…" not in quote)

    span = locate_quote(NormalizedText(document), quote)

    assert span is not None
    assert normalize(document[span.start : span.end]) == normalize(quote)


@given(document=contract_like_text, data=st.data())
def test_a_passage_retyped_with_other_spacing_punctuation_and_case_is_found(
    document: str, data: st.DataObject
) -> None:
    start = data.draw(st.integers(0, len(document) - 30))
    end = data.draw(st.integers(start + 30, len(document)))
    passage = document[start:end]
    assume(len(normalize(passage)) >= 12)
    retyped = " ".join(re.sub(r"\W+", " ", passage).split()).upper()

    span = locate_quote(NormalizedText(document), retyped)

    assert span is not None
    evidence = document[span.start : span.end]
    assert normalize(evidence) == normalize(passage)
    assert evidence[0].isalnum()
    assert evidence[-1].isalnum()
