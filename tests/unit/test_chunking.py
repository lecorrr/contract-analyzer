import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from contract_analyzer.core.chunking import split_into_chunks

CONTRACT = """SUPPLY AGREEMENT

1. Definitions
"Products" means the goods listed in Schedule A.

2. Term
This Agreement starts on the Effective Date and runs for three years.

ARTICLE IX GOVERNING LAW
This Agreement is governed by the laws of the State of New York.
"""

text_with_lines = st.lists(
    st.text(alphabet=st.characters(codec="utf-8", exclude_characters="\x00"), max_size=400),
    max_size=30,
).map("\n".join)


def test_headings_start_chunks_and_label_sections() -> None:
    chunks = split_into_chunks(CONTRACT, max_chars=200, min_chars=10)

    sections = [chunk.section for chunk in chunks]
    assert sections == ["SUPPLY AGREEMENT", "1. Definitions", "2. Term", "ARTICLE IX GOVERNING LAW"]
    assert CONTRACT[chunks[-1].start : chunks[-1].end].endswith("State of New York.")


def test_short_sections_are_kept_together_below_min_chars() -> None:
    chunks = split_into_chunks(CONTRACT, max_chars=1000, min_chars=1000)

    assert len(chunks) == 1
    assert chunks[0].section == "SUPPLY AGREEMENT"


def test_numbered_sentences_are_not_headings() -> None:
    text = "1. The Supplier shall deliver the goods within thirty days of each order.\n" * 3

    chunks = split_into_chunks(text, max_chars=100, min_chars=10)

    assert all(chunk.section is None for chunk in chunks)


def test_long_line_is_split_at_a_sentence_end() -> None:
    text = "First sentence of the clause runs on. " * 10 + "Last words"

    chunks = split_into_chunks(text, max_chars=150, min_chars=0)

    assert all(text[chunk.end - 1] == "." for chunk in chunks[:-1])


@pytest.mark.parametrize(("max_chars", "min_chars"), [(99, 0), (500, -1), (500, 501)])
def test_invalid_limits_are_refused(max_chars: int, min_chars: int) -> None:
    with pytest.raises(ValueError, match="invalid chunk limits"):
        split_into_chunks("text", max_chars=max_chars, min_chars=min_chars)


@settings(max_examples=300)
@given(text=text_with_lines, max_chars=st.integers(100, 600))
def test_chunks_are_ordered_bounded_and_cover_every_visible_character(
    text: str, max_chars: int
) -> None:
    chunks = split_into_chunks(text, max_chars=max_chars, min_chars=50)

    covered: set[int] = set()
    previous_end = 0
    for ordinal, chunk in enumerate(chunks):
        assert chunk.ordinal == ordinal
        assert previous_end <= chunk.start < chunk.end <= len(text)
        assert chunk.end - chunk.start <= max_chars
        assert not text[chunk.start].isspace()
        assert not text[chunk.end - 1].isspace()
        covered.update(range(chunk.start, chunk.end))
        previous_end = chunk.end
    visible = {index for index, char in enumerate(text) if not char.isspace()}
    assert visible <= covered
