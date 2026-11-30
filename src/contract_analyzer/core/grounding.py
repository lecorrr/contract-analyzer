import re

from contract_analyzer.core.spans import Span

_ELLIPSIS = re.compile(r"\.{3,}|…")
MIN_QUOTE_CHARS = 12


def normalize(text: str) -> str:
    """Keep letters and digits only, case folded, so quotes match across spacing and punctuation."""
    return "".join(folded for char in text if char.isalnum() for folded in char.casefold())


class NormalizedText:
    """A document in normalized form with a map back to the original character offsets."""

    __slots__ = ("_offsets", "value")

    def __init__(self, text: str) -> None:
        chars: list[str] = []
        offsets: list[int] = []
        for index, char in enumerate(text):
            if char.isalnum():
                for folded in char.casefold():
                    chars.append(folded)
                    offsets.append(index)
        self.value = "".join(chars)
        self._offsets = offsets

    def original_span(self, start: int, end: int) -> Span:
        return Span(self._offsets[start], self._offsets[end - 1] + 1)


def locate_quote(
    document: NormalizedText,
    quote: str,
    *,
    min_chars: int = MIN_QUOTE_CHARS,
    max_gap: int = 2000,
) -> Span | None:
    """Find a quote in the document and return its span in the original text.

    A quote may skip text with an ellipsis; its parts must then appear in order,
    each within max_gap normalized characters of the previous one.
    """
    parts = [part for part in (normalize(piece) for piece in _ELLIPSIS.split(quote)) if part]
    if not parts or sum(len(part) for part in parts) < min_chars or min(map(len, parts)) < 4:
        return None
    haystack = document.value
    start = haystack.find(parts[0])
    while start != -1:
        end = _match_remaining(haystack, parts[1:], start + len(parts[0]), max_gap)
        if end is not None:
            return document.original_span(start, end)
        start = haystack.find(parts[0], start + 1)
    return None


def _match_remaining(haystack: str, parts: list[str], position: int, max_gap: int) -> int | None:
    for part in parts:
        found = haystack.find(part, position, position + max_gap + len(part))
        if found == -1:
            return None
        position = found + len(part)
    return position
