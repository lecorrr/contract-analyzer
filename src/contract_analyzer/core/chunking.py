import re
from collections.abc import Iterator
from dataclasses import dataclass

_LINE = re.compile(r"[^\n]+")
_ARTICLE = re.compile(r"^(?:ARTICLE|Article|SECTION|Section)\s+[0-9IVXLC]+\b.{0,80}$")
_NUMBERED = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?|[IVXLC]{1,6}\.)\s+([A-Z][A-Za-z ,;&/()'-]{2,80})\.?$"
)
_SENTENCE_END = re.compile(r"[.;:]\s")
_MAX_HEADING_CHARS = 100
_MAX_SECTION_CHARS = 120


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    start: int
    end: int
    section: str | None


def split_into_chunks(text: str, *, max_chars: int = 1500, min_chars: int = 300) -> list[Chunk]:
    """Split text into chunks that follow line and section boundaries.

    Chunks never overlap, never exceed max_chars and together cover every
    non-whitespace character. A heading starts a new chunk once the current
    one holds at least min_chars.
    """
    if max_chars < 100 or not 0 <= min_chars <= max_chars:
        raise ValueError(f"invalid chunk limits: max_chars={max_chars}, min_chars={min_chars}")

    chunks: list[Chunk] = []
    section: str | None = None
    chunk_start = chunk_end = -1
    chunk_section: str | None = None
    for start, end in _pieces(text, max_chars):
        heading = _heading_text(text[start:end])
        if chunk_start >= 0:
            too_long = end - chunk_start > max_chars
            starts_section = heading is not None and chunk_end - chunk_start >= min_chars
            if too_long or starts_section:
                chunks.append(Chunk(len(chunks), chunk_start, chunk_end, chunk_section))
                chunk_start = -1
        if heading is not None:
            section = heading
        if chunk_start < 0:
            chunk_start, chunk_section = start, section
        chunk_end = end
    if chunk_start >= 0:
        chunks.append(Chunk(len(chunks), chunk_start, chunk_end, chunk_section))
    return chunks


def _pieces(text: str, max_chars: int) -> Iterator[tuple[int, int]]:
    """Yield trimmed, non-empty line spans, splitting lines longer than max_chars."""
    for match in _LINE.finditer(text):
        start, end = _trim(text, match.start(), match.end())
        if start < end:
            yield from _split_long(text, start, end, max_chars)


def _split_long(text: str, start: int, end: int, max_chars: int) -> Iterator[tuple[int, int]]:
    while end - start > max_chars:
        limit = start + max_chars
        cut = _cut_position(text, start, limit)
        piece_start, piece_end = _trim(text, start, cut)
        if piece_start < piece_end:
            yield piece_start, piece_end
        start, end = _trim(text, cut, end)
        if start >= end:
            return
    yield start, end


def _cut_position(text: str, start: int, limit: int) -> int:
    """Prefer the last sentence end in the second half of the window, then the last space."""
    window = text[start:limit]
    sentence_ends = [m.end() for m in _SENTENCE_END.finditer(window)]
    if sentence_ends and sentence_ends[-1] > len(window) // 2:
        return start + sentence_ends[-1]
    space = window.rfind(" ")
    if space > 0:
        return start + space
    return limit


def _trim(text: str, start: int, end: int) -> tuple[int, int]:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def is_section_title(text: str) -> bool:
    """A numbered section title on its own, such as "11.3 Termination Upon Change of Control"."""
    line = " ".join(text.split())
    return len(line) <= _MAX_HEADING_CHARS and _is_numbered_title(line)


def _heading_text(line: str) -> str | None:
    if len(line) > _MAX_HEADING_CHARS:
        return None
    if _ARTICLE.match(line) or _is_numbered_title(line) or _is_upper_case_title(line):
        return " ".join(line.split()).rstrip(".")[:_MAX_SECTION_CHARS]
    return None


def _is_numbered_title(line: str) -> bool:
    match = _NUMBERED.match(line)
    if match is None:
        return False
    words = match.group(1).split()
    return len(words) <= 8 and all(word[0].isupper() for word in words if len(word) > 3)


def _is_upper_case_title(line: str) -> bool:
    letters = [char for char in line if char.isalpha()]
    return len(letters) >= 4 and all(char.isupper() for char in letters)
