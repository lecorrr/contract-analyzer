import math
from collections.abc import Sequence

from contract_analyzer.core.spans import Span, merge_spans

# English legal text runs about 4 characters per token on current tokenizers; 3.5 keeps
# estimates on the safe side for every provider without calling a tokenizer.
CHARS_PER_TOKEN = 3.5
EXCERPT_SEPARATOR = "\n\n[...]\n\n"


def estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / CHARS_PER_TOKEN)


def chars_for_tokens(tokens: int) -> int:
    return int(tokens * CHARS_PER_TOKEN)


def select_excerpts(candidates: Sequence[Span], max_chars: int) -> list[Span]:
    """Take spans in priority order while they fit max_chars; return them in document order."""
    chosen: list[Span] = []
    for candidate in candidates:
        merged = merge_spans([*chosen, candidate])
        if sum(span.length for span in merged) <= max_chars:
            chosen.append(candidate)
    return merge_spans(chosen)


def render_excerpts(text: str, spans: Sequence[Span]) -> str:
    return EXCERPT_SEPARATOR.join(text[span.start : span.end] for span in spans)
