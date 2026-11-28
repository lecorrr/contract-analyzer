import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from functools import cache

import snowballstemmer

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "all",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "may",
        "of",
        "on",
        "or",
        "shall",
        "such",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "which",
        "will",
        "with",
    }
)
# BM25 parameters; the IDF half is applied by Qdrant (Modifier.IDF on the sparse vector).
_K1 = 1.2
_B = 0.75
_AVERAGE_TERMS = 256


@dataclass(frozen=True, slots=True)
class SparseVector:
    indices: tuple[int, ...]
    values: tuple[float, ...]


@cache
def _stemmer() -> snowballstemmer.stemmer:
    return snowballstemmer.stemmer("english")


def terms(text: str) -> list[str]:
    words = [word for word in _TOKEN.findall(text.casefold()) if word not in _STOPWORDS]
    return list(_stemmer().stemWords(words))


def term_index(term: str) -> int:
    """Map a term to a stable 32-bit index; Qdrant sparse indices are uint32."""
    return int.from_bytes(hashlib.blake2b(term.encode(), digest_size=4).digest())


def encode_document(text: str) -> SparseVector:
    counts = Counter(term_index(term) for term in terms(text))
    length = sum(counts.values())
    norm = _K1 * (1 - _B + _B * length / _AVERAGE_TERMS)
    items = sorted((index, count * (_K1 + 1) / (count + norm)) for index, count in counts.items())
    return SparseVector(tuple(i for i, _ in items), tuple(v for _, v in items))


def encode_query(text: str) -> SparseVector:
    indices = sorted({term_index(term) for term in terms(text)})
    return SparseVector(tuple(indices), tuple(1.0 for _ in indices))
