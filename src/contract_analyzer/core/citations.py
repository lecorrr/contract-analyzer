import re
from collections.abc import Collection
from dataclasses import dataclass

_GROUP = re.compile(r"\[(S\d{1,3}(?:\s*,\s*S\d{1,3})*)\]")


@dataclass(frozen=True, slots=True)
class CitationCheck:
    cited: tuple[str, ...]
    unknown: tuple[str, ...]

    @property
    def grounded(self) -> bool:
        return bool(self.cited) and not self.unknown


def check_citations(answer: str, known_ids: Collection[str]) -> CitationCheck:
    """Collect [S1] and [S1, S2] style citations in order of first use and flag unknown ids."""
    cited: list[str] = []
    for group in _GROUP.finditer(answer):
        for source_id in (part.strip() for part in group.group(1).split(",")):
            if source_id not in cited:
                cited.append(source_id)
    unknown = tuple(source_id for source_id in cited if source_id not in known_ids)
    return CitationCheck(tuple(cited), unknown)
