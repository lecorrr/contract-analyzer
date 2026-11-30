"""Code graders: each extracted field against the lawyers' labels, no model judge involved.

Presence is graded for every field. A value is graded only where the label can be read
without guessing: one explicit date, a notice period worded as notice, the place named in
the governing-law clause. CUAD marks the term clause rather than an end date, so
expiration_date is graded on presence and on where its quote points.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

from contract_analyzer.core.grounding import normalize
from contract_analyzer.core.periods import DAYS_PER_UNIT, PERIOD
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import ContractTerms, Finding, FindingStatus, scalar_findings
from evals.cuad import Case, GoldSpan

_MONTH = (
    r"(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?"
    r"|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_DATES = (
    re.compile(rf"\b{_MONTH}\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?\s*(?P<year>\d{{4}})\b", re.I),
    re.compile(
        rf"\b(?P<day>\d{{1,2}})(?:st|nd|rd|th)?\)?\s+(?:day\s+)?(?:of\s+)?{_MONTH},?\s+"
        r"(?P<year>\d{4})\b",
        re.I,
    ),
    re.compile(r"\b(?P<month>\d{1,2})[/-](?P<day>\d{1,2})[/-](?P<year>\d{4}|\d{2})\b"),
)
_MONTH_NUMBERS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
    )
}
_SPELLED_NUMBER = re.compile(r"\S+\s*\($")
_NOTICE_BEFORE = re.compile(r"(?:at least|not less than|no less than|no later than)\W*$", re.I)
_NOTICE_AFTER = re.compile(r"^\W*(?:\w+\s+){0,3}?(?:prior|before|in advance)\b", re.I)
_CONTEXT_CHARS = 40
_VALUE_FIELDS = {"agreement_date", "effective_date", "governing_law", "renewal_notice_days"}


@dataclass(frozen=True, slots=True)
class FieldGrade:
    """One field's grade, with the value and quote it got and the lawyers' text it was graded on."""

    field: str
    labelled: bool
    found: bool
    status: str
    value_correct: bool | None
    evidence_agrees: bool | None
    value: str | int | bool | None
    quote: str | None
    labels: tuple[str, ...]


def grade_case(case: Case, terms: ContractTerms) -> list[FieldGrade]:
    return [
        FieldGrade(
            field=field,
            labelled=bool(case.gold[field]),
            found=finding.status is FindingStatus.FOUND,
            status=finding.status.value,
            value_correct=_value_correct(field, finding, case.gold[field]),
            evidence_agrees=_evidence_agrees(finding, case.gold[field]),
            value=_plain(finding.value),
            quote=finding.evidence.text if finding.evidence else None,
            labels=tuple(span.text for span in case.gold[field]),
        )
        for field, finding in scalar_findings(terms).items()
    ]


def _plain(value: object) -> str | int | bool | None:
    """A finding's value in a form JSON can hold."""
    if value is None or isinstance(value, str | int):
        return value
    if isinstance(value, date):
        return value.isoformat()
    raise TypeError(f"unexpected finding value {value!r}")


def party_matches(case: Case, terms: ContractTerms) -> tuple[int, int]:
    """(extracted parties the lawyers also named, parties extracted)."""
    labels = [normalize(span.text) for span in case.gold["parties"]]
    names = [normalize(party.name) for party in terms.parties]
    matched = sum(
        any(name in label or (len(label) >= 4 and label in name) for label in labels)
        for name in names
    )
    return matched, len(names)


def dates_in(text: str) -> list[date]:
    found = []
    for pattern in _DATES:
        for match in pattern.finditer(text):
            parsed = _to_date(match)
            if parsed is not None:
                found.append(parsed)
    return found


def gold_date(spans: Sequence[GoldSpan]) -> date | None:
    """The date the labels name, if they name exactly one."""
    distinct = {found for span in spans for found in dates_in(span.text)}
    return distinct.pop() if len(distinct) == 1 else None


def gold_days(spans: Sequence[GoldSpan]) -> int | None:
    """The first period worded as notice: "at least 90 days", "six (6) months before"."""
    for span in spans:
        for match in PERIOD.finditer(span.text):
            before = span.text[max(0, match.start() - _CONTEXT_CHARS) : match.start()]
            after = span.text[match.end() : match.end() + _CONTEXT_CHARS]
            before = _SPELLED_NUMBER.sub("", before)
            if _NOTICE_BEFORE.search(before) or _NOTICE_AFTER.search(after):
                return int(match.group(1)) * DAYS_PER_UNIT[match.group(2).lower()][0]
    return None


def wilson_interval(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return 0.0, 1.0
    p = passed / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * ((p * (1 - p) / total + z * z / (4 * total * total)) ** 0.5) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def _to_date(match: re.Match[str]) -> date | None:
    month = match.group("month")
    year = int(match.group("year"))
    if year < 100:
        year += 2000 if year < 50 else 1900
    number = int(month) if month.isdigit() else _MONTH_NUMBERS[month[:3].lower()]
    try:
        return date(year, number, int(match.group("day")))
    except ValueError:
        return None


def _value_correct(field: str, finding: Finding[object], spans: Sequence[GoldSpan]) -> bool | None:
    if field not in _VALUE_FIELDS or not spans:
        return None
    found = finding.status is FindingStatus.FOUND
    if field == "governing_law":
        place = normalize(str(finding.value)) if found else ""
        return bool(place) and any(place in normalize(span.text) for span in spans)
    expected = gold_days(spans) if field == "renewal_notice_days" else gold_date(spans)
    if expected is None:
        return None
    return found and finding.value == expected


def _evidence_agrees(finding: Finding[object], spans: Sequence[GoldSpan]) -> bool | None:
    if finding.evidence is None or not spans:
        return None
    quote = Span(finding.evidence.start, finding.evidence.end)
    return any(quote.overlaps(Span(span.start, span.end)) for span in spans)
