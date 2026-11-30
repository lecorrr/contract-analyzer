"""Code graders: each extracted field against the lawyers' labels, no model judge involved.

Presence is graded for every field. A value is graded only where the label can be read
without guessing: one date, read the way grounding reads a quote; a notice period worded as
notice; the place named in the governing-law clause. CUAD marks the term clause rather than
an end date, so expiration_date is graded on presence and on where its quote points. A date
the lawyers marked where the contract leaves it blank ("April ____, 2003") counts as not
marked, since there is no date to report.
"""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from contract_analyzer.core.dates import date_readings
from contract_analyzer.core.grounding import normalize
from contract_analyzer.core.periods import DAYS_PER_UNIT, PERIOD
from contract_analyzer.core.spans import Span
from contract_analyzer.core.terms import (
    FIELD_SPECS,
    ContractTerms,
    FieldKind,
    Finding,
    FindingStatus,
    scalar_findings,
)
from evals.cuad import Case, GoldSpan

# A date left blank: "April ____, 2003", or "this day of , 2012" where the text lost the blanks.
_BLANK_DATE = re.compile(r"_{2,}|\bday\s+of\s*,", re.IGNORECASE)
_DATE_FIELDS = {spec.name for spec in FIELD_SPECS if spec.kind is FieldKind.DATE}
_SPELLED_NUMBER = re.compile(r"\S+\s*\($")
_NOTICE_BEFORE = re.compile(r"(?:at least|not less than|no less than|no later than)\W*$", re.I)
_NOTICE_AFTER = re.compile(r"^\W*(?:\w+\s+){0,3}?(?:prior|before|in advance)\b", re.I)
_CONTEXT_CHARS = 40
_VALUE_FIELDS = {"agreement_date", "effective_date", "governing_law", "renewal_notice_days"}


@dataclass(frozen=True, slots=True)
class FieldGrade:
    """One field's grade, with the value and quote it got and the lawyers' text it was graded on.

    `labelled` means the lawyers marked something the field can report; `labels` keeps what
    they marked even where it is a blank date, which does not count.
    """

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
    grades = []
    for field, finding in scalar_findings(terms).items():
        spans = graded_labels(field, case.gold[field])
        found = finding.status is FindingStatus.FOUND
        value = _plain(finding.value)
        grades.append(
            FieldGrade(
                field=field,
                labelled=bool(spans),
                found=found,
                status=finding.status.value,
                value_correct=_value_correct(field, found, value, spans),
                evidence_agrees=_evidence_agrees(finding, spans),
                value=value,
                quote=finding.evidence.text if finding.evidence else None,
                labels=tuple(span.text for span in case.gold[field]),
            )
        )
    return grades


def regrade(case: Case, grades: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Grade a stored run's findings again, from the status and value each grade recorded.

    Whether a quote overlaps the lawyers' passage needs its offsets, which are not stored, so
    that grade is kept; so is the value grade of a result from before values were stored.
    """
    regraded = []
    for grade in grades:
        spans = graded_labels(grade["field"], case.gold[grade["field"]])
        value_correct = grade["value_correct"] if spans else None
        if "value" in grade:
            found = grade["status"] == FindingStatus.FOUND.value
            value_correct = _value_correct(grade["field"], found, grade["value"], spans)
        regraded.append(
            {
                **grade,
                "labelled": bool(spans),
                "value_correct": value_correct,
                "evidence_agrees": grade["evidence_agrees"] if spans else None,
            }
        )
    return regraded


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


def graded_labels(field: str, spans: Sequence[GoldSpan]) -> Sequence[GoldSpan]:
    """The labels a field is graded against: none where they mark a date left blank."""
    blank = (
        field in _DATE_FIELDS
        and any(_BLANK_DATE.search(span.text) for span in spans)
        and not any(date_readings(span.text) for span in spans)
    )
    return () if blank else spans


def gold_dates(spans: Sequence[GoldSpan]) -> frozenset[date] | None:
    """The date the labels name, as the dates it may mean; None unless they name one.

    Labels name one date when every date in them may mean it: "June 1, 2003" and "6/1/03"
    name June 1, while "November 1, 2002 ... until October 31, 2012" names two.
    """
    readings = [reading for span in spans for reading in date_readings(span.text)]
    if not readings:
        return None
    return frozenset.intersection(*readings) or None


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


def _value_correct(
    field: str, found: bool, value: str | int | bool | None, spans: Sequence[GoldSpan]
) -> bool | None:
    """Whether the value is the one the labels give; a miss counts as wrong."""
    if field not in _VALUE_FIELDS or not spans:
        return None
    if field == "governing_law":
        place = normalize(str(value)) if found else ""
        return bool(place) and any(place in normalize(span.text) for span in spans)
    if field == "renewal_notice_days":
        days = gold_days(spans)
        return None if days is None else found and value == days
    dates = gold_dates(spans)
    return None if dates is None else found and value in {day.isoformat() for day in dates}


def _evidence_agrees(finding: Finding[object], spans: Sequence[GoldSpan]) -> bool | None:
    if finding.evidence is None or not spans:
        return None
    quote = Span(finding.evidence.start, finding.evidence.end)
    return any(quote.overlaps(Span(span.start, span.end)) for span in spans)
