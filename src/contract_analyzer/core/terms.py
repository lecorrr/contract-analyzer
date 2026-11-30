import re
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from contract_analyzer.core.chunking import is_section_title
from contract_analyzer.core.grounding import (
    MIN_QUOTE_CHARS,
    NormalizedText,
    locate_quote,
    normalize,
)
from contract_analyzer.core.periods import stated_days


class FieldKind(StrEnum):
    PARTIES = "parties"
    DATE = "date"
    PLACE = "place"
    DAYS = "days"
    CLAUSE = "clause"


@dataclass(frozen=True, slots=True)
class FieldSpec:
    name: str
    kind: FieldKind
    definition: str
    search_query: str


FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec(
        "parties",
        FieldKind.PARTIES,
        "The parties that signed the contract: each party's name as written, with the role the "
        "contract gives it if any (for example Licensor, Distributor).",
        "agreement between parties company corporation hereinafter referred to as",
    ),
    FieldSpec(
        "agreement_date",
        FieldKind.DATE,
        "The date of the contract: the date it is made, entered into or dated as of, usually "
        "stated at its start. Use a signing date only if the contract states no such date, and "
        "never the date of another agreement it amends or refers to.",
        "this agreement is made and entered into as of dated",
    ),
    FieldSpec(
        "effective_date",
        FieldKind.DATE,
        "The calendar date the contract takes effect.",
        "effective date commencement this agreement shall become effective",
    ),
    FieldSpec(
        "expiration_date",
        FieldKind.DATE,
        "The date the initial term ends, when the contract states it or it follows directly from "
        "a stated start date and a fixed term. Null if the term is perpetual or ends on an event.",
        "term of this agreement shall expire initial term years",
    ),
    FieldSpec(
        "governing_law",
        FieldKind.PLACE,
        "The state or country whose law governs the contract, as a place name only "
        "(for example: New York, Delaware, England and Wales).",
        "governed by and construed in accordance with the laws of",
    ),
    FieldSpec(
        "auto_renewal",
        FieldKind.CLAUSE,
        "The contract renews or extends after its initial term by itself, or at one party's "
        "option. An extension that needs both parties to agree is not a renewal.",
        "automatically renew successive renewal term extend",
    ),
    FieldSpec(
        "renewal_notice_days",
        FieldKind.DAYS,
        "How many days of notice a party must give to stop an automatic renewal, or to end the "
        "contract once it continues after its initial term until a party ends it. A notice of a "
        "wish to renew, or to ask for, exercise or negotiate an extension, does not count. "
        "Convert weeks and months to days (one month is 30 days).",
        "written notice of non-renewal days prior to the end of the term",
    ),
    FieldSpec(
        "termination_for_convenience",
        FieldKind.CLAUSE,
        "A party may end the contract without cause, usually by giving notice, even if only "
        "during part of the term (for example after the first year). Ending it by mutual "
        "agreement, for a breach or because of an event such as insolvency does not count, and "
        "neither does a notice that stops a renewal or ends the contract once it continues after "
        "its initial term.",
        "terminate this agreement for any reason or no reason upon written notice convenience",
    ),
    FieldSpec(
        "anti_assignment",
        FieldKind.CLAUSE,
        "A party needs the other party's consent, or must notify it, to assign the contract "
        "or its rights. A clause that only says the contract binds the parties' successors and "
        "assigns does not count.",
        "may not assign or transfer this agreement without prior written consent",
    ),
    FieldSpec(
        "change_of_control",
        FieldKind.CLAUSE,
        "A change of control of a party (merger, acquisition, sale of most assets) lets the "
        "other party terminate, or requires its consent or a notice. Permission to assign the "
        "contract without consent to whoever acquires a party's business does not count: it "
        "removes a restriction instead of adding one.",
        "change of control merger acquisition sale of substantially all assets",
    ),
    FieldSpec(
        "non_compete",
        FieldKind.CLAUSE,
        "A party may not compete with the other party, or may not operate in a field or area.",
        "shall not compete competing business non-compete restricted territory",
    ),
    FieldSpec(
        "exclusivity",
        FieldKind.CLAUSE,
        "A party must deal only with the other party, or one party is the exclusive supplier, "
        "distributor or licensee for some products, customers or area.",
        "exclusive distributor exclusive right exclusively",
    ),
    FieldSpec(
        "liability_cap",
        FieldKind.CLAUSE,
        "A party's liability is capped, for example at the fees paid or a fixed amount.",
        "limitation of liability shall not exceed aggregate liability amount paid",
    ),
)

FIELD_NAMES: tuple[str, ...] = tuple(spec.name for spec in FIELD_SPECS)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuotedText(_Strict):
    value: str | None
    quote: str | None


class QuotedNumber(_Strict):
    value: int | None
    quote: str | None


class ClauseFinding(_Strict):
    present: bool
    quote: str | None


class PartyFinding(_Strict):
    name: str
    role: str | None
    quote: str


class TermsPayload(_Strict):
    """Key terms of one contract. Every reported value comes with a quote copied from it."""

    parties: list[PartyFinding]
    agreement_date: QuotedText
    effective_date: QuotedText
    expiration_date: QuotedText
    governing_law: QuotedText
    auto_renewal: ClauseFinding
    renewal_notice_days: QuotedNumber
    termination_for_convenience: ClauseFinding
    anti_assignment: ClauseFinding
    change_of_control: ClauseFinding
    non_compete: ClauseFinding
    exclusivity: ClauseFinding
    liability_cap: ClauseFinding


class FindingStatus(StrEnum):
    FOUND = "found"
    ABSENT = "absent"
    UNVERIFIED = "unverified"


@dataclass(frozen=True, slots=True)
class Evidence:
    text: str
    start: int
    end: int


@dataclass(frozen=True, slots=True)
class Finding[T]:
    status: FindingStatus
    value: T | None = None
    evidence: Evidence | None = None


@dataclass(frozen=True, slots=True)
class Party:
    name: str
    role: str | None
    evidence: Evidence


@dataclass(frozen=True, slots=True)
class ContractTerms:
    parties: tuple[Party, ...]
    agreement_date: Finding[date]
    effective_date: Finding[date]
    expiration_date: Finding[date]
    governing_law: Finding[str]
    auto_renewal: Finding[bool]
    renewal_notice_days: Finding[int]
    termination_for_convenience: Finding[bool]
    anti_assignment: Finding[bool]
    change_of_control: Finding[bool]
    non_compete: Finding[bool]
    exclusivity: Finding[bool]
    liability_cap: Finding[bool]


@dataclass(frozen=True, slots=True)
class GroundingIssue:
    field: str
    reason: str
    quote: str | None


@dataclass(frozen=True, slots=True)
class GroundedTerms:
    terms: ContractTerms
    issues: tuple[GroundingIssue, ...]


_MIN_YEAR, _MAX_YEAR = 1900, 2200
_MAX_NOTICE_DAYS = 3650
_MAX_PLACE_CHARS = 120
_MAX_PARTY_CHARS = 200
# A date often stands on its own line; the shortest, "May 1, 2000", has eight letters and digits.
_MIN_DATE_QUOTE_CHARS = 8
# A numeric date such as 11/4/10 or 9.9.97 may write its year with two digits.
_NUMERIC_DATE = re.compile(r"\b\d{1,2}[/.-]\d{1,2}[/.-](\d{4}|\d{2})\b")
# A legal form a model may add to a name although its quote leaves it out.
_LEGAL_FORM = re.compile(
    r"[\s,]+(?:inc|incorporated|corp|corporation|co|company|llc|l\.l\.c|ltd|limited|plc|llp"
    r"|lp|l\.p|gmbh|ag|s\.?a|n\.?v|b\.?v)\.?$",
    re.IGNORECASE,
)
_MIN_NAME_CHARS = 4


class _Grounder:
    def __init__(self, text: str) -> None:
        self._text = text
        self._document = NormalizedText(text)
        self.issues: list[GroundingIssue] = []

    def evidence(
        self, field: str, quote: str | None, *, min_chars: int = MIN_QUOTE_CHARS
    ) -> Evidence | None:
        if quote is None or not quote.strip():
            self.issues.append(GroundingIssue(field, "the quote is missing", None))
            return None
        if len(normalize(quote)) < min_chars:
            reason = "the quote is too short to check; quote the whole sentence"
            self.issues.append(GroundingIssue(field, reason, quote))
            return None
        span = locate_quote(self._document, quote, min_chars=min_chars)
        if span is None:
            self.issues.append(GroundingIssue(field, "the quote is not in the contract", quote))
            return None
        return Evidence(self._text[span.start : span.end], span.start, span.end)

    def reject(self, field: str, reason: str, quote: str | None) -> None:
        self.issues.append(GroundingIssue(field, reason, quote))

    def date(self, field: str, item: QuotedText, *, year_in_quote: bool) -> Finding[date]:
        if item.value is None or not item.value.strip():
            return Finding(FindingStatus.ABSENT)
        try:
            value = date.fromisoformat(item.value.strip())
        except ValueError:
            self.reject(field, f"{item.value!r} is not a date in YYYY-MM-DD form", item.quote)
            return Finding(FindingStatus.UNVERIFIED)
        if not _MIN_YEAR <= value.year <= _MAX_YEAR:
            self.reject(
                field, f"{value.isoformat()} is outside {_MIN_YEAR}-{_MAX_YEAR}", item.quote
            )
            return Finding(FindingStatus.UNVERIFIED)
        evidence = self.evidence(field, item.quote, min_chars=_MIN_DATE_QUOTE_CHARS)
        if evidence is None:
            return Finding(FindingStatus.UNVERIFIED)
        if year_in_quote and not _year_in(evidence.text, value.year):
            self.reject(field, f"the year {value.year} does not appear in the quote", item.quote)
            return Finding(FindingStatus.UNVERIFIED)
        return Finding(FindingStatus.FOUND, value, evidence)

    def place(self, field: str, item: QuotedText) -> Finding[str]:
        value = " ".join((item.value or "").split())
        if not value:
            return Finding(FindingStatus.ABSENT)
        if len(value) > _MAX_PLACE_CHARS:
            self.reject(field, f"the place name is longer than {_MAX_PLACE_CHARS} characters", None)
            return Finding(FindingStatus.UNVERIFIED)
        evidence = self.evidence(field, item.quote)
        if evidence is None:
            return Finding(FindingStatus.UNVERIFIED)
        if normalize(value) not in normalize(evidence.text):
            self.reject(field, f"{value!r} does not appear in the quote", item.quote)
            return Finding(FindingStatus.UNVERIFIED)
        return Finding(FindingStatus.FOUND, value, evidence)

    def days(self, field: str, item: QuotedNumber) -> Finding[int]:
        if item.value is None:
            return Finding(FindingStatus.ABSENT)
        if not 0 <= item.value <= _MAX_NOTICE_DAYS:
            self.reject(field, f"{item.value} days is outside 0-{_MAX_NOTICE_DAYS}", item.quote)
            return Finding(FindingStatus.UNVERIFIED)
        evidence = self.evidence(field, item.quote)
        if evidence is None:
            return Finding(FindingStatus.UNVERIFIED)
        stated = stated_days(evidence.text)
        if stated and item.value not in stated:
            periods = " or ".join(str(days) for days in sorted(stated))
            self.reject(
                field, f"{item.value} days, but the quote states {periods} days", item.quote
            )
            return Finding(FindingStatus.UNVERIFIED)
        return Finding(FindingStatus.FOUND, item.value, evidence)

    def clause(self, field: str, item: ClauseFinding) -> Finding[bool]:
        if not item.present:
            return Finding(FindingStatus.ABSENT)
        evidence = self.evidence(field, item.quote)
        if evidence is None:
            return Finding(FindingStatus.UNVERIFIED)
        if is_section_title(evidence.text):
            reason = "the quote is a section heading; quote the clause itself"
            self.reject(field, reason, item.quote)
            return Finding(FindingStatus.UNVERIFIED)
        return Finding(FindingStatus.FOUND, True, evidence)

    def parties(self, items: list[PartyFinding]) -> tuple[Party, ...]:
        parties: dict[str, Party] = {}
        for item in items:
            name = " ".join(item.name.split())
            key = normalize(name)
            if not key or len(name) > _MAX_PARTY_CHARS or key in parties:
                continue
            evidence = self.evidence("parties", item.quote)
            if evidence is None:
                continue
            if not _name_in_quote(name, evidence.text):
                self.reject("parties", f"{name!r} does not appear in the quote", item.quote)
                continue
            role = " ".join(item.role.split()) if item.role else None
            parties[key] = Party(name, role or None, evidence)
        return tuple(parties.values())


def _year_in(quote: str, year: int) -> bool:
    """The quote has the year in full, or its last two digits as the year of a numeric date."""
    two_digits = f"{year % 100:02d}"
    return str(year) in quote or two_digits in _NUMERIC_DATE.findall(quote)


def _name_in_quote(name: str, quote: str) -> bool:
    """The name is in the quote, or is once a legal form the quote leaves out is removed."""
    quoted = normalize(quote)
    if normalize(name) in quoted:
        return True
    core = normalize(_LEGAL_FORM.sub("", name))
    return len(core) >= _MIN_NAME_CHARS and core in quoted


def ground_terms(payload: TermsPayload, text: str) -> GroundedTerms:
    """Check every reported value against the contract text.

    A value is kept only when its quote is found in the text and agrees with
    it; otherwise the field is marked unverified and an issue explains why.
    """
    check = _Grounder(text)
    terms = ContractTerms(
        parties=check.parties(payload.parties),
        agreement_date=check.date("agreement_date", payload.agreement_date, year_in_quote=True),
        effective_date=check.date("effective_date", payload.effective_date, year_in_quote=True),
        expiration_date=check.date("expiration_date", payload.expiration_date, year_in_quote=False),
        governing_law=check.place("governing_law", payload.governing_law),
        auto_renewal=check.clause("auto_renewal", payload.auto_renewal),
        renewal_notice_days=check.days("renewal_notice_days", payload.renewal_notice_days),
        termination_for_convenience=check.clause(
            "termination_for_convenience", payload.termination_for_convenience
        ),
        anti_assignment=check.clause("anti_assignment", payload.anti_assignment),
        change_of_control=check.clause("change_of_control", payload.change_of_control),
        non_compete=check.clause("non_compete", payload.non_compete),
        exclusivity=check.clause("exclusivity", payload.exclusivity),
        liability_cap=check.clause("liability_cap", payload.liability_cap),
    )
    return GroundedTerms(terms, tuple(check.issues))


SCALAR_FIELDS: tuple[str, ...] = tuple(
    spec.name for spec in FIELD_SPECS if spec.kind is not FieldKind.PARTIES
)


def scalar_findings(terms: ContractTerms) -> dict[str, Finding[object]]:
    """Every field except parties, by name, in FIELD_SPECS order."""
    return {name: getattr(terms, name) for name in SCALAR_FIELDS}
