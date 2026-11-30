from datetime import date

import pytest

from contract_analyzer.core.terms import (
    FIELD_NAMES,
    FIELD_SPECS,
    SCALAR_FIELDS,
    ClauseFinding,
    ContractTerms,
    FieldKind,
    FindingStatus,
    PartyFinding,
    QuotedNumber,
    QuotedText,
    TermsPayload,
    ground_terms,
)
from tests.factories import CONTRACT_TEXT, terms_payload


def test_payload_and_terms_mirror_the_field_specs() -> None:
    assert tuple(TermsPayload.model_fields) == FIELD_NAMES
    assert tuple(ContractTerms.__dataclass_fields__) == FIELD_NAMES
    assert set(SCALAR_FIELDS) == {s.name for s in FIELD_SPECS if s.kind is not FieldKind.PARTIES}


def test_a_faithful_payload_grounds_every_field() -> None:
    grounded = ground_terms(terms_payload(), CONTRACT_TEXT)

    terms = grounded.terms
    assert grounded.issues == ()
    assert [party.name for party in terms.parties] == ["Acme Corporation", "Globex LLC"]
    assert terms.agreement_date.value == date(2024, 3, 1)
    assert terms.governing_law.value == "New York"
    assert terms.renewal_notice_days.value == 60
    assert terms.auto_renewal.status is FindingStatus.FOUND
    assert terms.non_compete.status is FindingStatus.ABSENT
    evidence = terms.governing_law.evidence
    assert evidence is not None
    assert CONTRACT_TEXT[evidence.start : evidence.end] == evidence.text


def test_a_quote_that_is_not_in_the_contract_leaves_the_field_unverified() -> None:
    payload = terms_payload(
        governing_law=QuotedText(
            value="Delaware", quote="governed by the laws of the State of Delaware"
        )
    )

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.governing_law.status is FindingStatus.UNVERIFIED
    assert grounded.terms.governing_law.value is None
    assert [issue.field for issue in grounded.issues] == ["governing_law"]
    assert "not in the contract" in grounded.issues[0].reason


def test_a_date_quoted_on_its_own_is_enough_for_a_date() -> None:
    payload = terms_payload(agreement_date=QuotedText(value="2024-03-01", quote="March 1, 2024"))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.issues == ()
    evidence = grounded.terms.agreement_date.evidence
    assert evidence is not None
    assert evidence.text == "March 1, 2024"


def test_a_date_quoted_on_its_own_must_still_be_in_the_contract() -> None:
    payload = terms_payload(agreement_date=QuotedText(value="2014-06-25", quote="June 25, 2014"))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.agreement_date.status is FindingStatus.UNVERIFIED
    assert grounded.issues[0].reason == "the quote is not in the contract"


@pytest.mark.parametrize(
    ("field", "item"),
    [
        ("governing_law", QuotedText(value="New York", quote="New York")),
        ("agreement_date", QuotedText(value="2024-03-01", quote="3/1/2024")),
    ],
)
def test_a_quote_too_short_to_check_is_refused_as_too_short(field: str, item: QuotedText) -> None:
    grounded = ground_terms(terms_payload(**{field: item}), CONTRACT_TEXT)

    assert getattr(grounded.terms, field).status is FindingStatus.UNVERIFIED
    assert grounded.issues[0].reason == "the quote is too short to check; quote the whole sentence"


def test_a_value_that_its_own_quote_does_not_contain_is_refused() -> None:
    payload = terms_payload(
        governing_law=QuotedText(
            value="California",
            quote="This Agreement is governed by the laws of the State of New York.",
        )
    )

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.governing_law.status is FindingStatus.UNVERIFIED
    assert "'California' does not appear in the quote" in grounded.issues[0].reason


@pytest.mark.parametrize(
    ("value", "reason"),
    [
        ("March 1, 2024", "is not a date in YYYY-MM-DD form"),
        ("1850-03-01", "is outside 1900-2200"),
        ("2023-03-01", "the quote does not state the date 2023-03-01"),
        ("2024-03-15", "the quote does not state the date 2024-03-15"),
    ],
)
def test_bad_dates_are_refused(value: str, reason: str) -> None:
    quote = "This Supply Agreement is made as of March 1, 2024"
    payload = terms_payload(agreement_date=QuotedText(value=value, quote=quote))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.agreement_date.status is FindingStatus.UNVERIFIED
    assert reason in grounded.issues[0].reason


@pytest.mark.parametrize("field", ["agreement_date", "effective_date"])
@pytest.mark.parametrize(
    ("line", "value", "found"),
    [
        ("Signed on 3/1/24 by both parties.", "2024-03-01", True),
        ("Signed on 9.9.97 by both parties.", "1997-09-09", True),
        ("Signed on 3/1/23 by both parties.", "2024-03-01", False),
        ("Signed on 3/2/24 by both parties.", "2024-03-01", False),
        ("Signed this ______ day of ______________, 2015.", "2015-01-01", False),
        ("Signed in March 2015 by both parties.", "2015-03-01", False),
        ("Payment is due within 24 days of signing.", "2024-03-01", False),
    ],
)
def test_a_start_date_is_kept_only_when_its_quote_states_that_whole_date(
    field: str, line: str, value: str, found: bool
) -> None:
    payload = terms_payload(**{field: QuotedText(value=value, quote=line)})

    grounded = ground_terms(payload, f"{CONTRACT_TEXT}\n{line}")

    reasons = [issue.reason for issue in grounded.issues if issue.field == field]
    assert reasons == ([] if found else [f"the quote does not state the date {value}"])


def test_an_expiration_date_may_follow_from_the_start_date_and_the_term() -> None:
    line = "The initial term is three (3) years from the Effective Date."
    payload = terms_payload(expiration_date=QuotedText(value="2027-02-28", quote=line))

    grounded = ground_terms(payload, f"{CONTRACT_TEXT}\n{line}")

    assert grounded.terms.expiration_date.status is FindingStatus.FOUND
    assert grounded.issues == ()


HEADED_CLAUSE = (
    "11.3 Termination Upon Change of Control\n"
    "Either party may terminate this Agreement if the other party undergoes a change of control.\n"
    "NEITHER PARTY SHALL BE LIABLE FOR ANY INDIRECT OR CONSEQUENTIAL DAMAGES."
)


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("11.3 Termination Upon Change of Control", False),
        ("Termination Upon Change of Control Either party may terminate this Agreement", True),
        ("Either party may terminate this Agreement if the other party undergoes", True),
        ("NEITHER PARTY SHALL BE LIABLE FOR ANY INDIRECT OR CONSEQUENTIAL DAMAGES.", True),
    ],
    ids=["heading only", "heading and clause", "clause", "clause in capitals"],
)
def test_a_section_heading_alone_is_not_evidence_of_a_clause(quote: str, found: bool) -> None:
    payload = terms_payload(change_of_control=ClauseFinding(present=True, quote=quote))

    grounded = ground_terms(payload, f"{CONTRACT_TEXT}\n{HEADED_CLAUSE}")

    reasons = [issue.reason for issue in grounded.issues if issue.field == "change_of_control"]
    assert reasons == ([] if found else ["the quote is a section heading; quote the clause itself"])


@pytest.mark.parametrize("days", [-1, 3651])
def test_notice_days_out_of_range_are_refused(days: int) -> None:
    quote = "unless either party gives written notice of non-renewal at least sixty (60) days"
    payload = terms_payload(renewal_notice_days=QuotedNumber(value=days, quote=quote))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.renewal_notice_days.status is FindingStatus.UNVERIFIED


NOTICE_TEXT = CONTRACT_TEXT + (
    "\nEither party may stop a renewal by giving three (3) months' notice."
    "\nEither party may stop a renewal by giving notice one (1) year in advance."
    "\nEither party may stop a renewal by giving thirty days' notice."
)


@pytest.mark.parametrize(
    ("days", "quote"),
    [
        (60, "at least sixty (60) days before the end"),
        (90, "by giving three (3) months' notice"),
        (365, "by giving notice one (1) year in advance"),
        (360, "by giving notice one (1) year in advance"),
        (30, "by giving thirty days' notice"),
    ],
)
def test_a_notice_period_its_quote_states_is_accepted(days: int, quote: str) -> None:
    payload = terms_payload(renewal_notice_days=QuotedNumber(value=days, quote=quote))

    grounded = ground_terms(payload, NOTICE_TEXT)

    assert grounded.terms.renewal_notice_days.status is FindingStatus.FOUND
    assert grounded.terms.renewal_notice_days.value == days


def test_a_notice_period_its_quote_contradicts_is_unverified() -> None:
    quote = "at least sixty (60) days before the end"
    payload = terms_payload(renewal_notice_days=QuotedNumber(value=90, quote=quote))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.renewal_notice_days.status is FindingStatus.UNVERIFIED
    assert grounded.issues[0].reason == "90 days, but the quote states 60 days"


def test_a_clause_claimed_present_without_a_quote_is_unverified() -> None:
    payload = terms_payload(exclusivity=ClauseFinding(present=True, quote=None))

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert grounded.terms.exclusivity.status is FindingStatus.UNVERIFIED
    assert grounded.issues[0].reason == "the quote is missing"


def test_parties_are_deduplicated_and_must_appear_in_their_quote() -> None:
    quote = 'between Acme Corporation, a Delaware corporation ("Supplier"), and Globex LLC'
    payload = terms_payload(
        parties=[
            PartyFinding(name="Acme Corporation", role="Supplier", quote=quote),
            PartyFinding(name="ACME  corporation", role=None, quote=quote),
            PartyFinding(name="Initech Inc", role="Buyer", quote=quote),
        ]
    )

    grounded = ground_terms(payload, CONTRACT_TEXT)

    assert [party.name for party in grounded.terms.parties] == ["Acme Corporation"]
    assert grounded.issues[0].reason == "'Initech Inc' does not appear in the quote"


def test_a_party_name_with_a_legal_form_its_quote_leaves_out_is_kept() -> None:
    quote = 'between Acme Corporation, a Delaware corporation ("Supplier")'
    party = PartyFinding(name="Acme Corporation, Inc.", role="Supplier", quote=quote)

    grounded = ground_terms(terms_payload(parties=[party]), CONTRACT_TEXT)

    assert grounded.issues == ()
    assert [party.name for party in grounded.terms.parties] == ["Acme Corporation, Inc."]


@pytest.mark.parametrize("name", ["The Company", "Initech, Inc."])
def test_dropping_a_legal_form_lets_no_other_name_through(name: str) -> None:
    quote = 'Globex LLC, a New York limited liability company ("Buyer")'
    party = PartyFinding(name=name, role=None, quote=quote)

    grounded = ground_terms(terms_payload(parties=[party]), CONTRACT_TEXT)

    assert grounded.terms.parties == ()
    assert grounded.issues[0].reason == f"{name!r} does not appear in the quote"
