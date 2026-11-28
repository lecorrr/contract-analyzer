"""Shared test data: a small contract and a model reply that is faithful to it."""

from typing import Any

from contract_analyzer.core.terms import (
    ClauseFinding,
    PartyFinding,
    QuotedNumber,
    QuotedText,
    TermsPayload,
)

CONTRACT_TEXT = """SUPPLY AGREEMENT

This Supply Agreement is made as of March 1, 2024 (the "Effective Date") between Acme \
Corporation, a Delaware corporation ("Supplier"), and Globex LLC, a New York limited \
liability company ("Buyer").

1. Term and Renewal
The initial term ends on February 28, 2027. This Agreement renews automatically for \
successive one-year terms unless either party gives written notice of non-renewal at least \
sixty (60) days before the end of the then-current term.

2. Termination
Buyer may terminate this Agreement for convenience on ninety (90) days' written notice.

3. Assignment
Neither party may assign this Agreement without the prior written consent of the other party.

4. Limitation of Liability
Each party's total liability under this Agreement shall not exceed the fees paid in the \
twelve months before the claim.

5. Governing Law
This Agreement is governed by the laws of the State of New York.
"""


def terms_payload(**overrides: Any) -> TermsPayload:
    fields: dict[str, Any] = {
        "parties": [
            PartyFinding(
                name="Acme Corporation",
                role="Supplier",
                quote='between Acme Corporation, a Delaware corporation ("Supplier")',
            ),
            PartyFinding(
                name="Globex LLC",
                role="Buyer",
                quote="Globex LLC, a New York limited liability company",
            ),
        ],
        "agreement_date": QuotedText(
            value="2024-03-01", quote="This Supply Agreement is made as of March 1, 2024"
        ),
        "effective_date": QuotedText(
            value="2024-03-01",
            quote='This Supply Agreement is made as of March 1, 2024 (the "Effective Date")',
        ),
        "expiration_date": QuotedText(
            value="2027-02-28", quote="The initial term ends on February 28, 2027."
        ),
        "governing_law": QuotedText(
            value="New York",
            quote="This Agreement is governed by the laws of the State of New York.",
        ),
        "auto_renewal": ClauseFinding(
            present=True,
            quote="This Agreement renews automatically for successive one-year terms",
        ),
        "renewal_notice_days": QuotedNumber(
            value=60,
            quote="written notice of non-renewal at least sixty (60) days before the end",
        ),
        "termination_for_convenience": ClauseFinding(
            present=True,
            quote="Buyer may terminate this Agreement for convenience on ninety (90) days' "
            "written notice.",
        ),
        "anti_assignment": ClauseFinding(
            present=True,
            quote="Neither party may assign this Agreement without the prior written consent",
        ),
        "change_of_control": ClauseFinding(present=False, quote=None),
        "non_compete": ClauseFinding(present=False, quote=None),
        "exclusivity": ClauseFinding(present=False, quote=None),
        "liability_cap": ClauseFinding(
            present=True,
            quote="Each party's total liability under this Agreement shall not exceed the fees",
        ),
    }
    fields.update(overrides)
    return TermsPayload(**fields)
