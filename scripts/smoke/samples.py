"""Sample contracts in each upload format, with what each one says."""

import io
import textwrap
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import docx

_PDF_LINES_PER_PAGE = 48


@dataclass(frozen=True)
class Sample:
    filename: str
    text: str
    parties: tuple[str, ...]
    expected: Mapping[str, object]
    needs_excerpts: bool = False

    def content(self) -> bytes:
        match Path(self.filename).suffix:
            case ".pdf":
                return pdf_document(self.text)
            case ".docx":
                return docx_document(self.text)
            case _:
                return self.text.encode()


def pdf_document(text: str) -> bytes:
    """A text-only PDF in the base Helvetica font, enough for pypdf to read back."""
    lines = [part for line in text.splitlines() for part in textwrap.wrap(line, 88) or [""]]
    pages = [
        lines[at : at + _PDF_LINES_PER_PAGE] for at in range(0, len(lines), _PDF_LINES_PER_PAGE)
    ]
    page_ids = [4 + 2 * index for index in range(len(pages))]
    kids = b" ".join(b"%d 0 R" % page_id for page_id in page_ids)
    objects = {
        1: b"<< /Type /Catalog /Pages 2 0 R >>",
        2: b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(pages)),
        3: b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    }
    for page_id, page_lines in zip(page_ids, pages, strict=True):
        shown = " T* ".join(f"({_pdf_escape(line)}) Tj" for line in page_lines)
        stream = f"BT /F1 11 Tf 14 TL 56 790 Td {shown} ET".encode("latin-1")
        objects[page_id] = (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            b"/Resources << /Font << /F1 3 0 R >> >> /Contents %d 0 R >>" % (page_id + 1)
        )
        objects[page_id + 1] = b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream)
    document = bytearray(b"%PDF-1.4\n")
    offsets = {}
    for number, body in sorted(objects.items()):
        offsets[number] = len(document)
        document += b"%d 0 obj\n%s\nendobj\n" % (number, body)
    xref_at = len(document)
    document += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    document += b"".join(b"%010d 00000 n \n" % offsets[number] for number in sorted(objects))
    trailer = b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n"
    document += trailer % (len(objects) + 1, xref_at)
    return bytes(document)


def _pdf_escape(line: str) -> str:
    return line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def docx_document(text: str) -> bytes:
    document = docx.Document()
    for paragraph in text.split("\n"):
        document.add_paragraph(paragraph)
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def _long_contract() -> str:
    sections = [
        f"{number}. Logistics Schedule {number}\n"
        f"For product line {number}, Distributor shall send Manufacturer a rolling twelve-week "
        f"forecast by day {number % 20 + 1} of each month. Manufacturer shall confirm delivery "
        "windows for that line within five business days and shall pack each shipment as the "
        f"packaging specification in Schedule {number} requires. Forecast quantities are "
        "estimates only, and a purchase order binds the parties only once Manufacturer accepts "
        "it in writing.\n"
        for number in range(1, 231)
    ]
    sections[116] = (
        "117. Governing Law\nThis Agreement is governed by and construed in accordance with the "
        "laws of the State of Michigan.\n"
    )
    sections[213] = (
        "214. Renewal\nThis Agreement renews automatically for successive one-year periods unless "
        "either party notifies the other in writing at least one hundred twenty (120) days before "
        "the end of the then-current term.\n"
    )
    head = (
        "MASTER DISTRIBUTION AGREEMENT\n\n"
        "This Master Distribution Agreement is made as of September 5, 2022 between Vantor "
        'Industrial Co., a Michigan corporation ("Manufacturer"), and Pellucid Trading GmbH, a '
        'German limited liability company ("Distributor").\n\n'
    )
    return head + "\n".join(sections)


SAMPLES = (
    Sample(
        "supply-agreement.txt",
        "SUPPLY AGREEMENT\n\n"
        "This Supply Agreement is made as of March 1, 2024 between Kestrel Components Inc., a "
        'Delaware corporation ("Supplier"), and Larkspur Retail LLC, a New York limited liability '
        'company ("Buyer").\n\n'
        "1. Term and Renewal\nThe initial term ends on February 28, 2027. This Agreement renews "
        "automatically for successive one-year terms unless either party gives written notice of "
        "non-renewal at least sixty (60) days before the end of the then-current term.\n\n"
        "2. Termination for Convenience\nBuyer may terminate this Agreement for convenience on "
        "ninety (90) days' written notice to Supplier.\n\n"
        "3. Assignment\nNeither party may assign this Agreement without the prior written consent "
        "of the other party.\n\n"
        "4. Limitation of Liability\nEach party's total liability under this Agreement shall not "
        "exceed the fees paid in the twelve (12) months before the claim.\n\n"
        "5. Governing Law\nThis Agreement is governed by the laws of the State of New York.\n",
        ("Kestrel Components", "Larkspur Retail"),
        {
            "agreement_date": "2024-03-01",
            "expiration_date": "2027-02-28",
            "governing_law": "New York",
            "auto_renewal": True,
            "renewal_notice_days": 60,
            "termination_for_convenience": True,
            "anti_assignment": True,
            "change_of_control": False,
            "non_compete": False,
            "exclusivity": False,
            "liability_cap": True,
        },
    ),
    Sample(
        "services-agreement.docx",
        "MASTER SERVICES AGREEMENT\n\n"
        "This Master Services Agreement is entered into on June 15, 2023 by and between Bluefin "
        'Analytics Ltd., a company registered in England ("Provider"), and Orchard Health Inc., a '
        'Delaware corporation ("Client").\n\n'
        "1. Term\nThis Agreement takes effect on July 1, 2023 and continues for an initial term of "
        "three (3) years. It then renews automatically for successive two-year terms unless either "
        "party gives notice of non-renewal at least ninety (90) days before the end of the "
        "then-current term.\n\n"
        "2. Exclusivity\nDuring the term, Client shall obtain analytics services exclusively from "
        "Provider.\n\n"
        "3. Non-Competition\nDuring the term and for one (1) year after it ends, Provider shall "
        "not provide similar services to any competitor of Client in the United States.\n\n"
        "4. Change of Control\nEither party may terminate this Agreement on written notice if the "
        "other party undergoes a change of control.\n\n"
        "5. Governing Law\nThis Agreement is governed by the laws of the State of Delaware.\n",
        ("Bluefin Analytics", "Orchard Health"),
        {
            "agreement_date": "2023-06-15",
            "effective_date": "2023-07-01",
            "governing_law": "Delaware",
            "auto_renewal": True,
            "renewal_notice_days": 90,
            "termination_for_convenience": False,
            "anti_assignment": False,
            "change_of_control": True,
            "non_compete": True,
            "exclusivity": True,
            "liability_cap": False,
        },
    ),
    Sample(
        "license-agreement.pdf",
        "SOFTWARE LICENSE AGREEMENT\n\n"
        "This Software License Agreement is dated 10 January 2025 and is made between Quillon "
        'Software Limited ("Licensor") and Marlowe Logistics plc ("Licensee").\n\n'
        "1. Term\nThis Agreement starts on 1 February 2025 and ends on 31 January 2028. It does "
        "not renew automatically.\n\n"
        "2. Termination for Convenience\nLicensee may terminate this Agreement for convenience by "
        "giving thirty (30) days' written notice to Licensor.\n\n"
        "3. Assignment\nLicensee may not assign or transfer this Agreement without the prior "
        "written consent of Licensor.\n\n"
        "4. Limitation of Liability\nThe total aggregate liability of Licensor under this "
        "Agreement shall not exceed the license fees paid in the twelve (12) months before the "
        "claim.\n\n"
        "5. Governing Law\nThis Agreement is governed by the laws of England and Wales.\n",
        ("Quillon Software", "Marlowe Logistics"),
        {
            "agreement_date": "2025-01-10",
            "effective_date": "2025-02-01",
            "expiration_date": "2028-01-31",
            "governing_law": "England",
            "auto_renewal": False,
            "renewal_notice_days": None,
            "termination_for_convenience": True,
            "anti_assignment": True,
            "change_of_control": False,
            "non_compete": False,
            "exclusivity": False,
            "liability_cap": True,
        },
    ),
    Sample(
        "distribution-agreement.txt",
        _long_contract(),
        ("Vantor Industrial", "Pellucid Trading"),
        {
            "agreement_date": "2022-09-05",
            "governing_law": "Michigan",
            "auto_renewal": True,
            "renewal_notice_days": 120,
        },
        needs_excerpts=True,
    ),
)
