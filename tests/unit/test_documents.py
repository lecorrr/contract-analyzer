import contextlib
import io
import random
import struct
import zipfile
from collections.abc import Callable

import docx
import pypdf
import pytest
from pypdf.errors import LimitReachedError

from contract_analyzer.core.errors import InvalidInputError
from contract_analyzer.services.documents import DOCX, PDF, TEXT, parse_document


def pdf_with_text(*lines: str) -> bytes:
    """A minimal one-page PDF with Helvetica text, written by hand to avoid a PDF library."""
    operators = " ".join(f"({line}) Tj T*" for line in lines)
    content = f"BT /F1 12 Tf 14 TL 72 720 Td {operators} ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(pdf)


def docx_with(paragraphs: list[str], table: list[list[str]]) -> bytes:
    document = docx.Document()
    for paragraph in paragraphs:
        document.add_paragraph(paragraph)
    grid = document.add_table(rows=len(table), cols=len(table[0]))
    for row, values in zip(grid.rows, table, strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def test_pdf_text_is_extracted() -> None:
    parsed = parse_document(
        pdf_with_text("MASTER SERVICES AGREEMENT", "Governed by the laws of Delaware."), "msa.pdf"
    )

    assert parsed.content_type == PDF
    assert parsed.title == "MASTER SERVICES AGREEMENT"
    assert "Governed by the laws of Delaware." in parsed.text


def test_docx_paragraphs_and_tables_are_extracted() -> None:
    data = docx_with(["LICENSE AGREEMENT", "Fees are due monthly."], [["Fee", "USD 500"]])

    parsed = parse_document(data, "license.docx")

    assert parsed.content_type == DOCX
    assert parsed.text.splitlines() == [
        "LICENSE AGREEMENT",
        "Fees are due monthly.",
        "Fee | USD 500",
    ]


def test_plain_text_is_cleaned_for_storage() -> None:
    data = "﻿NDA\r\nThe parties\x00 agree.\r\n".encode()

    parsed = parse_document(data, "nda.pdf")

    assert parsed.content_type == TEXT
    assert parsed.text == "NDA\nThe parties agree.\n"


def test_title_falls_back_to_the_file_name() -> None:
    parsed = parse_document(b"x\nbody text", "Acme Supply Agreement.txt")

    assert parsed.title == "Acme Supply Agreement"


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (b"\xff\xfe\xfa not utf-8", "plain-text uploads must be UTF-8"),
        (b"   \n\t ", "no text found"),
        (pdf_with_text(), "no text found"),
        (b"%PDF-1.4 truncated", "the PDF cannot be read"),
        (b"PK\x03\x04 not really a zip", "not a readable DOCX"),
    ],
)
def test_unreadable_uploads_are_refused(data: bytes, message: str) -> None:
    with pytest.raises(InvalidInputError, match=message):
        parse_document(data, "contract")


def stored_docx(replace: Callable[[str, bytes], bytes]) -> bytes:
    """A valid DOCX rewritten without compression, with each part passed through replace."""
    source = zipfile.ZipFile(io.BytesIO(docx_with(["SUPPLY AGREEMENT"], [["Term", "2 years"]])))
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_STORED) as target:
        for info in source.infolist():
            target.writestr(info.filename, replace(info.filename, source.read(info.filename)))
    return buffer.getvalue()


def damaged_member(name: str, *, method: int | None = None, first_byte: int | None = None) -> bytes:
    """A DOCX whose part is declared with another compression method or starts with a bad byte."""
    data = bytearray(docx_with(["SUPPLY AGREEMENT"], [["Term", "2 years"]]))
    info = zipfile.ZipFile(io.BytesIO(data)).getinfo(name)
    if first_byte is not None:
        name_length, extra_length = struct.unpack_from("<HH", data, info.header_offset + 26)
        data[info.header_offset + 30 + name_length + extra_length] = first_byte
    if method is not None:
        entry = data.find(b"PK\x01\x02")
        while data[entry + 46 : entry + 46 + len(name)] != name.encode():
            entry = data.find(b"PK\x01\x02", entry + 4)
        struct.pack_into("<H", data, entry + 10, method)
    return bytes(data)


@pytest.mark.parametrize(
    "data",
    [
        stored_docx(
            lambda name, part: part[: len(part) // 2] if name.endswith("document.xml") else part
        ),
        stored_docx(lambda name, part: b"" if name.endswith("document.xml") else part),
        damaged_member("word/document.xml", first_byte=0x07),
        damaged_member("word/document.xml", method=99),
    ],
    ids=["truncated xml", "empty xml", "corrupt deflate data", "unknown compression method"],
)
def test_a_damaged_docx_is_refused_as_unreadable(data: bytes) -> None:
    with pytest.raises(InvalidInputError, match="not a readable DOCX"):
        parse_document(data, "contract.docx")


@pytest.mark.parametrize(
    "error",
    [
        LimitReachedError("Detected loop with self reference for IndirectObject(2, 0)"),
        AttributeError("'NumberObject' object has no attribute 'items'"),
        TypeError("'NumberObject' object is not subscriptable"),
        IndexError("list index out of range"),
        KeyError("/Root"),
        RecursionError("maximum recursion depth exceeded"),
    ],
    ids=lambda error: type(error).__name__,
)
def test_errors_pypdf_raises_on_a_damaged_pdf_are_refused_as_unreadable(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def damaged(*_args: object, **_kwargs: object) -> pypdf.PdfReader:
        raise error

    monkeypatch.setattr(pypdf, "PdfReader", damaged)

    with pytest.raises(InvalidInputError, match="the PDF cannot be read"):
        parse_document(pdf_with_text("SUPPLY AGREEMENT"), "contract.pdf")


@pytest.mark.filterwarnings("ignore::pypdf.errors.PdfReadWarning")
def test_randomly_damaged_uploads_fail_only_as_bad_uploads() -> None:
    rng = random.Random(2026)  # noqa: S311 - seeded test data, not a secret
    originals = [
        pdf_with_text("SUPPLY AGREEMENT", "Acme and Globex"),
        docx_with(["SUPPLY AGREEMENT"], [["Term", "2 years"]]),
    ]
    for original in originals:
        for _ in range(150):
            damaged = bytearray(original)
            for _ in range(rng.randint(1, 8)):
                damaged[rng.randrange(len(damaged))] = rng.randrange(256)
            with contextlib.suppress(InvalidInputError):
                parse_document(bytes(damaged), "contract")


def test_a_zip_that_unpacks_too_large_is_refused_before_parsing() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("word/document.xml", b"0" * (51 * 1024 * 1024))

    with pytest.raises(InvalidInputError, match="unpacks to more than 50 MB"):
        parse_document(buffer.getvalue(), "bomb.docx")
