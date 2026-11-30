import io
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import PurePath

import docx
import pypdf
from docx.opc.exceptions import OpcError
from pypdf.errors import PyPdfError

from contract_analyzer.core.errors import InvalidInputError

PDF = "application/pdf"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
TEXT = "text/plain"

_MAX_PDF_PAGES = 500
_MAX_DOCX_UNCOMPRESSED = 50 * 1024 * 1024
_MAX_TITLE_CHARS = 120
# A damaged PDF makes pypdf raise its own errors, some outside PdfReadError, and built-in
# ones from inside the library when an object has the wrong type.
_PDF_ERRORS = (
    PyPdfError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    RecursionError,
)
# A damaged DOCX fails in the zip layer (corrupt data, an unsupported compression method)
# or in its XML, where lxml raises XMLSyntaxError, a SyntaxError.
_DOCX_ERRORS = (
    zipfile.BadZipFile,
    zlib.error,
    NotImplementedError,
    OpcError,
    KeyError,
    ValueError,
    SyntaxError,
)


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    content_type: str
    title: str
    text: str


def parse_document(data: bytes, filename: str) -> ParsedDocument:
    """Extract text from a PDF, DOCX or plain-text upload.

    The type is decided from the content, not from the name or the client's header.
    """
    if data.startswith(b"%PDF-"):
        content_type, raw = PDF, _pdf_text(data)
    elif data.startswith(b"PK\x03\x04"):
        content_type, raw = DOCX, _docx_text(data)
    else:
        content_type, raw = TEXT, _plain_text(data)
    text = _clean(raw)
    if not text.strip():
        raise InvalidInputError("no text found in the document; scanned PDFs need OCR first")
    return ParsedDocument(content_type, _title(text, filename), text)


def _pdf_text(data: bytes) -> str:
    try:
        reader = pypdf.PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise InvalidInputError("the PDF is password-protected")
        if len(reader.pages) > _MAX_PDF_PAGES:
            raise InvalidInputError(f"the PDF has more than {_MAX_PDF_PAGES} pages")
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except _PDF_ERRORS as e:
        raise InvalidInputError(f"the PDF cannot be read: {e}") from e


def _docx_text(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if sum(info.file_size for info in archive.infolist()) > _MAX_DOCX_UNCOMPRESSED:
                raise InvalidInputError("the DOCX unpacks to more than 50 MB")
        document = docx.Document(io.BytesIO(data))
        lines = [paragraph.text for paragraph in document.paragraphs]
        for table in document.tables:
            lines.extend(" | ".join(cell.text for cell in row.cells) for row in table.rows)
    except _DOCX_ERRORS as e:
        raise InvalidInputError(f"the file is not a readable DOCX: {e}") from e
    return "\n".join(lines)


def _plain_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError as e:
        raise InvalidInputError("plain-text uploads must be UTF-8") from e


def _clean(text: str) -> str:
    """NFC, Unix line ends and no NUL characters, which PostgreSQL text cannot hold."""
    text = unicodedata.normalize("NFC", text)
    return text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")


def _title(text: str, filename: str) -> str:
    first_line = next((line.strip() for line in text.splitlines() if line.strip()), "")
    if 3 <= len(first_line) <= _MAX_TITLE_CHARS:
        return first_line
    stem = PurePath(filename).stem.strip()
    return (stem or "Untitled contract")[:_MAX_TITLE_CHARS]
