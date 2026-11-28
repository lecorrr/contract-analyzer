import base64
import binascii
import json
import uuid
from dataclasses import dataclass
from datetime import datetime

from contract_analyzer.core.errors import InvalidInputError


@dataclass(frozen=True, slots=True)
class Cursor:
    """Position after the last row of a page ordered by (created_at DESC, id DESC)."""

    created_at: datetime
    id: uuid.UUID


def encode_cursor(cursor: Cursor) -> str:
    raw = json.dumps({"t": cursor.created_at.isoformat(), "i": str(cursor.id)}).encode()
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def decode_cursor(value: str) -> Cursor:
    try:
        raw = base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        data = json.loads(raw)
        created_at = datetime.fromisoformat(data["t"])
        row_id = uuid.UUID(data["i"])
    except (binascii.Error, ValueError, KeyError, TypeError) as e:
        raise InvalidInputError("cursor is malformed") from e
    if created_at.tzinfo is None:
        raise InvalidInputError("cursor is malformed")
    return Cursor(created_at, row_id)
