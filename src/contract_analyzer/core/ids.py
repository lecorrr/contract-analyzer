import os
import time
import uuid

_VERSION_MASK = 0xF << 76
_VARIANT_MASK = 0x3 << 62


def new_id() -> uuid.UUID:
    """Return a UUIDv7 (RFC 9562): time-ordered, so new rows append to the primary key index."""
    unix_ms = time.time_ns() // 1_000_000
    value = (unix_ms & 0xFFFF_FFFF_FFFF) << 80 | int.from_bytes(os.urandom(10))
    value = (value & ~_VERSION_MASK) | 0x7 << 76
    value = (value & ~_VARIANT_MASK) | 0x2 << 62
    return uuid.UUID(int=value)
