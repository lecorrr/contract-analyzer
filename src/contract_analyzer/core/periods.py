"""Periods of time written in contract text, in days."""

import re

# The extraction prompt asks for the same conversion: a month is 30 days. A year is taken as
# either 365 days or twelve such months.
DAYS_PER_UNIT: dict[str, tuple[int, ...]] = {
    "day": (1,),
    "week": (7,),
    "month": (30,),
    "year": (365, 360),
}
PERIOD = re.compile(
    r"(\d+)\s*\)?\s*(?:business\s+|calendar\s+|working\s+)?(day|week|month|year)s?\b",
    re.IGNORECASE,
)


def stated_days(text: str) -> set[int]:
    """Every period written with digits ("ninety (90) days", "3 months"), in days."""
    return {
        int(match.group(1)) * days
        for match in PERIOD.finditer(text)
        for days in DAYS_PER_UNIT[match.group(2).lower()]
    }
