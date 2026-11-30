"""Calendar dates written in contract text."""

import re
from collections.abc import Iterator
from datetime import date

_MONTHS = "january february march april may june july august september october november december"
_MONTH_NUMBERS = {name[:3]: number for number, name in enumerate(_MONTHS.split(), start=1)}
# A day written as a word; "twenty" and "thirty" only start one: "twenty-first".
_DAY_WORDS = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "twenty": 20,
    "thirty": 30,
}
_TENS = ("twenty", "thirty")
_TENS_WORDS = "|".join(_TENS)
_UNIT_WORDS = "|".join(word for word, day in _DAY_WORDS.items() if day < 10)
_WHOLE_WORDS = "|".join(word for word in _DAY_WORDS if word not in _TENS)
# Text taken from a PDF may split a superscript suffix: "14t h", "1 st".
_SUFFIX = r"\s?(?:s\s?t|n\s?d|r\s?d|t\s?h)"
# "1", "1st", "(1st)" as in "first (1st) day", or a word: "twenty-first".
_DAY = (
    rf"(?:\b(?P<day>\d{{1,2}})(?:{_SUFFIX})?\b\)?"
    rf"|\b(?P<day_word>(?:{_TENS_WORDS})[\s-]+(?:{_UNIT_WORDS})|{_WHOLE_WORDS})\b)"
)
_MONTH = (
    r"\b(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?"
    r"|aug(?:ust)?|sep(?:t|tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\b\.?"
)
_YEAR = r"(?P<year>\d{4})(?!\d)"
# "March 1, 2003", "Oct. 11 1996"; "the 1st day of March, 2003", "1 March 2003".
_MONTH_FIRST = re.compile(rf"{_MONTH}\s*{_DAY}\s*,?\s*{_YEAR}", re.IGNORECASE)
_DAY_FIRST = re.compile(rf"{_DAY}\s+(?:day\s+)?(?:of\s+)?{_MONTH}\s*,?\s*{_YEAR}", re.IGNORECASE)
# "3/1/2003", "9.9.97", "2003-03-01". A contract does not say whether 3/1 is March 1 or
# January 3, so both are read.
_NUMERIC = re.compile(r"(?<!\d)(\d{1,2})([/.-])(\d{1,2})\2(\d{4}|\d{2})(?!\d)")
_YEAR_FIRST = re.compile(r"(?<!\d)(\d{4})([/.-])(\d{1,2})\2(\d{1,2})(?!\d)")


def date_readings(text: str) -> list[frozenset[date]]:
    """Each whole date written in the text, with day, month and year, as the dates it may mean.

    A date written with the month's name means one. A numeric date may mean several: 3/1/03
    is March 1 or January 3, of 1903 or of 2003, since the text does not say which.
    """
    readings = (
        frozenset(day for day in map(_valid_date, parts) if day is not None)
        for parts in _date_parts(text)
    )
    return [reading for reading in readings if reading]


def stated_dates(text: str) -> set[date]:
    """Every date that a whole date written in the text may mean."""
    return {day for reading in date_readings(text) for day in reading}


def _date_parts(text: str) -> Iterator[list[tuple[int, int, int]]]:
    """(year, month, day) for each date written in the text, several for a numeric one."""
    for pattern in (_MONTH_FIRST, _DAY_FIRST):
        for match in pattern.finditer(text):
            month = _MONTH_NUMBERS[match["month"][:3].lower()]
            yield [(int(match["year"]), month, _day_number(match))]
    for first, _, second, year in _NUMERIC.findall(text):
        orders = ((int(first), int(second)), (int(second), int(first)))
        yield [(full_year, month, day) for full_year in _full_years(year) for month, day in orders]
    for year, _, month, day in _YEAR_FIRST.findall(text):
        yield [(int(year), int(month), int(day))]


def _day_number(match: re.Match[str]) -> int:
    if match["day"] is not None:
        return int(match["day"])
    return sum(_DAY_WORDS[word] for word in re.split(r"[\s-]+", match["day_word"].lower()))


def _full_years(year: str) -> tuple[int, ...]:
    if len(year) == 4:
        return (int(year),)
    return (1900 + int(year), 2000 + int(year))


def _valid_date(parts: tuple[int, int, int]) -> date | None:
    try:
        return date(*parts)
    except ValueError:  # February 30, a 13th month
        return None
