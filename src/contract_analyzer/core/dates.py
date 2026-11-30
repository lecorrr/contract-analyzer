"""Calendar dates written in contract text."""

import re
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


def stated_dates(text: str) -> set[date]:
    """Every whole date written in the text, with its day, month and year.

    A numeric date may mean several: 3/1/03 is read as March 1 and as January 3, of 1903
    and of 2003. The set holds each of them.
    """
    parts = [
        (int(match["year"]), _MONTH_NUMBERS[match["month"][:3].lower()], _day_number(match))
        for pattern in (_MONTH_FIRST, _DAY_FIRST)
        for match in pattern.finditer(text)
    ]
    for first, _, second, year in _NUMERIC.findall(text):
        for full_year in _full_years(year):
            parts += [(full_year, int(first), int(second)), (full_year, int(second), int(first))]
    parts += [
        (int(year), int(month), int(day)) for year, _, month, day in _YEAR_FIRST.findall(text)
    ]
    return {day for day in map(_valid_date, parts) if day is not None}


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
