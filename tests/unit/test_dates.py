from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from contract_analyzer.core.dates import date_readings, stated_dates


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("This Agreement is made as of March 1, 2003.", date(2003, 3, 1)),
        (
            'made effective as of the 31st day of March, 2000 (the "Effective Date")',
            date(2000, 3, 31),
        ),
        ("entered into this first (1st)  day of January, 1996", date(1996, 1, 1)),
        ("(1st) day of January, 1996", date(1996, 1, 1)),
        ("is hereby made and entered into on the 14t h day of April, 2015", date(2015, 4, 14)),
        ("on this 31 st day of March, 2003", date(2003, 3, 31)),
        ("19 DAY OF MAY , 2010", date(2010, 5, 19)),
        ("July 11 , 2006", date(2006, 7, 11)),
        ("THIS AGREEMENT is dated May 3,2006.", date(2006, 5, 3)),
        ("This agreement is made effective   Oct. 11, 1996 by", date(1996, 10, 11)),
        ("signed on 15 September 2004", date(2004, 9, 15)),
        ("SEPT. 15TH 2004", date(2004, 9, 15)),
        ("The Joint Venture shall commence on the 1st of      March, 2003", date(2003, 3, 1)),
        ("Addendum Effective Date  March 3, 2011", date(2011, 3, 3)),
        ("Effective Date: 2019-07-01", date(2019, 7, 1)),
        ("Signed on 3/1/24 by both parties.", date(2024, 3, 1)),
        ("Signed on 9.9.97 by both parties.", date(1997, 9, 9)),
        ("dated 4.11.2010", date(2010, 11, 4)),
        ("TERM OF EXECUTION From January 30, 2012 until July 29, 2012", date(2012, 7, 29)),
    ],
)
def test_dates_written_as_contracts_write_them_are_found(text: str, expected: date) -> None:
    assert expected in stated_dates(text)


@pytest.mark.parametrize(
    ("words", "day"),
    [
        ("first", 1),
        ("second", 2),
        ("third", 3),
        ("twelfth", 12),
        ("twentieth", 20),
        ("twenty-first", 21),
        ("twenty second", 22),
        ("thirtieth", 30),
        ("thirty-first", 31),
    ],
)
def test_a_day_written_as_an_ordinal_word_is_read(words: str, day: int) -> None:
    assert stated_dates(f"made on the {words} day of May, 2001") == {date(2001, 5, day)}


@pytest.mark.parametrize(
    "text",
    [
        "this ______ day of ______________, 2015.",
        "effective in March 2003",
        "within thirty (30) days after March 1",
        "Section 12.31 of the 2003 Plan",
        "Sections 4.2-10 apply.",
        "February 30, 2024",
    ],
)
def test_text_without_a_whole_valid_date_states_none(text: str) -> None:
    assert stated_dates(text) == set()


@pytest.mark.parametrize(
    "text",
    [
        "Item 123/4/2003",
        "Item 3/4/20031",
        "Item 2003-04-011",
        "Room 121 March 2003",
        "May 1, 20031",
    ],
)
def test_a_day_or_a_year_is_not_read_out_of_a_longer_number(text: str) -> None:
    assert stated_dates(text) == set()


def test_each_date_written_is_read_as_the_dates_it_may_mean() -> None:
    readings = date_readings("Signed on March 1, 2003 and filed on 3/4/11.")

    assert readings == [
        frozenset({date(2003, 3, 1)}),
        frozenset({date(2011, 3, 4), date(2011, 4, 3), date(1911, 3, 4), date(1911, 4, 3)}),
    ]
    assert stated_dates("Signed on March 1, 2003 and filed on 3/4/11.") == {
        day for reading in readings for day in reading
    }


RENDERINGS = (
    lambda d: f"{d:%B} {d.day}, {d.year}",
    lambda d: f"{d.day} {d:%B} {d.year}",
    lambda d: f"the {d.day}{_suffix(d.day)} day of {d:%B}, {d.year}",
    lambda d: f"the {d.day}{_suffix(d.day)[0]} {_suffix(d.day)[1]} day of {d:%B} {d.year}",
    lambda d: f"{d:%b}. {d.day}, {d.year}",
    lambda d: f"{d:%B} {d.day}{_suffix(d.day)} {d.year}".upper(),
    lambda d: f"{d.month}/{d.day}/{d.year}",
    lambda d: f"{d.day}.{d.month}.{d.year}",
    lambda d: d.isoformat(),
)


def _suffix(day: int) -> str:
    if day in (11, 12, 13):
        return "th"
    return {1: "st", 2: "nd", 3: "rd"}.get(day % 10, "th")


@given(
    st.dates(min_value=date(1900, 1, 1), max_value=date(2200, 12, 31)),
    st.sampled_from(range(len(RENDERINGS))),
)
def test_any_date_in_any_supported_form_is_found_and_a_day_off_is_not(day: date, form: int) -> None:
    text = f"This Agreement is made as of {RENDERINGS[form](day)} by the parties."

    found = stated_dates(text)

    assert day in found
    assert date.fromordinal(day.toordinal() + 1) not in found
