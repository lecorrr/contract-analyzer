from collections.abc import Callable
from datetime import date

from contract_analyzer.core.errors import InvalidInputError
from contract_analyzer.core.terms import FIELD_SPECS, FieldKind


def validate_correction(field: str, value: object) -> object:
    """Check a reviewer's correction against the field's type; returns the value to store."""
    kind = _KINDS.get(field)
    if kind is None:
        raise InvalidInputError(f"unknown field {field!r}")
    if value is None:
        if kind in (FieldKind.PARTIES, FieldKind.CLAUSE):
            raise InvalidInputError(f"{field} cannot be null")
        return None
    return _VALIDATORS[kind](field, value)


def _parties(field: str, value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(n, str) and n.strip() for n in value):
        raise InvalidInputError(f"{field} must be a list of names")
    return [name.strip() for name in value]


def _date(field: str, value: object) -> str:
    message = f"{field} must be a YYYY-MM-DD string"
    if not isinstance(value, str):
        raise InvalidInputError(message)
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError as e:
        raise InvalidInputError(message) from e


def _place(field: str, value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise InvalidInputError(f"{field} must be a non-empty string")
    return " ".join(value.split())


def _days(field: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise InvalidInputError(f"{field} must be a whole number of days")
    return value


def _clause(field: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise InvalidInputError(f"{field} must be true or false")
    return value


_KINDS = {spec.name: spec.kind for spec in FIELD_SPECS}
_VALIDATORS: dict[FieldKind, Callable[[str, object], object]] = {
    FieldKind.PARTIES: _parties,
    FieldKind.DATE: _date,
    FieldKind.PLACE: _place,
    FieldKind.DAYS: _days,
    FieldKind.CLAUSE: _clause,
}
