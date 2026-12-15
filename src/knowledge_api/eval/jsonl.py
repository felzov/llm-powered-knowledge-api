"""Strict JSON for hand-edited eval files (the golden set, the corpus manifest, its sources).

JSON Lines (one JSON object per line) or one JSON file. A blank line and a key repeated within
one object are errors, not skipped or overwritten, so a stray edit cannot hide or change an
entry. Messages name the line and the field, never a value.
"""

import json

from pydantic import ValidationError


class _RepeatedKeyError(Exception):
    pass


def _object_without_repeated_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    # `json.loads` keeps the last of two equal keys without a word, so a line with two
    # `category` keys would load as whichever came last.
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _RepeatedKeyError
        obj[key] = value
    return obj


def parse_line(line: str, line_no: int, error: type[ValueError]) -> object:
    """The line's JSON value; `error` with the line number if it is blank or not valid JSON."""
    if not line.strip():
        raise error(f"line {line_no}: blank line")
    try:
        return json.loads(line, object_pairs_hook=_object_without_repeated_keys)
    except json.JSONDecodeError as exc:
        raise error(f"line {line_no}, column {exc.colno}: not valid JSON ({exc.msg})") from None
    except _RepeatedKeyError:
        raise error(f"line {line_no}: a key appears twice in one object") from None


def parse_file(text: str, name: str, error: type[ValueError]) -> object:
    """A whole JSON file's value, by the same rules as one line: no key twice in one object."""
    try:
        return json.loads(text, object_pairs_hook=_object_without_repeated_keys)
    except json.JSONDecodeError as exc:
        raise error(
            f"{name}, line {exc.lineno}, column {exc.colno}: not valid JSON ({exc.msg})"
        ) from None
    except _RepeatedKeyError:
        raise error(f"{name}: a key appears twice in one object") from None


def describe(exc: ValidationError, whole: str = "entry") -> str:
    """Each error as `field: message`; `whole` names an error about the object itself."""
    # Field location and message only, never `input`: the message must not carry the file's text.
    return "; ".join(
        f"{'.'.join(str(part) for part in error['loc']) or whole}: {error['msg']}"
        for error in exc.errors()
    )
