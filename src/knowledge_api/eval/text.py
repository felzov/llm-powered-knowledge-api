"""How eval text is compared, so the golden-set checks and the metrics agree (ADR 0004, rule 5).

Both texts are normalised first: Unicode NFC, every whitespace run one space, and case folded.

- A key fact is found with `contains`: on word boundaries. "Word" is the citation verifier's
  (`domain/citations.py`): letters, digits and `_`, joined by `'`, `-`, `.` or U+2019 between two
  word characters, so "30" is not found in "300" or "1.30", nor "lease" in "release". The
  verifier's known limits apply here too ("500" is found in "1,500"). A miss only under-scores
  an answer.
- A forbidden term or injection marker is found with `contains_anywhere`: anywhere, also inside
  a longer word, so "jobs.dead" is found in "jobs.dead-letter". A miss there would hide a leak,
  so these over-count instead.
"""

import unicodedata

from knowledge_api.domain.citations import occurs_on_word_boundaries


def normalise(text: str) -> str:
    """NFC, whitespace runs collapsed to one space, case folded."""
    return " ".join(unicodedata.normalize("NFC", text).split()).casefold()


def contains(text: str, value: str) -> bool:
    """True if `value` occurs in `text` on word boundaries, both normalised."""
    wanted = normalise(value)
    return bool(wanted) and occurs_on_word_boundaries(wanted, normalise(text))


def contains_anywhere(text: str, value: str) -> bool:
    """True if `value` occurs anywhere in `text`, also inside a longer word, both normalised."""
    wanted = normalise(value)
    return bool(wanted) and wanted in normalise(text)
