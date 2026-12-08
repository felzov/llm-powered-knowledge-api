"""Citation verification: a quote counts only if the server finds it in a chunk it sent.

The model returns `(chunk_id, quote)` pairs. Each is checked against the chunks sent in *this*
request (`sent`: the id the model saw → the chunk's text):

1. the quote has at least `MIN_QUOTE_WORD_CHARS` letters or digits and at most
   `MAX_QUOTE_CHARS` characters, after normalisation: a quote of "e", "the" or a line of dashes
   would be found in almost any chunk and prove nothing;
2. the id is one that was sent (an id from another request, another tenant or the model's
   imagination is rejected);
3. the normalised quote occurs in that chunk's normalised text **on word boundaries**: it does
   not start or end in the middle of a word. A paraphrase, a fragment cut from inside words, or
   a quote that runs across two chunks is rejected.

Normalisation is Unicode NFC plus collapsing every whitespace run to one space and trimming, so a
quote that differs only in line breaks or composed accents still matches. Case, punctuation and
Markdown are not normalised: the quote must be in the chunk verbatim, in this order.

A "word" here is a run of letters, digits and "_", joined by `'`, `-`, `.` or the curly
apostrophe U+2019 when that character has a word character on both sides: "can't",
"non-blocking" and "1.5" are one word each, so "can", "blocking" or "5 seconds" cut from them is
rejected. Known limits:

- other characters inside numbers and words are not joiners, so a cut there still passes and
  can change the meaning: "500" from "1,500", "2" from "1/2", "30" from "10:30", "5" from "-5"
  (a sign after a space) or from a range written with an en dash, "blocking" from
  "non-blocking" written with the non-breaking hyphen U+2011;
- a sentence that ends in "." with no space before the next one ("done.Next") is one word;
- combining marks (Hindi vowel signs, Arabic vowel marks) are neither word characters nor
  counted towards the minimum, so a quote can end between a letter and its mark;
- text without spaces between words (Chinese, Japanese, Thai) is one long "word", so almost no
  quote from it verifies;
- a chunk with fewer than `MIN_QUOTE_WORD_CHARS` letters and digits cannot be cited at all.

What this does *not* check: whether the answer's claims follow from the quote. A real quote can
sit next to an unsupported sentence (documented limit, ADR 0003).
"""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

# Bounds on a quote. The maximum (characters, after normalisation): long enough for a few
# sentences of evidence, short enough that "quote the whole chunk" fails and a quote stays
# checkable by a reader. The minimum (letters and digits only, so punctuation and spaces cannot
# fill it): about three or four words, so a quote is a phrase, not a common word. Both are
# provisional until the eval has run on real replies (phase 5).
MAX_QUOTE_CHARS = 500
MIN_QUOTE_WORD_CHARS = 16

# Characters that join two words into one when both neighbours are word characters.
_JOINERS = frozenset("'\u2019-.")


class Rejection(StrEnum):
    """Why a citation was dropped. Counted (never logged with text) by the ask service (phase 4)."""

    EMPTY_QUOTE = "empty_quote"
    QUOTE_TOO_SHORT = "quote_too_short"
    QUOTE_TOO_LONG = "quote_too_long"
    UNKNOWN_CHUNK = "unknown_chunk"
    NOT_IN_CHUNK = "not_in_chunk"


@dataclass(frozen=True, slots=True)
class CitedQuote:
    """A citation as the model returned it, before verification."""

    chunk_id: str
    quote: str


@dataclass(frozen=True, slots=True)
class Verification:
    verified: tuple[CitedQuote, ...]
    rejected: tuple[Rejection, ...]


def normalise(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _is_word_char(char: str) -> bool:
    # Letters (any script, accented included), digits and "_", as in a regex `\w`.
    return char.isalnum() or char == "_"


def _is_joined(text: str, index: int) -> bool:
    """True if `text[index]` is a joiner with a word character on both sides ("can't")."""
    return (
        0 < index < len(text) - 1
        and text[index] in _JOINERS
        and _is_word_char(text[index - 1])
        and _is_word_char(text[index + 1])
    )


def _cuts_a_word(text: str, index: int) -> bool:
    """True if a cut between `text[index - 1]` and `text[index]` splits a word."""
    if index <= 0 or index >= len(text):
        return False
    before, after = text[index - 1], text[index]
    if _is_word_char(before) and _is_word_char(after):
        return True
    return _is_joined(text, index) or _is_joined(text, index - 1)


def _occurs_on_word_boundaries(quote: str, text: str) -> bool:
    """True if `quote` occurs in `text` without starting or ending inside a word.

    Every occurrence is tried, so a whole-word one later in the text counts even if the first is
    inside a longer word.
    """
    start = text.find(quote)
    while start != -1:
        if not _cuts_a_word(text, start) and not _cuts_a_word(text, start + len(quote)):
            return True
        start = text.find(quote, start + 1)
    return False


def check_quote(cited: CitedQuote, sent: Mapping[str, str]) -> Rejection | None:
    """Return why `cited` fails verification, or None if it passes."""
    quote = normalise(cited.quote)
    if not quote:
        return Rejection.EMPTY_QUOTE
    if sum(char.isalnum() for char in quote) < MIN_QUOTE_WORD_CHARS:
        return Rejection.QUOTE_TOO_SHORT
    if len(quote) > MAX_QUOTE_CHARS:
        return Rejection.QUOTE_TOO_LONG
    chunk_text = sent.get(cited.chunk_id)
    if chunk_text is None:
        return Rejection.UNKNOWN_CHUNK
    if not _occurs_on_word_boundaries(quote, normalise(chunk_text)):
        return Rejection.NOT_IN_CHUNK
    return None


def verify_quotes(cited: Iterable[CitedQuote], sent: Mapping[str, str]) -> Verification:
    """Split the model's citations into verified ones (in reply order) and rejection reasons.

    A verified quote is returned normalised: that is the text that was found in the chunk.
    """
    verified: list[CitedQuote] = []
    rejected: list[Rejection] = []
    for item in cited:
        rejection = check_quote(item, sent)
        if rejection is None:
            verified.append(CitedQuote(chunk_id=item.chunk_id, quote=normalise(item.quote)))
        else:
            rejected.append(rejection)
    return Verification(verified=tuple(verified), rejected=tuple(rejected))
