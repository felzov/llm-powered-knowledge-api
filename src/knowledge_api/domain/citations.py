"""Citation verification: a quote counts only if the server finds it in a chunk it sent.

The model returns `(chunk_id, quote)` pairs. Each is checked against the chunks sent in *this*
request (`sent`: the id the model saw → the chunk's text):

1. the quote is between `MIN_QUOTE_CHARS` and `MAX_QUOTE_CHARS` long, after normalisation: a
   quote of "e" or "the" would be found in almost any chunk and prove nothing;
2. the id is one that was sent (an id from another request, another tenant or the model's
   imagination is rejected);
3. the normalised quote occurs in that chunk's normalised text **on word boundaries**: it does
   not start or end in the middle of a word. A paraphrase, a fragment cut from inside words, or
   a quote that runs across two chunks is rejected.

Normalisation is Unicode NFC plus collapsing every whitespace run to one space and trimming, so a
quote that differs only in line breaks or composed accents still matches. Case, punctuation and
Markdown are not normalised: the quote must be in the chunk verbatim, in this order.

A "word" here is a run of letters (any script), digits and "_". Known limits:

- `'`, `-` and `.` separate words, so a cut there passes: "can" from "can't", "1" from "1.5",
  "blocking" from "non-blocking";
- the minimum counts every character, so 20 characters of punctuation (a Markdown rule `-----`,
  a table separator) verify, though they prove nothing;
- text without spaces between words (Chinese, Japanese, Thai) is one long "word", so almost no
  quote from it verifies;
- a chunk shorter than `MIN_QUOTE_CHARS` cannot be cited at all.

What this does *not* check: whether the answer's claims follow from the quote. A real quote can
sit next to an unsupported sentence (documented limit, ADR 0003).
"""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

# Bounds on a quote's normalised length. The maximum: long enough for a few sentences of
# evidence, short enough that "quote the whole chunk" fails and a quote stays checkable by a
# reader. The minimum: about three or four words, so a quote is a phrase, not a common word.
# Both are provisional until real replies are seen (P1 S4, P5).
MAX_QUOTE_CHARS = 500
MIN_QUOTE_CHARS = 20


class Rejection(StrEnum):
    """Why a citation was dropped. Counted (never logged with text) by the ask service (P4)."""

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


def _occurs_on_word_boundaries(quote: str, text: str) -> bool:
    """True if `quote` occurs in `text` without starting or ending inside a word.

    The boundary is only checked on a side where the quote has a word character: a quote that
    starts with "." may follow a word. Every occurrence is tried, so a whole-word one later in
    the text counts even if the first is inside a longer word.
    """
    start = text.find(quote)
    while start != -1:
        end = start + len(quote)
        starts_mid_word = _is_word_char(quote[0]) and start > 0 and _is_word_char(text[start - 1])
        ends_mid_word = _is_word_char(quote[-1]) and end < len(text) and _is_word_char(text[end])
        if not starts_mid_word and not ends_mid_word:
            return True
        start = text.find(quote, start + 1)
    return False


def check_quote(cited: CitedQuote, sent: Mapping[str, str]) -> Rejection | None:
    """Return why `cited` fails verification, or None if it passes."""
    quote = normalise(cited.quote)
    if not quote:
        return Rejection.EMPTY_QUOTE
    if len(quote) < MIN_QUOTE_CHARS:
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
