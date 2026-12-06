"""Citation verification: a quote counts only if the server finds it in a chunk it sent.

The model returns `(chunk_id, quote)` pairs. Each is checked against the chunks sent in *this*
request (`sent`: the id the model saw → the chunk's text):

1. the quote is not empty and not longer than `MAX_QUOTE_CHARS`, after normalisation;
2. the id is one that was sent (an id from another request, another tenant or the model's
   imagination is rejected);
3. the normalised quote is a substring of that chunk's normalised text. A paraphrase, or a quote
   that runs across two chunks, is not.

Normalisation is Unicode NFC plus collapsing every whitespace run to one space and trimming, so a
quote that differs only in line breaks or composed accents still matches. Case and punctuation
are not normalised: "verified" means the words are in the chunk, in that order.

What this does *not* check: whether the answer's claims follow from the quote. A real quote can
sit next to an unsupported sentence (documented limit, ADR 0003).
"""

import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum

# Long enough for a few sentences of evidence, short enough that "quote the whole chunk" fails
# and a quote stays checkable by a reader. Provisional until real replies are seen (P1 S4, P5).
MAX_QUOTE_CHARS = 500


class Rejection(StrEnum):
    """Why a citation was dropped. Counted (never logged with text) by the ask service (P4)."""

    EMPTY_QUOTE = "empty_quote"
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


def check_quote(cited: CitedQuote, sent: Mapping[str, str]) -> Rejection | None:
    """Return why `cited` fails verification, or None if it passes."""
    quote = normalise(cited.quote)
    if not quote:
        return Rejection.EMPTY_QUOTE
    if len(quote) > MAX_QUOTE_CHARS:
        return Rejection.QUOTE_TOO_LONG
    chunk_text = sent.get(cited.chunk_id)
    if chunk_text is None:
        return Rejection.UNKNOWN_CHUNK
    if quote not in normalise(chunk_text):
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
