"""No link in an answer leads anywhere a cited source does not (ADR 0003, rule 8).

A model can be talked into writing a link by text in a document, or invent one: a link to a
look-alike site, or an image whose address carries data from the answer to someone's server once
a client renders it. Two steps keep that out:

1. **Markup is escaped.** Every `\\`, `[`, `]`, `<`, `>` and `&` in the answer gets a
   backslash, so a Markdown renderer shows them as text: no inline link or image, reference,
   autolink, HTML tag or entity can form, whatever syntax the model used. This does not depend
   on recognising each form of link (CommonMark has many), which is why it replaced a filter
   that tried to (2026-12-14).
   The backslash itself is escaped first: otherwise a `\\[` the model wrote would become an
   escaped backslash followed by a live `[`.
2. **Bare addresses must come from a cited chunk.** Renderers that link bare addresses
   (GitHub-flavoured Markdown does) would still make `https://…` clickable, so an address (a
   scheme and `//`, `mailto:`, `www.`, or a scheme-relative `//host`) is kept only if one of the
   cited chunks holds the same address, compared exactly (one that differs in case is removed);
   any other becomes `[link removed]`. An address runs to whitespace or `<`; trailing
   punctuation (`.`, `,`, quotes, a `)` without its `(`) is not part of it. A kept address
   keeps its `&` unescaped, so a query string still leads where the source's does; its other
   markup characters are escaped like the rest (an address with brackets may then render with
   a backslash, which is rare and safe).

The cost: an answer cannot carry a working Markdown link, even to a sourced address, and a client
that shows the text without rendering it shows the backslashes. Known limits: renderers that
link bare e-mail addresses (`ops@example.com`) or other schemes without `//` (`xmpp:ops@…`)
still do, which leads nowhere by itself; an address without a scheme (`example.com/x`) is left
as text, which a renderer that guesses links might link.
"""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

REMOVED: Final = "[link removed]"
# Backslash first, so the backslashes added for the others are not doubled. `&` too, so an
# entity (`&#58;` for a colon) cannot spell an address a renderer might decode and link.
_MARKUP: Final = ("\\", "[", "]", "<", ">", "&")
# An address runs to whitespace or `<`, as GitHub-flavoured Markdown reads it: stopping earlier
# (at a quote) would check `https://good.example` and leave `'@evil.example` after it, which a
# renderer links as one address whose host is evil.example. It is skipped only right after a
# letter or digit; GFM starts one after `_`, `*`, `~` or `(`, and removing too much is safe.
# A scheme-relative `//host/…` counts too: renderers with link detection (linkify) link it.
_BARE: Final = re.compile(
    r"(?<![A-Za-z0-9])(?:[A-Za-z][A-Za-z0-9+.-]*://|mailto:|www\.|//)[^\s<]+",
    re.IGNORECASE,
)
_TRAILING: Final = ".,;:!?)]}'\""


@dataclass(frozen=True, slots=True)
class LinkCheck:
    text: str
    removed: int


def _address(found: str) -> str:
    """A bare address without the punctuation that ends the sentence around it."""
    address = found
    while address and address[-1] in _TRAILING:
        # A closing parenthesis that pairs with one inside the address belongs to it
        # (`https://en.wikipedia.org/wiki/Foo_(bar)`); an unpaired one closes the sentence.
        if address[-1] == ")" and address.count("(") >= address.count(")"):
            break
        address = address[:-1]
    return address


def addresses_in(text: str) -> set[str]:
    """Every bare address in `text`, by the rules above."""
    return {_address(match.group(0)) for match in _BARE.finditer(text)} - {""}


def escape_markup(text: str, *, keep: str = "") -> str:
    """`text` with a backslash before every markup character not in `keep`."""
    for char in _MARKUP:
        if char not in keep:
            text = text.replace(char, "\\" + char)
    return text


_ESCAPED: Final = re.compile(r"\\([\\\[\]<>&])")


def unescape_markup(text: str) -> str:
    """`text` with the backslashes `escape_markup` added taken out again.

    For reading a served answer as the model wrote it (the eval matches key facts this way). A
    backslash before any other character is left alone, as `escape_markup` never adds one there.
    Read left to right, so `\\\\[` (an escaped backslash, then an escaped `[`) gives `\\[`.
    """
    return _ESCAPED.sub(r"\1", text)


def neutralise_links(answer: str, cited_texts: Iterable[str]) -> LinkCheck:
    """`answer` with unsourced bare addresses replaced and all markup escaped."""
    allowed: set[str] = set()
    for text in cited_texts:
        allowed |= addresses_in(text)
    parts: list[str] = []
    removed = 0
    position = 0
    for match in _BARE.finditer(answer):
        address = _address(match.group(0))
        parts.append(escape_markup(answer[position : match.start()]))
        if address in allowed:
            # Escaped except for `&`: escaping that would change the address a renderer links
            # (a query string's `&` would become `\&`), and on its own it builds no markup.
            # Brackets and backslashes are escaped even here: two sourced addresses holding
            # `[` and `](` could otherwise frame a link to a destination nothing checked.
            parts.append(escape_markup(address, keep="&"))
        else:
            parts.append(escape_markup(REMOVED))
            removed += 1
        position = match.start() + len(address)
    parts.append(escape_markup(answer[position:]))
    return LinkCheck(text="".join(parts), removed=removed)
