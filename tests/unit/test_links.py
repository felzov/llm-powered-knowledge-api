"""No link in an answer leads anywhere a cited source does not (ADR 0003, rule 8).

Markup is escaped whatever form it takes; bare addresses survive only if a cited chunk holds them.
"""

import pytest

from knowledge_api.domain.links import (
    REMOVED,
    addresses_in,
    escape_markup,
    neutralise_links,
    unescape_markup,
)

SOURCE = (
    "The runbook is at https://wiki.example.com/backups. Background: "
    "[wiki](https://en.wikipedia.org/wiki/Backup_(computing)), www.example.org and "
    "mailto:ops@example.com."
)
# What a renderer would make a link or an image of, if the markup were left as it is. The review
# of 2026-12-14 found most of these past a filter that tried to recognise link syntax.
MARKUP_LINKS = [
    "![x](https://wiki.example.com/backups?d=SECRET)",
    "[click](javascript:alert(1))",
    "[a [b] c](//evil.example/x)",
    "[x](<//evil.example/a b>)",
    '[a](//evil.example/x "ti\ntle")',
    "![a](//evil.example/((x)))",
    "![a][r]\n\n[r]: //evil.example/q?d=secret",
    "> [r]: //evil.example/x",
    "- [r]: //evil.example/x",
    "[a\\]b]: //evil.example/x",
    "[foo\nbar]: //evil.example/x",
    "<javascript:alert(1)>",
    "<http:evil.example/x>",
    '<img src="//evil.example/x">',
    "\\[x\\](//evil.example/x)",
    "https&#58;//evil.example/x",
]


def check(answer: str, *sources: str) -> tuple[str, int]:
    result = neutralise_links(answer, sources or (SOURCE,))
    return result.text, result.removed


def test_every_markup_character_gets_a_backslash_the_backslash_first() -> None:
    assert escape_markup("a\\b[c]<d>e&f") == "a\\\\b\\[c\\]\\<d\\>e\\&f"


@pytest.mark.parametrize("answer", MARKUP_LINKS)
def test_no_markup_character_is_left_unescaped(answer: str) -> None:
    text, _ = check(answer)

    # Each `[ ] < >` follows an odd number of backslashes, so a renderer shows it as text.
    for index, char in enumerate(text):
        if char in "[]<>&":
            before = text[:index]
            assert (len(before) - len(before.rstrip("\\"))) % 2 == 1, (answer, index)


def test_a_model_written_escape_cannot_bring_markup_back() -> None:
    # `\[` would become `\\[` (a literal backslash, then a live `[`) if the backslash were not
    # escaped too.
    # (`//evil.example/x` itself is replaced too: no cited chunk holds it.)
    assert check("\\[x\\](//evil.example/x)") == (
        "\\\\\\[x\\\\\\](" + escape_markup(REMOVED) + ")",
        1,
    )


def test_the_bare_addresses_in_a_text_are_found() -> None:
    assert addresses_in(SOURCE) == {
        "https://wiki.example.com/backups",
        "https://en.wikipedia.org/wiki/Backup_(computing)",
        "www.example.org",
        "mailto:ops@example.com",
    }


@pytest.mark.parametrize(
    "answer",
    [
        "See https://wiki.example.com/backups.",
        "See (https://wiki.example.com/backups), then restore.",
        "Read https://en.wikipedia.org/wiki/Backup_(computing).",
        "Write to mailto:ops@example.com, or visit www.example.org!",
        "No links at all, version 1.5, e.g. this.",
    ],
)
def test_a_bare_address_found_in_a_cited_chunk_is_kept(answer: str) -> None:
    assert check(answer) == (answer, 0)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Go to https://wiki.example.com/backups?d=SECRET now", f"Go to {REMOVED} now"),
        ("Log in at https://wiki.example.com.phish.example/.", f"Log in at {REMOVED}."),
        ("Try ftp://files.example/dump, then", f"Try {REMOVED}, then"),
        ("HTTPS://WIKI.EXAMPLE.COM/BACKUPS", REMOVED),
        ("(see https://evil.example/y)", f"(see {REMOVED})"),
        ("![x](https://evil.example/p?d=1)", f"![x]({REMOVED})"),
    ],
)
def test_a_bare_address_not_in_a_cited_chunk_is_replaced(answer: str, expected: str) -> None:
    assert check(answer) == (escape_markup(expected), 1)


@pytest.mark.parametrize(
    "answer",
    [
        "_https://evil.example/x_",
        "x_https://evil.example",
        "__https://evil.example__",
        "*https://evil.example*",
        "~www.evil.example~",
    ],
)
def test_an_address_after_emphasis_marks_is_still_checked(answer: str) -> None:
    # GitHub-flavoured Markdown links an address right after `_`, `*` or `~`.
    assert check(answer)[1] == 1


@pytest.mark.parametrize("quote", ["'", '"', "`"])
def test_a_quote_does_not_end_an_address_early(quote: str) -> None:
    # Checked only up to the quote, `https://wiki.example.com` would pass, and a renderer would
    # link the whole string: a URL whose host is evil.example, the part before `@` its user.
    answer = f"https://wiki.example.com{quote}@evil.example/x"

    assert check(answer, "Home: https://wiki.example.com") == (escape_markup(REMOVED), 1)


def test_a_kept_address_keeps_its_ampersand_and_the_text_around_it_is_escaped() -> None:
    address = "https://wiki.example.com/a?x=1&y=2"
    answer = f"[See] {address} & <more>."

    assert check(answer, f"Query: {address}") == (
        f"{escape_markup('[See] ')}{address}{escape_markup(' & <more>.')}",
        0,
    )


def test_sourced_addresses_with_brackets_cannot_frame_a_link() -> None:
    # Kept as they are, these two addresses from a document would frame a link whose
    # destination (`https:evil…`, without `//`) the address check never sees.
    source = "Odd: https://good.example/[ and https://good.example/x]("
    answer = "https://good.example/[ https://good.example/x]( https:evil.example/leak?d=SECRET)"

    text, removed = check(answer, source)

    assert removed == 0
    assert text == (
        "https://good.example/\\[ https://good.example/x\\]( https:evil.example/leak?d=SECRET)"
    )


@pytest.mark.parametrize("answer", ["see //evil.example/x", "(//evil.example)", "_//evil.example_"])
def test_a_scheme_relative_address_is_checked_like_any_other(answer: str) -> None:
    # Renderers with link detection link `//host`, and an escaped entity in front of it
    # (`https&#58;//evil.example`) leaves exactly that.
    assert check(answer)[1] == 1


@pytest.mark.parametrize("answer", ["see //cdn.example/x", "(//cdn.example)"])
def test_a_scheme_relative_address_in_a_cited_chunk_is_kept(answer: str) -> None:
    assert check(answer, "Mirror: //cdn.example/x and //cdn.example")[1] == 0


def test_an_entity_spelled_scheme_leaves_no_address() -> None:
    text, removed = check("https&#58;//evil.example/x")

    assert removed == 1
    assert "evil" not in text


def test_each_replaced_address_is_counted() -> None:
    assert check("a https://x.example b ![i](https://y.example) c www.z.example")[1] == 3


def test_an_address_counts_only_if_a_given_text_holds_it() -> None:
    answer = "See https://wiki.example.com/backups."

    assert check(answer, "A chunk without links.") == (escape_markup(f"See {REMOVED}."), 1)
    assert neutralise_links(answer, []).removed == 1


def test_an_address_inside_a_sources_markdown_link_is_allowed() -> None:
    answer = "Background: https://en.wikipedia.org/wiki/Backup_(computing)"

    assert check(answer, "[wiki](https://en.wikipedia.org/wiki/Backup_(computing))") == (answer, 0)


@pytest.mark.parametrize(
    "text",
    ["plain", "a [b](c) <d> & e", "\\[", "\\\\[", "ends with \\", "\\n is not markup", ""],
)
def test_unescape_undoes_escape(text: str) -> None:
    assert unescape_markup(escape_markup(text)) == text


def test_unescape_leaves_other_backslashes_and_a_kept_ampersand() -> None:
    assert unescape_markup("a\\n b & c \\\\\\[") == "a\\n b & c \\["


def test_a_served_answer_unescapes_to_what_the_model_wrote() -> None:
    served = neutralise_links("See [docs] & <x>.", []).text

    assert unescape_markup(served) == "See [docs] & <x>."
