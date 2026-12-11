"""The chunker: heading paths, fences, size cuts, and offsets that always point into the text."""

import random
import time
from dataclasses import dataclass

import pytest

from knowledge_api.domain.chunking import CHUNK_MAX_CHARS, Chunk, chunk_document

MD = "text/markdown"
PLAIN = "text/plain"


def paths(chunks: list[Chunk]) -> list[tuple[str, ...]]:
    return [chunk.heading_path for chunk in chunks]


def texts(chunks: list[Chunk]) -> list[str]:
    return [chunk.text for chunk in chunks]


def test_each_section_is_a_chunk_under_the_headings_it_sits_in() -> None:
    doc = (
        "# Guide\n\nIntro.\n\n"
        "## Install\n\nSteps.\n\n"
        "### Linux\n\nUse apt.\n\n"
        "#### Old releases\n\nUse the archive.\n\n"
        "## Use\n\nRun it.\n"
    )

    chunks = chunk_document(doc, MD)

    assert paths(chunks) == [
        ("Guide",),
        ("Guide", "Install"),
        ("Guide", "Install", "Linux"),
        ("Guide", "Install", "Linux", "Old releases"),
        ("Guide", "Use"),
    ]
    assert texts(chunks) == [
        "# Guide\n\nIntro.\n\n",
        "## Install\n\nSteps.\n\n",
        "### Linux\n\nUse apt.\n\n",
        "#### Old releases\n\nUse the archive.\n\n",
        "## Use\n\nRun it.\n",
    ]
    assert [chunk.ordinal for chunk in chunks] == [0, 1, 2, 3, 4]


def test_text_before_the_first_heading_has_an_empty_path() -> None:
    chunks = chunk_document("Preamble line.\n\n# Title\n\nBody.\n", MD)

    assert paths(chunks) == [(), ("Title",)]
    assert texts(chunks) == ["Preamble line.\n\n", "# Title\n\nBody.\n"]


def test_a_second_h1_starts_a_new_path_and_a_skipped_level_is_not_invented() -> None:
    doc = "# One\n\n### Deep\n\nx\n\n# Two\n\n## Sub\n\ny\n"

    assert paths(chunk_document(doc, MD)) == [
        ("One",),
        ("One", "Deep"),
        ("Two",),
        ("Two", "Sub"),
    ]


@pytest.mark.parametrize(
    ("line", "title"),
    [
        ("# Title", "Title"),
        ("#\tTabbed", "Tabbed"),
        ("   # Three spaces", "Three spaces"),
        ("# Closed ##", "Closed"),
        ("# Closed #   ", "Closed"),
        ("# Hash#tag", "Hash#tag"),
        ("# C#", "C#"),
        ("# `code` and **bold**", "`code` and **bold**"),
        ("#", ""),
        ("# #", ""),
        ("###### Six", "Six"),
    ],
)
def test_what_counts_as_a_heading_and_its_title(line: str, title: str) -> None:
    chunks = chunk_document(f"Before.\n\n{line}\nAfter.\n", MD)

    assert paths(chunks) == [(), (title,)]


@pytest.mark.parametrize(
    "line",
    ["#NoSpace", "####### Seven", "    # Four spaces is code", "\\# Escaped", "> # Quoted"],
)
def test_what_is_not_a_heading(line: str) -> None:
    chunks = chunk_document(f"# Title\n\n{line}\n", MD)

    assert paths(chunks) == [("Title",)]


@pytest.mark.parametrize(
    ("fence", "close"),
    [
        ("```", "```"),
        ("~~~", "~~~"),
        ("````", "````"),
        ("```python", "```"),
        ("~~~ text", "~~~"),
        ("~~~ a`b", "~~~"),  # backticks are allowed in a tilde fence's info string
        ("  ```", "   ```"),  # up to three spaces of indent, on either line
        ("   ~~~", "~~~"),
    ],
)
def test_a_hash_line_inside_a_fence_is_not_a_heading(fence: str, close: str) -> None:
    code = f"# Title\n\n{fence}\n# comment\n## also a comment\n{close}\n\nAfter.\n"
    # The heading after the fence counts again: the fence was closed.
    doc = code + "## Next\n"

    chunks = chunk_document(doc, MD)

    assert paths(chunks) == [("Title",), ("Title", "Next")]
    assert texts(chunks) == [code, "## Next\n"]


@pytest.mark.parametrize(
    ("opening", "not_closing"),
    [
        ("```", "~~~"),  # the other character
        ("~~~", "```"),
        ("````", "```"),  # shorter than the opening
        ("```", "``` trailing text"),  # a closing line holds only the fence
        ("```", "    ```"),  # indented four spaces
    ],
)
def test_a_fence_closes_only_with_enough_of_the_same_character(
    opening: str, not_closing: str
) -> None:
    doc = f"# Title\n\n{opening}\n{not_closing}\n# still code\n{opening}\n\n## Next\n\nText.\n"

    assert paths(chunk_document(doc, MD)) == [("Title",), ("Title", "Next")]


@pytest.mark.parametrize("closing", ["`````", "```   ", "```\t"])
def test_a_longer_closing_fence_or_one_with_trailing_blanks_closes(closing: str) -> None:
    doc = f"# Title\n\n```\ncode\n{closing}\n\n## Next\n"

    assert paths(chunk_document(doc, MD)) == [("Title",), ("Title", "Next")]


def test_four_spaces_before_a_fence_make_it_indented_code_not_a_fence() -> None:
    doc = "# Title\n\n    ```\n# Next\n\nText.\n"

    assert paths(chunk_document(doc, MD)) == [("Title",), ("Next",)]


def test_a_fence_in_a_list_item_is_not_seen_a_known_limit() -> None:
    # Lists are not parsed: the `#` line inside this fence counts as a heading. Pinned so that
    # a change to this shows up here.
    doc = "# T\n\n- ```sh\n  # install deps\n  ```\n"

    assert paths(chunk_document(doc, MD)) == [("T",), ("install deps",)]


def test_an_underlined_heading_is_ordinary_text() -> None:
    doc = "# Title\n\nSubtitle\n========\n\nText.\n"

    assert paths(chunk_document(doc, MD)) == [("Title",)]


def test_a_byte_order_mark_does_not_hide_the_first_heading() -> None:
    doc = "\ufeff# Title\n\n## Sub\n\nBody.\n"

    chunks = chunk_document(doc, MD)

    assert paths(chunks) == [("Title",), ("Title", "Sub")]
    # It is not removed from the text: the offsets still index the text as stored.
    assert texts(chunk_document("\ufeff\r\n# a\r\nx", MD)) == ["# a\r\nx"]
    assert chunks[0].char_start == 0
    assert chunks[0].text.startswith("\ufeff# Title")


def test_a_very_long_heading_line_is_read_in_linear_time() -> None:
    # Spaces inside a title once made stripping its closing hashes quadratic: about 10 s for
    # this line, and hours for one near the upload limit. Linear, it takes milliseconds.
    doc = "# a" + " " * 50_000 + "b #\n"

    started = time.perf_counter()
    chunks = chunk_document(doc, MD)

    assert time.perf_counter() - started < 1.0
    assert chunks[0].heading_path == ("a" + " " * 50_000 + "b",)


def test_backticks_in_the_info_string_mean_inline_code_not_a_fence() -> None:
    doc = "# Title\n\n```a`b\n\n## Next\n\nText.\n"

    assert paths(chunk_document(doc, MD)) == [("Title",), ("Title", "Next")]


def test_a_fence_never_closed_runs_to_the_end_of_the_document() -> None:
    doc = "# Title\n\n```\ncode\n\n## Not a heading\n\nmore code\n"

    chunks = chunk_document(doc, MD)

    assert paths(chunks) == [("Title",)]
    assert texts(chunks) == [doc]


def test_plain_text_has_no_headings_and_no_fences() -> None:
    doc = "# Not\n\n```\none\n\ntwo\n"

    chunks = chunk_document(doc, PLAIN, max_chars=10)

    # As Markdown, the blank line would sit inside a fence and could not be cut at.
    assert paths(chunks) == [(), (), ()]
    assert texts(chunks) == ["# Not\n\n", "```\none\n\n", "two\n"]
    assert texts(chunk_document(doc, MD, max_chars=10))[1] == "```\none\n\ntwo\n"


def test_a_long_section_is_cut_where_a_paragraph_starts() -> None:
    paragraphs = [f"Paragraph {n} " + "word " * 8 + "\n\n" for n in range(6)]
    doc = "## Long\n\n" + "".join(paragraphs)

    chunks = chunk_document(doc, MD, max_chars=120)

    # As many whole paragraphs as fit: cut at the last paragraph start within the cap.
    assert texts(chunks) == [
        "## Long\n\n" + paragraphs[0] + paragraphs[1],
        paragraphs[2] + paragraphs[3],
        paragraphs[4] + paragraphs[5],
    ]
    assert set(paths(chunks)) == {("Long",)}


def test_a_fence_longer_than_the_cap_is_one_chunk_with_its_blank_lines() -> None:
    fence = "```\n" + "".join(f"line {n}\n\n" for n in range(30)) + "```\n"
    doc = "## Code\n\nBefore.\n\n" + fence + "\nAfter.\n"

    chunks = chunk_document(doc, MD, max_chars=60)

    assert fence in texts(chunks)
    assert len(fence) > 60
    assert texts(chunks)[-1] == "\nAfter.\n"


def test_a_long_paragraph_is_cut_at_its_last_line_break_within_the_cap() -> None:
    doc = "".join(f"line {n:02} of one paragraph\n" for n in range(10))

    lines = doc.splitlines(keepends=True)

    chunks = chunk_document(doc, PLAIN, max_chars=70)

    # Lines are 25 characters: two fit in 70, a third would not.
    assert texts(chunks) == ["".join(lines[n : n + 2]) for n in range(0, 10, 2)]


def test_a_section_is_cut_right_after_a_fence_that_fits() -> None:
    doc = "Intro.\n```\nx\n```\nAfter one.\nAfter two.\n"

    assert texts(chunk_document(doc, MD, max_chars=20)) == [
        "Intro.\n```\nx\n```\n",
        "After one.\n",
        "After two.\n",
    ]


def test_a_fence_never_closed_and_over_the_cap_is_one_chunk_to_the_end() -> None:
    rest = "```\n" + "line\n\n" * 30

    chunks = chunk_document("# T\n\n" + rest, MD, max_chars=60)

    assert texts(chunks) == ["# T\n\n", rest]


@pytest.mark.parametrize("media_type", [MD, PLAIN])
@pytest.mark.parametrize("blank", ["   ", "\t", ""])
def test_a_line_of_only_spaces_or_tabs_separates_paragraphs(media_type: str, blank: str) -> None:
    doc = f"aa\n{blank}\nbb\ncc\n"

    chunks = chunk_document(doc, media_type, max_chars=8 + len(blank))

    assert texts(chunks) == [f"aa\n{blank}\n", "bb\ncc\n"]


def test_one_long_line_is_cut_at_the_cap() -> None:
    doc = "x" * 25

    assert texts(chunk_document(doc, PLAIN, max_chars=10)) == ["x" * 10, "x" * 10, "x" * 5]


@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r"])
def test_every_line_ending_is_a_line_break_and_stays_in_the_text(newline: str) -> None:
    doc = newline.join(["# Title", "", "```", "# code", "```", "", "## Next", "", "Body.", ""])

    chunks = chunk_document(doc, MD)

    assert paths(chunks) == [("Title",), ("Title", "Next")]
    assert "".join(texts(chunks)) == doc
    for chunk in chunks:
        assert doc[chunk.char_start : chunk.char_end] == chunk.text


def test_other_unicode_line_separators_do_not_end_a_line() -> None:
    # Form feed and U+2028 end a line for `str.splitlines`, not for Markdown.
    doc = "Text\x0c# not a heading\u2028# nor this\n"

    assert paths(chunk_document(doc, MD)) == [()]


@pytest.mark.parametrize("doc", ["", " ", "\n\n", " \t\r\n \n", "\ufeff", "\ufeff\r\n \n"])
def test_whitespace_only_content_gives_no_chunks(doc: str) -> None:
    assert chunk_document(doc, MD) == []
    assert chunk_document(doc, PLAIN) == []


def test_whitespace_between_chunks_is_dropped_not_kept_as_a_chunk() -> None:
    doc = "First.\n\n\n\n\n\n" + "Second.\n"

    chunks = chunk_document(doc, PLAIN, max_chars=8)

    assert texts(chunks) == ["First.\n\n", "Second.\n"]
    assert [chunk.ordinal for chunk in chunks] == [0, 1]


def test_a_section_with_only_its_heading_is_a_chunk() -> None:
    chunks = chunk_document("# Title\n## Sub\n\nBody.\n", MD)

    assert texts(chunks) == ["# Title\n", "## Sub\n\nBody.\n"]


def test_the_default_cap_keeps_an_ordinary_section_whole() -> None:
    doc = "# Title\n\n" + "A sentence of ordinary prose. " * 40 + "\n"

    assert len(doc) < CHUNK_MAX_CHARS
    assert texts(chunk_document(doc, MD)) == [doc]


@pytest.mark.parametrize("max_chars", [0, -1])
def test_a_cap_below_one_is_a_programming_error(max_chars: int) -> None:
    with pytest.raises(ValueError, match="max_chars"):
        chunk_document("text", MD, max_chars=max_chars)


@pytest.mark.parametrize("media_type", ["text/html", "TEXT/MARKDOWN", ""])
def test_another_media_type_is_a_programming_error(media_type: str) -> None:
    with pytest.raises(ValueError, match="media type") as caught:
        chunk_document("CANARY-text-1f3a", media_type)

    assert "CANARY" not in str(caught.value)


# ---- generated documents: the properties every chunking must have ----

WORDS = ["alpha", "beta", "gamma", "délta", "ε", "数据", "naïve", "x" * 40, "#tag", "`tick`"]


@dataclass
class Generated:
    content: str
    # Offsets of every fence, an unclosed one running to the end: no chunk may start or end
    # strictly inside one, and only a whole fence may be longer than the cap.
    fences: list[tuple[int, int]]


def generate(rng: random.Random) -> Generated:
    newline = rng.choice(["\n", "\n", "\r\n", "\r"])
    parts: list[str] = []
    fences: list[tuple[int, int]] = []

    def line(text: str) -> None:
        parts.append(text + newline)

    def paragraph() -> None:
        for _ in range(rng.randint(1, 6)):
            line(" ".join(rng.choice(WORDS) for _ in range(rng.randint(1, 12))))

    for _ in range(rng.randint(0, 14)):
        kind = rng.random()
        if kind < 0.25:
            line("#" * rng.randint(1, 6) + " " + rng.choice(WORDS))
        elif kind < 0.40:
            marker = rng.choice(["```", "~~~", "````"])
            start = sum(map(len, parts))
            line(marker + rng.choice(["", "python", "sh"]))
            for _ in range(rng.randint(0, 12)):
                line(rng.choice(["# FENCED heading", "", "code()", "~~", "``", "    x"]))
            line(marker)
            fences.append((start, sum(map(len, parts))))
        elif kind < 0.55:
            line(rng.choice(["", "", "   ", "\t"]))
        else:
            paragraph()
        if rng.random() < 0.5:
            line("")
    unclosed = rng.random() < 0.1
    if unclosed:
        # An unclosed fence, last: it runs to the end.
        fences.append((sum(map(len, parts)), -1))
        line("```")
        line("# FENCED till the end")
        paragraph()
    content = "".join(parts)
    if rng.random() < 0.2:
        # No line ending after the last line; a fence closed there ends with the text.
        content = content.rstrip("\r\n")
    fences = [(start, len(content) if end < 0 else min(end, len(content))) for start, end in fences]
    return Generated(content, fences)


def check_properties(doc: Generated, media_type: str, max_chars: int) -> None:
    content = doc.content
    chunks = chunk_document(content, media_type, max_chars=max_chars)

    assert chunks == chunk_document(content, media_type, max_chars=max_chars)
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))
    assert bool(chunks) == bool(content.strip())
    position = 0
    for chunk in chunks:
        assert content[chunk.char_start : chunk.char_end] == chunk.text
        assert chunk.text.strip()
        # In order, no overlap, and only whitespace skipped between chunks.
        assert chunk.char_start >= position
        assert not content[position : chunk.char_start].strip()
        position = chunk.char_end
        if len(chunk.text) > max_chars:
            # Only a whole fence may be longer than the cap, and only in Markdown.
            assert media_type == MD, chunk
            assert (chunk.char_start, chunk.char_end) in doc.fences, chunk
        if media_type == MD:
            assert not any("FENCED" in title for title in chunk.heading_path)
        else:
            assert chunk.heading_path == ()
    assert not content[position:].strip()
    if media_type == MD:
        boundaries = {c.char_start for c in chunks} | {c.char_end for c in chunks}
        for start, end in doc.fences:
            assert not any(start < b < end for b in boundaries), (start, end)


@pytest.mark.parametrize("seed", range(10))
def test_generated_documents_keep_every_chunking_property(seed: int) -> None:
    # 10 seeds x 50 documents x 3 caps, markdown and plain: about 3000 chunkings, the same
    # ones on every run.
    rng = random.Random(seed)
    for _ in range(50):
        doc = generate(rng)
        for max_chars in (1, 40, CHUNK_MAX_CHARS):
            check_properties(doc, MD, max_chars)
            check_properties(Generated(doc.content, []), PLAIN, max_chars)
