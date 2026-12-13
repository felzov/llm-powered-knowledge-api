"""How a document's text becomes chunks: the units that are embedded, retrieved and cited.

The rules (ADR 0001, option D2):

- A Markdown document is cut at its ATX headings (`#` to `######`, then a space, a tab or the
  end of the line, indented by at most three spaces). A section runs from its heading line to
  the next heading. Its heading path is the chain of headings it sits under, its own last, so
  it starts with the document's H1 when the document has one. Text before the first heading
  has an empty path. Underlined (setext) headings are not recognised: they stay ordinary text.
- A fenced code block (three or more backticks or tildes, closed by a line of at least as many
  of the same character) is never cut, and a `#` line inside it is not a heading. A fence that
  is never closed runs to the end of the document, as in CommonMark.
- A section longer than `max_chars` is cut where a new block starts: after a blank line, or
  just before or after a fence. If no such place lies within `max_chars`, a fence there becomes
  one chunk of its own, however long; any other paragraph is cut at its last line break within
  `max_chars`, or at `max_chars` itself if it is one long line.
- Plain text (`text/plain`) has no headings and no fences: it is cut at blank lines only, and
  every chunk has an empty heading path.
- Only top-level blocks are read. Lists, block quotes and HTML blocks are not parsed, so a fence
  opened on a list-item line is not seen as one (a `#` line inside it then counts as a heading),
  `> # x` is not a heading, and `# x` inside `<pre>` is. Backslash escapes stay in titles as
  written. One byte order mark at the start of the text is ignored when the first line is read.
- Chunks follow each other without gaps or overlaps. A chunk that holds only whitespace is
  dropped: the span it would have had is whitespace in the document too. A byte order mark at
  the start counts as whitespace here, as it does for the upload's empty-document check.

For every chunk, `chunk.text == content[chunk.char_start:chunk.char_end]`: the offsets index
the text exactly as stored, line endings included (`\\n`, `\\r\\n` or `\\r`). The same input
always gives the same chunks. Nothing here logs or raises with the text.
"""

import bisect
import re
from dataclasses import dataclass
from typing import Final

# Below the embedding model's 512-token input limit: at 1000 characters the densest chunk of the
# measured Markdown had 395 tokens, at 1200 one reached the limit (ADR 0001, `make chunk-tokens`).
# Measured on those files, not guaranteed for any text. The default of `CHUNK_MAX_CHARS` in config.
CHUNK_MAX_CHARS: Final = 1000

_MARKDOWN: Final = "text/markdown"
_PLAIN: Final = "text/plain"
# One line with its line ending; the last line may have none. Only CR and LF end a line: the
# other separators `str.splitlines` knows (form feed, U+2028, ...) do not, in Markdown.
_LINE: Final = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")
_HEADING: Final = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?")
_FENCE_OPEN: Final = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")
_FENCE_CLOSE: Final = re.compile(r" {0,3}(`{3,}|~{3,})[ \t]*")


@dataclass(frozen=True, slots=True)
class Chunk:
    ordinal: int
    heading_path: tuple[str, ...]
    char_start: int
    char_end: int
    text: str


@dataclass(frozen=True, slots=True)
class _Line:
    start: int
    end: int
    # Without its line ending.
    body: str


@dataclass(frozen=True, slots=True)
class _Section:
    heading_path: tuple[str, ...]
    start: int
    end: int


def chunk_document(
    content: str, media_type: str, *, max_chars: int = CHUNK_MAX_CHARS
) -> list[Chunk]:
    """Cut `content` into chunks by the rules above. Whitespace-only content gives none."""
    if max_chars < 1:
        raise ValueError("max_chars must be at least 1")
    if media_type not in (_MARKDOWN, _PLAIN):
        raise ValueError("unsupported media type")
    lines = _lines(content)
    if media_type == _MARKDOWN:
        sections, cuts, fences = _read_markdown(lines, len(content))
    else:
        sections = [_Section((), 0, len(content))]
        cuts, fences = _blank_line_cuts(lines), {}

    line_starts = [line.start for line in lines]
    chunks: list[Chunk] = []
    for section in sections:
        for start, end in _split(section, cuts, fences, line_starts, max_chars):
            text = content[start:end]
            if _blank(text, start):
                continue
            chunks.append(Chunk(len(chunks), section.heading_path, start, end, text))
    return chunks


def _blank(text: str, start: int) -> bool:
    # `str.strip()` keeps U+FEFF; at offset 0 it is a byte order mark, not text.
    return not (text.removeprefix("\ufeff") if start == 0 else text).strip()


def _lines(content: str) -> list[_Line]:
    lines = []
    for match in _LINE.finditer(content):
        body = match.group().rstrip("\r\n")
        if match.start() == 0:
            # Some editors start a file with a byte order mark; it must not hide the H1.
            body = body.removeprefix("\ufeff")
        lines.append(_Line(match.start(), match.end(), body))
    return lines


def _read_markdown(
    lines: list[_Line], length: int
) -> tuple[list[_Section], list[int], dict[int, int]]:
    """Sections, the offsets where a block starts, and each fence's start mapped to its end."""
    sections: list[_Section] = []
    cuts: list[int] = []
    fences: dict[int, int] = {}
    # (level, title) of the headings the current line sits under.
    open_headings: list[tuple[int, str]] = []
    section_start = 0
    fence: tuple[str, int, int] | None = None  # character, length, start offset
    previous_blank = False

    for line in lines:
        if fence is not None:
            closing = _FENCE_CLOSE.fullmatch(line.body)
            char, size, fence_start = fence
            if closing and closing.group(1)[0] == char and len(closing.group(1)) >= size:
                fences[fence_start] = line.end
                cuts.append(line.end)
                fence = None
                previous_blank = False
            continue
        opening = _fence_open(line.body)
        if opening is not None:
            fence = (opening[0], len(opening), line.start)
            cuts.append(line.start)
            previous_blank = False
            continue
        heading = _HEADING.fullmatch(line.body)
        if heading is not None:
            # A first heading at the very start has no preamble before it.
            if line.start > section_start or open_headings:
                sections.append(_Section(_path(open_headings), section_start, line.start))
            level = len(heading.group(1))
            while open_headings and open_headings[-1][0] >= level:
                open_headings.pop()
            open_headings.append((level, _title(heading.group(2))))
            section_start = line.start
            previous_blank = False
            continue
        blank = not line.body.strip(" \t")
        if previous_blank and not blank:
            cuts.append(line.start)
        previous_blank = blank

    if fence is not None:
        # Never closed: it runs to the end of the document.
        fences[fence[2]] = length
    sections.append(_Section(_path(open_headings), section_start, length))
    return sections, sorted(set(cuts)), fences


def _fence_open(body: str) -> str | None:
    match = _FENCE_OPEN.fullmatch(body)
    if match is None:
        return None
    marker, info = match.group(1), match.group(2)
    # A backtick fence's info string cannot hold a backtick: "```a`b" is inline code.
    if marker[0] == "`" and "`" in info:
        return None
    return marker


def _title(text: str | None) -> str:
    # Closing hashes are dropped when a space or tab precedes them, or when they are all there
    # is. Done with plain string methods: a regex anchored at the end and starting with
    # `[ \t]+` is retried at every space of a long run, which is quadratic in the line length.
    title = (text or "").strip(" \t")
    without_hashes = title.rstrip("#")
    if not without_hashes or without_hashes[-1] in " \t":
        title = without_hashes
    return title.rstrip(" \t")


def _path(open_headings: list[tuple[int, str]]) -> tuple[str, ...]:
    return tuple(title for _, title in open_headings)


def _blank_line_cuts(lines: list[_Line]) -> list[int]:
    cuts = []
    previous_blank = False
    for line in lines:
        blank = not line.body.strip(" \t")
        if previous_blank and not blank:
            cuts.append(line.start)
        previous_blank = blank
    return cuts


def _split(
    section: _Section,
    cuts: list[int],
    fences: dict[int, int],
    line_starts: list[int],
    max_chars: int,
) -> list[tuple[int, int]]:
    """Spans covering the section, each at most `max_chars` long unless it is one fence."""
    spans = []
    start = section.start
    while section.end - start > max_chars:
        limit = start + max_chars
        # The last block start after `start` and within the limit.
        index = bisect.bisect_right(cuts, limit) - 1
        if index >= 0 and start < cuts[index] < section.end:
            end = cuts[index]
        elif start in fences:
            # A fence over the limit: kept whole.
            end = min(fences[start], section.end)
        else:
            end = _last_line_break(line_starts, start, limit)
        spans.append((start, end))
        start = end
    spans.append((start, section.end))
    return spans


def _last_line_break(line_starts: list[int], start: int, limit: int) -> int:
    """The last line start after `start` and within `limit`; else `limit` (one long line)."""
    index = bisect.bisect_right(line_starts, limit) - 1
    if index >= 0 and line_starts[index] > start:
        return line_starts[index]
    return limit
