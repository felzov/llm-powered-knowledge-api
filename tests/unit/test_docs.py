"""The README and `docs/` agree with the code where source text can show it.

Links lead somewhere, `make` targets exist, every error code is in the API reference, every ADR is
in the index, and the log lines the troubleshooting page quotes are still written by the code.
Whether the sentences around them are true is for a reader.
"""

import ast
import re
from pathlib import Path

import pytest

from knowledge_api.api.errors import STATUS_OF

ROOT = Path(__file__).parents[2]
DOCS = ROOT / "docs"
PAGES = [ROOT / "README.md", *sorted(DOCS.rglob("*.md"))]
FENCE = re.compile(r"^```.*?^```$", flags=re.MULTILINE | re.DOTALL)


def read(page: Path) -> str:
    return page.read_text(encoding="utf-8")


def anchors(page: str) -> set[str]:
    """The anchors GitHub gives a page's headings; a repeated heading is not told apart."""
    found = set()
    for heading in re.findall(r"^#+ (.+)$", FENCE.sub("", page), flags=re.MULTILINE):
        shown = re.sub(r"\[([^]]*)]\([^)]*\)", r"\1", heading)
        found.add(re.sub(r"[^\w\- ]", "", shown.lower()).replace(" ", "-"))
    return found


def broken_links(page: Path) -> list[str]:
    broken = []
    for link in re.findall(r"]\(([^)\s]+)", FENCE.sub("", read(page))):
        if re.match(r"https?://", link):
            continue
        path, _, anchor = link.partition("#")
        target = page.parent / path if path else page
        if not target.exists() or (anchor and anchor not in anchors(read(target))):
            broken.append(link)
    return broken


@pytest.mark.parametrize("page", PAGES, ids=lambda page: str(page.relative_to(ROOT)))
def test_every_link_leads_to_a_file_and_a_heading(page: Path) -> None:
    assert broken_links(page) == []


@pytest.mark.parametrize(
    ("link", "ok"),
    [
        ("other.md", True),
        ("other.md#ask-answers-504-provider_timeout", True),
        ("#here", True),
        ("https://example.org/x#y", True),
        ("gone.md", False),
        ("other.md#gone", False),
        ("#gone", False),
        ("other.md#a-comment", False),
    ],
)
def test_a_broken_link_is_noticed(tmp_path: Path, link: str, ok: bool) -> None:
    (tmp_path / "other.md").write_text(
        "## `/ask` answers 504 `provider_timeout`\n\n```bash\n# a comment\n```\n", encoding="utf-8"
    )
    page = tmp_path / "page.md"
    page.write_text(f"# Here\n\nSee [it]({link}).\n", encoding="utf-8")

    assert broken_links(page) == ([] if ok else [link])


def test_every_make_target_named_exists() -> None:
    targets = set(re.findall(r"^([\w-]+):", read(ROOT / "Makefile"), flags=re.MULTILINE))
    named = set()
    for page in map(read, PAGES):
        # In code only: prose says "make" too, and so does a comment in a block.
        code = [re.sub(r"#.*", "", block) for block in FENCE.findall(page)]
        code += re.findall(r"`[^`]+`", FENCE.sub("", page))
        named |= set(re.findall(r"\bmake (?:-s )?([a-z][\w-]*)", "\n".join(code)))

    assert {"model", "reindex", "seed"} <= named  # with settings, in a block, in `$(...)`
    assert named - targets == set()


def test_the_api_reference_has_every_error_code_with_its_status() -> None:
    rows = re.findall(r"^\| ([45]\d\d) `(\w+)` \|", read(DOCS / "api.md"), flags=re.MULTILINE)

    assert {(int(status), code) for status, code in rows} == {
        (status, code.value) for code, status in STATUS_OF.items()
    }


def test_a_status_named_with_a_code_is_that_codes() -> None:
    pairs = {
        (int(status), code)
        for page in PAGES
        for status, code in re.findall(r"\b([45]\d\d)\s+`(\w+)`", read(page))
    }

    assert pairs - {(status, code.value) for code, status in STATUS_OF.items()} == set()


def test_the_index_lists_every_adr_with_its_title_and_date() -> None:
    index = read(DOCS / "adr" / "README.md")
    adrs = sorted((DOCS / "adr").glob("[0-9]*.md"))

    assert len(adrs) == len(re.findall(r"^\| \[\d{4}]", index, flags=re.MULTILINE))
    for adr in adrs:
        text = read(adr)
        title = re.match(r"# ADR (\d{4}) — (.+)\n", text)
        assert title is not None, adr.name
        row = re.search(
            rf"^\| \[{title[1]}]\({adr.name}\) {re.escape(title[2])} \|.*$", index, re.M
        )
        assert row is not None, f"{adr.name}: no row with its title"
        status = re.search(r"\| (\w+) (\d{4}-\d\d-\d\d) \|$", row[0])
        assert status is not None and f"**Status:** {status[1]}" in text, adr.name
        # The first date in the file is the one its status has.
        first = re.search(r"\d{4}-\d\d-\d\d", text)
        assert first is not None and first[0] == status[2], f"{adr.name}: another date"


def strings_in_code(source: str) -> set[str]:
    """String literals, joined where a message is split over lines; docstrings left out."""
    nodes = list(ast.walk(ast.parse(source)))
    docstrings = {id(node.value) for node in nodes if isinstance(node, ast.Expr)}
    return {
        node.value
        for node in nodes
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    }


def test_the_log_lines_troubleshooting_quotes_are_in_the_code() -> None:
    page = read(DOCS / "troubleshooting.md")
    blocks = re.findall(r"^```text\n(.*?)^```$", page, flags=re.MULTILINE | re.DOTALL)
    quoted = [line for block in blocks for line in block.splitlines()]
    files = [*(ROOT / "src").rglob("*.py"), *(ROOT / "scripts").rglob("*.py")]
    # The tests' own fixture writes the line about TEST_DATABASE_URL.
    files.append(ROOT / "tests" / "integration" / "conftest.py")
    strings = {string for file in files for string in strings_in_code(read(file))}

    assert len(quoted) > 15
    assert [line for line in quoted if not any(line in string for string in strings)] == []
