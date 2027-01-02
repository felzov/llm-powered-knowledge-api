"""`docs/guarantees.md` names real tests: every guarantee at least one, and none that is gone.

Whether a named test still proves its sentence is for a reader; that it exists is checked here,
from the source, so no database is needed.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
PAGE = ROOT / "docs" / "guarantees.md"
NODE_ID = re.compile(r"`(tests/[\w/]+\.py)::(\w+)`")


def guarantees(page: str) -> dict[str, str]:
    """Each section's text by its heading: every section is a guarantee."""
    _, *sections = re.split(r"^## ", page, flags=re.MULTILINE)
    return {section.partition("\n")[0]: section for section in sections}


def problems(page: str, root: Path) -> list[str]:
    found = []
    sections = guarantees(page)
    if not sections:
        found.append("no guarantees")
    for heading, section in sections.items():
        # A test named under "Not covered" proves a limit, not the guarantee.
        if not NODE_ID.search(section.partition("**Not covered:**")[0]):
            found.append(f"{heading}: names no test")
    for file, name in sorted(set(NODE_ID.findall(page))):
        if not (root / file).is_file():
            found.append(f"{file}: no such file")
        elif name not in top_level_tests(root / file):
            found.append(f"{file}: no test {name}")
    # A name written another way (no path, a typo in the form) would not be checked above.
    for name in re.findall(r"\btest_\w+\b(?!\.py)", NODE_ID.sub("", page)):
        found.append(f"{name}: not written as `tests/...py::name`")
    return found


def top_level_tests(file: Path) -> set[str]:
    return {
        node.name
        for node in ast.parse(file.read_text(encoding="utf-8")).body
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef)
        and node.name.startswith("test_")
    }


def test_every_guarantee_names_tests_that_exist() -> None:
    page = PAGE.read_text(encoding="utf-8")

    assert problems(page, ROOT) == []
    assert len(guarantees(page)) == 8


GOOD = "`tests/unit/test_a.py::test_real`"


@pytest.mark.parametrize(
    ("page", "problem"),
    [
        (f"# G\n\n## 1. One\n\n{GOOD}\n", None),
        ("# G\n", "no guarantees"),
        (f"## 1. One\n\n{GOOD}\n\n## 2. Two\n\nTrust me.\n", "2. Two: names no test"),
        (f"## 1. One\n\n{GOOD}\n\n## More\n\nTrust me.\n", "More: names no test"),
        (f"## 1. One\n\n**Not covered:** {GOOD}\n", "1. One: names no test"),
        ("## 1. One\n\n`tests/unit/test_a.py::test_gone`\n", "test_a.py: no test test_gone"),
        ("## 1. One\n\n`tests/unit/test_b.py::test_real`\n", "test_b.py: no such file"),
        ("## 1. One\n\n`tests/unit/test_a.py::helper`\n", "test_a.py: no test helper"),
        (f"## 1. One\n\n{GOOD} and `test_real`\n", "test_real: not written as"),
    ],
    ids=[
        "good",
        "empty",
        "no test",
        "unnumbered",
        "only a limit",
        "gone",
        "no file",
        "not a test",
        "bare name",
    ],
)
def test_a_page_that_names_a_missing_test_is_noticed(
    tmp_path: Path, page: str, problem: str | None
) -> None:
    (tmp_path / "tests" / "unit").mkdir(parents=True)
    (tmp_path / "tests" / "unit" / "test_a.py").write_text(
        "def helper() -> None: ...\n\n\ndef test_real() -> None: ...\n", encoding="utf-8"
    )

    found = problems(page, tmp_path)

    assert len(found) == (0 if problem is None else 1), found
    assert problem is None or problem in found[0]
