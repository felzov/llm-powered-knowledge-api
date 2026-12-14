"""Which code touches chunks and their vectors: one reader, one writer.

A second query on these tables could forget who is asking, so adding one has to fail here first.
This reads the source text; what the one query returns is tested against PostgreSQL in
`tests/integration/test_retrieval.py`.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
READER = "src/knowledge_api/data/retrieval.py"
WRITER = "src/knowledge_api/data/chunks.py"
SOURCES = {
    path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
    for directory in ("src", "scripts")
    for path in sorted((ROOT / directory).rglob("*.py"))
}


def files_matching(pattern: str) -> set[str]:
    return {name for name, source in SOURCES.items() if re.search(pattern, source)}


def test_the_application_source_is_what_is_searched() -> None:
    assert {READER, WRITER, "scripts/seed.py", "src/knowledge_api/main.py"} <= SOURCES.keys()


@pytest.mark.parametrize(
    ("pattern", "allowed"),
    [
        (r"\bchunk_embeddings\b", {READER, WRITER}),
        (r"<=>|<->|<#>", {READER}),
        (r"\b(INTO|UPDATE|DELETE FROM) (chunks|chunk_embeddings)\b", {WRITER}),
    ],
    ids=["vectors", "distance operators", "writing"],
)
def test_only_the_allowed_files_touch_chunks_and_vectors(pattern: str, allowed: set[str]) -> None:
    assert files_matching(pattern) == allowed


def names_the_chunks_table(source: str) -> bool:
    """Whether a string in the code, docstrings aside, has the word `chunks` in it.

    Parsed rather than searched as text: the parser joins adjacent literals, so a statement
    split over lines is seen whole, and variables and prose called "chunks" are not seen.
    """
    tree = ast.parse(source)
    docstrings = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}
    return any(
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
        and re.search(r"\bchunks\b", node.value, re.IGNORECASE) is not None
        for node in ast.walk(tree)
    )


@pytest.mark.parametrize(
    "source",
    [
        'text("SELECT c.text FROM "\n"chunks c")',
        'text("SELECT d.id FROM documents d, chunks c")',
        'text("select text from chunks")',
        'text("""SELECT text FROM\n    chunks""")',
        'text("SELECT text FROM public.chunks")',
        'text(f"SELECT {columns} FROM chunks")',
        'table("chunks", column("text"))',
    ],
)
def test_a_query_on_chunks_is_noticed_however_it_is_written(source: str) -> None:
    assert names_the_chunks_table(source)


def test_prose_and_variables_called_chunks_are_not_taken_for_a_query() -> None:
    source = (
        '"""Splits into chunks."""\n# FROM chunks\nchunks = [1]\nraise_code("too_many_chunks")\n'
    )
    assert not names_the_chunks_table(source)


def test_only_the_reader_and_the_writer_name_the_chunks_table() -> None:
    naming = {name for name, source in SOURCES.items() if names_the_chunks_table(source)}
    assert naming == {READER, WRITER}


def test_the_writer_never_reads() -> None:
    assert re.search(r"\b(SELECT|RETURNING|FROM chunk|JOIN)\b", SOURCES[WRITER]) is None


def test_the_reader_has_one_statement_and_one_way_in() -> None:
    # Two public functions read the result of the one statement, through one private function:
    # references for `/search`, the same chunks with their text for `/ask`.
    source = SOURCES[READER]
    assert len(re.findall(r"\bFROM chunk_embeddings\b", source)) == 1
    assert len(re.findall(r"\btext\(", source)) == 1
    assert re.findall(r"^(?:async )?def (\w+)", source, re.MULTILINE) == [
        "retrieve_visible_chunks",
        "retrieve_visible_passages",
        "_nearest",
    ]
    assert len(re.findall(r"\.execute\(", source)) == 1
