"""Which code touches chunks and their vectors: one reader, one writer, and the eval inventory.

A second query on these tables could forget who is asking, so adding one has to fail here first.
This reads the source text; what the one query returns is tested against PostgreSQL in
`tests/integration/test_retrieval.py`.

The one exception, decided by Max on 2026-12-15 (PLAN P5 S2): `data/inventory.py` reads every
tenant's chunk boundaries and embedding model ids for the eval loader. It is pinned below to
read no text and no vector, to search nothing, and to be reachable only from the eval loader,
never from what the app serves.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
READER = "src/knowledge_api/data/retrieval.py"
WRITER = "src/knowledge_api/data/chunks.py"
INVENTORY = "src/knowledge_api/data/inventory.py"
EVAL_LOAD = "src/knowledge_api/services/eval_load.py"
SOURCES = {
    path.relative_to(ROOT).as_posix(): path.read_text(encoding="utf-8")
    for directory in ("src", "scripts")
    for path in sorted((ROOT / directory).rglob("*.py"))
}


def files_matching(pattern: str) -> set[str]:
    return {name for name, source in SOURCES.items() if re.search(pattern, source)}


def test_the_application_source_is_what_is_searched() -> None:
    assert {READER, WRITER, INVENTORY, "scripts/seed.py", "src/knowledge_api/main.py"} <= (
        SOURCES.keys()
    )


@pytest.mark.parametrize(
    ("pattern", "allowed"),
    [
        (r"\bchunk_embeddings\b", {READER, WRITER, INVENTORY}),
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
    assert naming == {READER, WRITER, INVENTORY}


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


def test_the_inventory_reads_positions_and_model_ids_never_text_or_vectors() -> None:
    source = SOURCES[INVENTORY]
    # Every column it names, by table alias: `c` chunks, `e` chunk_embeddings.
    assert set(re.findall(r"\bc\.(\w+)", source)) == {
        "id",
        "document_id",
        "ordinal",
        "char_start",
        "char_end",
        "heading_path",
    }
    assert set(re.findall(r"\be\.(\w+)", source)) == {"chunk_id", "embedding_model_id"}
    # `d` documents: never `content`, the document's text.
    assert set(re.findall(r"\bd\.(\w+)", source)) == {
        "id",
        "tenant_id",
        "title",
        "checksum_sha256",
    }
    assert re.findall(r"^(?:async )?def (\w+)", source, re.MULTILINE) == [
        "select_document_inventory"
    ]
    assert len(re.findall(r"\btext\(", source)) == 2


def importers_of(module: str) -> set[str]:
    pattern = rf"^\s*(from {re.escape(module)} import|import {re.escape(module)}\b)"
    return {name for name, source in SOURCES.items() if re.search(pattern, source, re.MULTILINE)}


def test_only_the_document_service_reaches_the_chunk_writer() -> None:
    # `delete_document_chunks` and `insert_chunks` check no access themselves: their one caller
    # runs them after the statement that checks and locks the document. Widened on purpose when
    # another caller needs them (the re-index, P7 S4).
    assert importers_of("knowledge_api.data.chunks") == {"src/knowledge_api/services/documents.py"}


def test_only_the_eval_loader_reaches_the_inventory() -> None:
    assert importers_of("knowledge_api.data.inventory") == {EVAL_LOAD}
    # And the loader only from the eval scripts (load, and the run's check before it starts):
    # nothing the app serves can call it.
    assert importers_of("knowledge_api.services.eval_load") == {
        "scripts/load_corpus.py",
        "scripts/run_eval.py",
    }
