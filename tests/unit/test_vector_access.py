"""Which code touches chunks and their vectors: one reader, one writer, the eval inventory and
the re-index.

A second query on these tables could forget who is asking, so adding one has to fail here first.
This reads the source text; what the one query returns is tested against PostgreSQL in
`tests/integration/test_retrieval.py`.

There are two exceptions. The first, decided by Max on 2026-12-15 (PLAN P5 S2):
`data/inventory.py` reads every tenant's chunk boundaries and embedding model ids for the eval
loader. It is pinned below to read no text and no vector, to search nothing, and to be reachable
only from the eval loader, never from what the app serves.

The second, decided by Max on 2026-12-22 (PLAN P7-D5): `data/reindex.py` reads every tenant's
chunk ids and text, and stores vectors for them, for `make reindex`. It is pinned below to read
no other column, to search nothing, and to be reachable only from `scripts/reindex.py`. The
count of chunks without a vector is apart from it, in `data/coverage.py`, because the app makes
that count at startup (P7-D6): pinned to counting, no text.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[2]
READER = "src/knowledge_api/data/retrieval.py"
WRITER = "src/knowledge_api/data/chunks.py"
INVENTORY = "src/knowledge_api/data/inventory.py"
REINDEX = "src/knowledge_api/data/reindex.py"
COVERAGE = "src/knowledge_api/data/coverage.py"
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
        (r"\bchunk_embeddings\b", {READER, WRITER, INVENTORY, REINDEX, COVERAGE}),
        (r"<=>|<->|<#>", {READER}),
        (r"\b(INTO|UPDATE|DELETE FROM) (chunks|chunk_embeddings)\b", {WRITER, REINDEX}),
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
    assert naming == {READER, WRITER, INVENTORY, REINDEX, COVERAGE}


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


def test_the_reindex_reads_chunk_ids_and_text_and_writes_only_vectors() -> None:
    source = SOURCES[REINDEX]
    # Every column it names, by table alias: `c` chunks, `e` chunk_embeddings, `v` the batch.
    assert set(re.findall(r"\bc\.(\w+)", source)) == {"id", "text"}
    assert set(re.findall(r"\be\.(\w+)", source)) == {"chunk_id", "embedding_model_id"}
    assert set(re.findall(r"\bv\.(\w+)", source)) == {"chunk_id", "embedding"}
    # No document, so no title or content; nothing changed but vectors added or removed.
    assert re.search(r"\bdocuments\b|\bd\.", source) is None
    # (`FOR UPDATE` is a lock, not a write.)
    assert re.findall(r"\b(?:INTO|(?<!FOR )UPDATE|DELETE FROM) (\w+)", source) == [
        "chunk_embeddings",
        "chunk_embeddings",
    ]
    assert re.findall(r"^(?:async )?def (\w+)", source, re.MULTILINE) == [
        "select_chunks_missing_model",
        "insert_missing_vectors",
        "delete_vectors_of_model",
        "count_vectors_of_model",
    ]
    assert len(re.findall(r"\btext\(", source)) == 4


def test_the_coverage_only_counts() -> None:
    source = SOURCES[COVERAGE]
    assert set(re.findall(r"\bc\.(\w+)", source)) == {"id"}
    assert set(re.findall(r"\be\.(\w+)", source)) == {"chunk_id", "embedding_model_id"}
    assert re.findall(r"\bSELECT (\S+) FROM", source) == ["1", "count(*)"]
    assert len(re.findall(r"\btext\(", source)) == 1


def imported_names(path: str, source: str) -> set[str]:
    """Every dotted name `source` imports, whichever way it is written.

    `from a.b import c` gives `a.b` and `a.b.c`: `c` may be a module or a name in one.
    """
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            package = path.removeprefix("src/").split("/")[: -node.level] if node.level else []
            module = ".".join([*package, *([node.module] if node.module else [])])
            names.add(module)
            names.update(f"{module}.{alias.name}" for alias in node.names)
    return names


def importers_of(module: str) -> set[str]:
    return {path for path, source in SOURCES.items() if module in imported_names(path, source)}


@pytest.mark.parametrize(
    "source",
    [
        "import knowledge_api.data.reindex",
        "import knowledge_api.data.reindex as r",
        "from knowledge_api.data.reindex import START",
        "from knowledge_api.data import reindex",
        "from knowledge_api.data import reindex as r",
        "from knowledge_api.data import (\n    engine,\n    reindex,\n)",
        "def f():\n    from knowledge_api.data import reindex",
        "from ..data import reindex",
        "from ..data.reindex import START",
    ],
)
def test_every_way_to_import_a_module_is_seen(source: str) -> None:
    names = imported_names("src/knowledge_api/api/probe.py", source)
    assert "knowledge_api.data.reindex" in names


def test_importing_a_neighbour_is_not_taken_for_the_module() -> None:
    source = "from knowledge_api.data import engine\nfrom knowledge_api.data.reindexing import x"
    names = imported_names("src/knowledge_api/api/probe.py", source)
    assert "knowledge_api.data.reindex" not in names


def test_only_the_document_service_reaches_the_chunk_writer() -> None:
    # `delete_document_chunks` and `insert_chunks` check no access themselves: their one caller
    # runs them after the statement that checks and locks the document.
    assert importers_of("knowledge_api.data.chunks") == {"src/knowledge_api/services/documents.py"}


def test_only_the_reindex_script_reaches_the_reindex() -> None:
    # Reading every tenant's chunk text is for the operator's script alone, never the app.
    assert importers_of("knowledge_api.data.reindex") == {"src/knowledge_api/services/reindex.py"}
    assert importers_of("knowledge_api.services.reindex") == {"scripts/reindex.py"}


def test_only_the_reindex_and_the_startup_check_reach_the_coverage_count() -> None:
    assert importers_of("knowledge_api.data.coverage") == {
        REINDEX,
        "src/knowledge_api/services/coverage.py",
        "src/knowledge_api/services/reindex.py",
    }
    assert importers_of("knowledge_api.services.coverage") == {"src/knowledge_api/main.py"}


def test_only_the_eval_loader_reaches_the_inventory() -> None:
    assert importers_of("knowledge_api.data.inventory") == {EVAL_LOAD}
    # And the loader only from the eval scripts (load, and the run's check before it starts):
    # nothing the app serves can call it.
    assert importers_of("knowledge_api.services.eval_load") == {
        "scripts/load_corpus.py",
        "scripts/run_eval.py",
    }
