"""Which layer may use which, and who opens database connections.

This is the part of "rules live in the domain and the services" that source text can show. Whether
a route decides something it should not is left to review.
"""

import ast
import re
import sys
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[2] / "src" / "knowledge_api"
CONTROLS_A_TRANSACTION = re.compile(r"\.(begin|begin_nested|connect|commit|rollback)\(")


def imported_names(source: str) -> set[str]:
    """Every absolute import as a dotted name: `from a.b import c` is `a.b.c`."""
    names: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import would not be seen"
            names |= {f"{node.module}.{alias.name}" for alias in node.names}
    return names


def used_by(layer: str) -> set[str]:
    """What a layer uses: this package's layers and third-party packages, by name."""
    files = sorted((PACKAGE / layer).rglob("*.py"))
    assert files, f"no such layer: {layer}"
    used: set[str] = set()
    for file in files:
        for name in imported_names(file.read_text(encoding="utf-8")):
            parts = name.split(".")
            if parts[0] == "knowledge_api":
                used.add(parts[1])
            elif parts[0] not in sys.stdlib_module_names:
                used.add(parts[0])
    return used


@pytest.mark.parametrize(
    ("layer", "allowed"),
    [
        ("domain", {"domain", "pydantic"}),
        (
            "providers",
            {"domain", "providers", "pydantic", "anthropic", "fastembed", "onnxruntime"},
        ),
        # `data` is for `data/errors.py` only, which names a database failure in the request log.
        (
            "api",
            {"api", "data", "domain", "services", "fastapi", "starlette", "pydantic"},
        ),
    ],
)
def test_a_layer_imports_only_what_it_may(layer: str, allowed: set[str]) -> None:
    assert used_by(layer) <= allowed


def test_the_api_takes_nothing_but_error_names_from_the_data_layer() -> None:
    names = {
        name
        for file in (PACKAGE / "api").rglob("*.py")
        for name in imported_names(file.read_text(encoding="utf-8"))
        if name.startswith("knowledge_api.data")
    }

    assert names == {
        "knowledge_api.data.errors.describe_error",
        "knowledge_api.data.errors.is_database_unreachable",
    }


def test_only_services_open_connections_or_end_transactions() -> None:
    opening = {
        file.relative_to(PACKAGE).parts[0]
        for file in PACKAGE.rglob("*.py")
        if CONTROLS_A_TRANSACTION.search(file.read_text(encoding="utf-8"))
    }

    assert opening == {"services"}
