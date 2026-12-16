import asyncio
import hashlib
import json
import re
from uuid import uuid4

import pytest
from sqlalchemy.engine import make_url

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.slugs import is_slug
from knowledge_api.eval.corpus import Manifest, ManifestEntry
from knowledge_api.eval.loading import (
    EVAL_DATABASE,
    ChunkShape,
    LoadError,
    StoredDocumentShape,
    caller_principal_name,
    check_callers,
    eval_database_url,
    find_inventory_problem,
    golden_callers,
    tenant_groups,
)
from knowledge_api.eval.schema import parse_golden_set
from scripts.eval_db import ensure_database

COMMIT = "0842c5e8c83ccfb27dc18392acfbc46a45029bed"  # gitleaks:allow (a commit id)
TEXT = "# Guide\n\nIntro.\n\n## Restart\n\n" + "Stop the worker, then start it. " * 20 + "\n"
MODEL = "fake-embedder-v1"
CAP = 200


def entry(path: str = "repo-a/docs/guide.md", groups: tuple[str, ...] = ("all",)) -> ManifestEntry:
    return ManifestEntry(
        path=path,
        tenant="banking",
        groups=groups,
        repo="repo-a",
        commit=COMMIT,
        sha256=hashlib.sha256(TEXT.encode()).hexdigest(),
        synthetic=False,
    )


MANIFEST = Manifest(entries=(entry(), entry("repo-a/docs/ops.md", ("security",))))
CONTENTS = {"repo-a/docs/guide.md": TEXT, "repo-a/docs/ops.md": TEXT}


def stored(**overrides: object) -> StoredDocumentShape:
    fields: dict[str, object] = {
        "id": uuid4(),
        "tenant": "banking",
        "title": "repo-a/docs/guide.md",
        "checksum_sha256": hashlib.sha256(TEXT.encode()).hexdigest(),
        "groups": ("all",),
        "chunks": tuple(
            ChunkShape(c.ordinal, c.char_start, c.char_end, c.heading_path, frozenset({MODEL}))
            for c in chunk_document(TEXT, "text/markdown", max_chars=CAP)
        ),
    }
    return StoredDocumentShape(**(fields | overrides))  # type: ignore[arg-type]


def problem(*inventory: StoredDocumentShape) -> str | None:
    return find_inventory_problem(
        inventory, MANIFEST, CONTENTS, chunk_max_chars=CAP, model_id=MODEL
    )


def test_the_eval_database_is_on_the_same_server_with_the_same_user() -> None:
    url = make_url(eval_database_url("postgresql+asyncpg://u:p%40ss@127.0.0.1:5435/knowledge_api"))

    assert (url.username, url.password, url.host, url.port) == ("u", "p@ss", "127.0.0.1", 5435)
    assert url.database == EVAL_DATABASE == "knowledge_api_eval"


def test_a_caller_name_is_a_slug_the_same_for_the_same_groups() -> None:
    name = caller_principal_name(["security", "all"])

    assert is_slug(name)
    assert name == caller_principal_name(("all", "security", "all"))
    # Joined slugs would collide here: `a-b` alone and `a` with `b`.
    assert caller_principal_name(["a-b"]) != caller_principal_name(["a", "b"])


def golden(*callers: tuple[str, list[str]]) -> str:
    cases = [
        {
            "id": f"unans-{number}",
            "category": "unanswerable",
            "caller": {"tenant": tenant, "groups": groups},
            "question": "Q?",
        }
        for number, (tenant, groups) in enumerate(callers)
    ]
    return "".join(json.dumps(line) + "\n" for line in [{"dataset_version": 1}, *cases])


def test_golden_callers_are_distinct_whatever_the_order_of_groups() -> None:
    golden_set = parse_golden_set(
        golden(
            ("banking", ["all"]), ("banking", ["security", "all"]), ("banking", ["all", "security"])
        )
    )

    assert golden_callers(golden_set) == [
        ("banking", ("all",)),
        ("banking", ("all", "security")),
    ]


def test_each_tenant_has_all_and_the_groups_its_documents_name() -> None:
    assert tenant_groups(MANIFEST) == {"banking": {"all", "security"}}


def test_callers_of_the_manifests_tenants_and_groups_pass() -> None:
    check_callers([("banking", ("all", "security")), ("banking", ("security",))], MANIFEST)


@pytest.mark.parametrize(
    ("caller", "message"),
    [
        (("platform", ("all",)), "names tenant platform, which has no documents"),
        (("banking", ("all", "oncall")), "names group oncall, unknown there"),
    ],
    ids=["unknown-tenant", "unknown-group"],
)
def test_a_caller_the_manifest_does_not_know_is_refused(
    caller: tuple[str, tuple[str, ...]], message: str
) -> None:
    with pytest.raises(LoadError, match=message):
        check_callers([caller], MANIFEST)


def test_nothing_stored_and_a_matching_subset_are_no_problem() -> None:
    assert problem() is None
    assert problem(stored()) is None


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"title": "repo-a/docs/other.md"}, r"banking: a stored document is not in the manifest"),
        ({"tenant": "platform"}, r"platform: a stored document is not in the manifest"),
        ({"checksum_sha256": "0" * 64}, r"guide\.md: stored with other bytes"),
        ({"groups": ("all", "security")}, r"guide\.md: stored for other groups"),
        (
            {"chunks": ()},
            r"guide\.md: stored chunk boundaries differ from chunking at CHUNK_MAX_CHARS=200",
        ),
    ],
    ids=["unlisted", "other-tenant", "other-bytes", "other-groups", "other-chunks"],
)
def test_a_stored_document_unlike_the_manifest_is_a_problem(
    overrides: dict[str, object], message: str
) -> None:
    found = problem(stored(**overrides))

    assert found is not None
    assert re.search(message, found)


def test_chunks_cut_at_another_cap_are_a_problem() -> None:
    other_cap = tuple(
        ChunkShape(c.ordinal, c.char_start, c.char_end, c.heading_path, frozenset({MODEL}))
        for c in chunk_document(TEXT, "text/markdown", max_chars=CAP * 2)
    )
    assert len(other_cap) != len(stored().chunks)

    assert "stored chunk boundaries differ" in str(problem(stored(chunks=other_cap)))


def test_chunks_without_this_models_vectors_are_a_problem() -> None:
    other_model = tuple(
        ChunkShape(c.ordinal, c.char_start, c.char_end, c.heading_path, frozenset({"other"}))
        for c in stored().chunks
    )

    assert problem(stored(chunks=other_model)) == (
        "repo-a/docs/guide.md: stored without vectors from fake-embedder-v1"
    )


def test_a_document_stored_twice_is_a_problem() -> None:
    assert problem(stored(), stored()) == "repo-a/docs/guide.md: stored twice"


def test_a_database_name_that_is_not_plain_is_never_quoted_into_sql() -> None:
    with pytest.raises(ValueError, match="lower-case letters, digits and underscores"):
        asyncio.run(ensure_database(Settings(_env_file=None), 'x"; DROP DATABASE y; --'))
