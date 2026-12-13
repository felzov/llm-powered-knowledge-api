"""The chunk and embedding tables against a real PostgreSQL: what they accept and refuse.

Like `test_schema.py`, every test migrates down to base and up to head first, and writes inside a
transaction that is rolled back.
"""

from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError, IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.vectors import vector_literal, vector_parameter
from tests.integration.conftest import run_with_engine
from tests.integration.test_schema import (
    CHECK_VIOLATION,
    FOREIGN_KEY_VIOLATION,
    NOT_NULL_VIOLATION,
    UNIQUE_VIOLATION,
    Tenant,
    assert_refused,
    insert,
    make_document,
    make_tenant,
    run_in_rolled_back_transaction,
    server_field,
)
from tests.migration_helpers import migrate

CONTENT = "# Runbook\n\nRestart the worker.\n"
MODEL = "fake-embedder-v1"


async def make_chunk(
    connection: AsyncConnection, tenant: Tenant, document_id: Any, **overrides: Any
) -> Any:
    values = {
        "tenant_id": tenant.id,
        "document_id": document_id,
        "document_version": 1,
        "ordinal": 0,
        "heading_path": ["Runbook"],
        "char_start": 0,
        "char_end": len(CONTENT),
        "text": CONTENT,
        **overrides,
    }
    return await insert(connection, "chunks", **values)


async def embed(
    connection: AsyncConnection, chunk_id: Any, values: list[float], model: str = MODEL
) -> None:
    await connection.execute(
        text(
            "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
            f"VALUES (:chunk_id, :model, {vector_parameter('embedding')})"
        ),
        {"chunk_id": chunk_id, "model": model, "embedding": vector_literal(values)},
    )


async def count(connection: AsyncConnection, table: str) -> int:
    return int((await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one())


async def schema_state(engine: AsyncEngine) -> tuple[set[str], bool]:
    async with engine.connect() as connection:
        tables = await connection.execute(
            text(
                "SELECT tablename FROM pg_tables WHERE schemaname = current_schema() "
                "AND tablename IN ('chunks', 'chunk_embeddings')"
            )
        )
        extension = await connection.execute(
            text("SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')")
        )
        return {str(name) for name in tables.scalars()}, bool(extension.scalar_one())


def test_the_migration_adds_the_tables_and_the_extension_and_removes_them_again(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> list[tuple[set[str], bool]]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        states = [await schema_state(engine)]
        await migrate(engine, "down", "0001")
        states.append(await schema_state(engine))
        await migrate(engine, "up", "head")
        states.append(await schema_state(engine))
        return states

    both = {"chunks", "chunk_embeddings"}
    assert run_with_engine(db_settings_for(), body) == [(both, True), (set(), False), (both, True)]


def test_going_back_to_the_first_migration_keeps_the_documents(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The downgrade removes chunks and vectors only: what phase 2 stored survives it.
    async def body(engine: AsyncEngine) -> tuple[int, int]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.begin() as connection:
            tenant = await make_tenant(connection, "acme")
            document_id = await make_document(connection, tenant, content=CONTENT)
            chunk_id = await make_chunk(connection, tenant, document_id)
            await embed(connection, chunk_id, [1.0, 0.0])
        await migrate(engine, "down", "0001")
        async with engine.connect() as connection:
            documents = await count(connection, "documents")
        await migrate(engine, "up", "head")
        async with engine.connect() as connection:
            return documents, await count(connection, "chunks")

    assert run_with_engine(db_settings_for(), body) == (1, 0)


def test_a_chunk_and_its_vectors_of_two_models_are_stored(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[Any, ...]:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        chunk_id = await make_chunk(connection, tenant, document_id)
        # Different dimensions under different model ids: one column holds both.
        await embed(connection, chunk_id, [0.5, -1.0, 0.25])
        await embed(connection, chunk_id, [1.0, 0.0], model="other-model-v2")
        row = await connection.execute(
            text(
                "SELECT c.heading_path, c.text = substr(d.content, c.char_start + 1, "
                "c.char_end - c.char_start), "
                "(SELECT embedding::text FROM chunk_embeddings "
                " WHERE chunk_id = c.id AND embedding_model_id = :model), "
                "(SELECT count(*) FROM chunk_embeddings WHERE chunk_id = c.id) "
                "FROM chunks c JOIN documents d ON d.id = c.document_id"
            ),
            {"model": MODEL},
        )
        return tuple(row.one())

    heading_path, text_matches, embedding, vectors = run_in_rolled_back_transaction(
        db_settings_for(), body
    )

    assert heading_path == ["Runbook"]
    # The offsets as stored point at the text as stored, counted in characters.
    assert text_matches is True
    assert embedding == "[0.5,-1,0.25]"
    assert vectors == 2


def test_offsets_count_characters_not_bytes(db_settings_for: Callable[..., Settings]) -> None:
    content = "# Café\n\nÜber 数据.\n"

    async def body(connection: AsyncConnection) -> bool:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=content)
        start = content.index("Über")
        await make_chunk(
            connection,
            tenant,
            document_id,
            char_start=start,
            char_end=len(content),
            text=content[start:],
        )
        match = await connection.execute(
            text(
                "SELECT c.text = substr(d.content, c.char_start + 1, c.char_end - c.char_start) "
                "FROM chunks c JOIN documents d ON d.id = c.document_id"
            )
        )
        return bool(match.scalar_one())

    assert run_in_rolled_back_transaction(db_settings_for(), body) is True


def test_an_empty_heading_path_is_stored(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> Any:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        await make_chunk(connection, tenant, document_id, heading_path=[])
        return (await connection.execute(text("SELECT heading_path FROM chunks"))).scalar_one()

    assert run_in_rolled_back_transaction(db_settings_for(), body) == []


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"char_start": -1, "char_end": 31, "text": "x" * 32}, "ck_chunks_offsets_ordered"),
        ({"char_start": 5, "char_end": 5, "text": ""}, "ck_chunks_offsets_ordered"),
        # An end before the start also makes the length negative, so both checks fail; which
        # one PostgreSQL reports depends on the order it evaluates them in. Either refuses it.
        (
            {"char_start": 6, "char_end": 5, "text": ""},
            "ck_chunks_offsets_ordered|ck_chunks_text_matches_offsets",
        ),
        ({"char_end": 10}, "ck_chunks_text_matches_offsets"),
        ({"text": CONTENT + "x"}, "ck_chunks_text_matches_offsets"),
        ({"ordinal": -1}, "ck_chunks_ordinal_not_negative"),
        ({"document_version": 0}, "ck_chunks_document_version_positive"),
        ({"heading_path": ["Runbook", None]}, "ck_chunks_heading_path_flat_no_nulls"),
        ({"heading_path": [["a"], ["b"]]}, "ck_chunks_heading_path_flat_no_nulls"),
    ],
)
def test_a_chunk_that_breaks_a_check_is_refused(
    db_settings_for: Callable[..., Settings], overrides: dict[str, Any], constraint: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        await make_chunk(connection, tenant, document_id, **overrides)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert getattr(caught.value.orig, "sqlstate", None) == CHECK_VIOLATION
    assert server_field(caught.value, "constraint_name") in constraint.split("|")


@pytest.mark.parametrize(
    "column",
    [
        "tenant_id",
        "document_id",
        "document_version",
        "ordinal",
        "heading_path",
        "char_start",
        "char_end",
        "text",
    ],
)
def test_a_chunk_without_a_required_value_is_refused(
    db_settings_for: Callable[..., Settings], column: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        missing: dict[str, Any] = {column: None}
        target = missing.pop("document_id", document_id)
        await make_chunk(connection, tenant, target, **missing)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert getattr(caught.value.orig, "sqlstate", None) == NOT_NULL_VIOLATION
    # The column this case leaves empty, not another one on the way to it.
    assert server_field(caught.value, "column_name") == column


def test_a_chunk_cannot_belong_to_another_tenants_document(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        document_id = await make_document(connection, acme, content=CONTENT)
        await make_chunk(connection, other, document_id)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, "fk_chunks_document")


def test_two_chunks_of_one_document_cannot_share_an_ordinal(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        await make_chunk(connection, tenant, document_id)
        await make_chunk(connection, tenant, document_id)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, UNIQUE_VIOLATION, "uq_chunks_document_ordinal")


def test_two_documents_can_each_have_a_chunk_with_the_same_ordinal(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> int:
        tenant = await make_tenant(connection, "acme")
        for _ in range(2):
            document_id = await make_document(connection, tenant, content=CONTENT)
            await make_chunk(connection, tenant, document_id, ordinal=0)
        return await count(connection, "chunks")

    assert run_in_rolled_back_transaction(db_settings_for(), body) == 2


def test_one_chunk_has_at_most_one_vector_per_model(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        chunk_id = await make_chunk(connection, tenant, document_id)
        await embed(connection, chunk_id, [1.0, 0.0])
        await embed(connection, chunk_id, [0.0, 1.0])

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, UNIQUE_VIOLATION, "pk_chunk_embeddings")


@pytest.mark.parametrize(
    ("chunk", "model", "sqlstate", "constraint"),
    [
        ("missing", MODEL, FOREIGN_KEY_VIOLATION, "fk_chunk_embeddings_chunk"),
        ("real", "", CHECK_VIOLATION, "ck_chunk_embeddings_model_id_not_empty"),
    ],
)
def test_a_vector_needs_a_chunk_and_a_model_id(
    db_settings_for: Callable[..., Settings],
    chunk: str,
    model: str,
    sqlstate: str,
    constraint: str,
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        chunk_id = await make_chunk(connection, tenant, document_id)
        if chunk == "missing":
            chunk_id = "3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b"
        await embed(connection, chunk_id, [1.0, 0.0], model=model)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, sqlstate, constraint)


def test_a_vector_cannot_be_missing(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        chunk_id = await make_chunk(connection, tenant, document_id)
        await connection.execute(
            text(
                "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
                "VALUES (:chunk_id, :model, NULL)"
            ),
            {"chunk_id": chunk_id, "model": MODEL},
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert getattr(caught.value.orig, "sqlstate", None) == NOT_NULL_VIOLATION


@pytest.mark.parametrize("literal", ["[]", "[NaN]", "[1,Infinity]", "not a vector"])
def test_text_that_is_not_a_vector_is_refused_by_the_database_too(
    db_settings_for: Callable[..., Settings], literal: str
) -> None:
    # The helper refuses these before a query; the cast to `vector` refuses them if one gets
    # past it.
    async def body(connection: AsyncConnection) -> None:
        await connection.execute(text(f"SELECT {vector_parameter('value')}"), {"value": literal})

    with pytest.raises(DBAPIError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    # Class 22, data exception: the value was refused, not the statement.
    assert str(getattr(caught.value.orig, "sqlstate", "")).startswith("22")


def test_vectors_are_ordered_by_cosine_distance_as_sent(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[int]:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        for ordinal, values in enumerate([[0.0, 1.0], [1.0, 0.0], [0.7, 0.7]]):
            chunk_id = await make_chunk(connection, tenant, document_id, ordinal=ordinal)
            await embed(connection, chunk_id, values)
        rows = await connection.execute(
            text(
                "SELECT c.ordinal FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id "
                f"ORDER BY e.embedding <=> {vector_parameter('query')}"
            ),
            {"query": vector_literal([1.0, 0.1])},
        )
        return [int(ordinal) for ordinal in rows.scalars()]

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [1, 2, 0]


def test_deleting_a_document_deletes_its_chunks_and_their_vectors_only(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[int, int, int, int]:
        tenant = await make_tenant(connection, "acme")
        deleted = await make_document(connection, tenant, content=CONTENT)
        kept = await make_document(connection, tenant, content=CONTENT)
        for document_id in (deleted, kept):
            for ordinal in (0, 1):
                chunk_id = await make_chunk(connection, tenant, document_id, ordinal=ordinal)
                await embed(connection, chunk_id, [1.0, float(ordinal)])
                await embed(connection, chunk_id, [0.5], model="other-model-v2")
        # One statement, as the document delete is: the chunks and vectors go with it.
        await connection.execute(text("DELETE FROM documents WHERE id = :id"), {"id": deleted})
        return (
            await count(connection, "documents"),
            await count(connection, "chunks"),
            await count(connection, "chunk_embeddings"),
            int(
                (
                    await connection.execute(
                        text("SELECT count(*) FROM chunks WHERE document_id = :id"),
                        {"id": deleted},
                    )
                ).scalar_one()
            ),
        )

    assert run_in_rolled_back_transaction(db_settings_for(), body) == (1, 2, 4, 0)


def test_deleting_a_chunk_deletes_its_vectors(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> int:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant, content=CONTENT)
        chunk_id = await make_chunk(connection, tenant, document_id)
        await embed(connection, chunk_id, [1.0, 0.0])
        await connection.execute(text("DELETE FROM chunks WHERE id = :id"), {"id": chunk_id})
        return await count(connection, "chunk_embeddings")

    assert run_in_rolled_back_transaction(db_settings_for(), body) == 0
