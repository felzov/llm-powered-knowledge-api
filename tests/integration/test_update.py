"""Updating a document: a new version whose chunks replace the old ones in one transaction.

Real PostgreSQL, fake embedders, the service called directly (the route comes in P7 S2). A search
made while an update is still open sees the old chunks, and after the commit the new ones: never
a mix (PLAN P7 criterion 2).
"""

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.chunks import insert_chunks as real_insert_chunks
from knowledge_api.data.retrieval import retrieve_visible_passages
from knowledge_api.data.vectors import vector_literal, vector_parameter
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.documents import (
    DocumentReplacement,
    NewDocument,
    document_replacement,
    parse_replacement_headers,
)
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers.errors import (
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services import documents as service_module
from knowledge_api.services.documents import DocumentService
from tests.integration.conftest import run_with_engine
from tests.integration.test_ingest import ReshapingEmbedder
from tests.integration.test_schema import insert, make_tenant
from tests.migration_helpers import migrate

OLD_CANARY = "CANARY-update-old-4c19"
NEW_CANARY = "CANARY-update-new-8e52"
OLD = "# Runbook\n\n## Restart\n\nStop the worker. " + OLD_CANARY + "\n\n## Rotate\n\nKeys.\n"
NEW = "# Runbook\n\n## Restart\n\nDrain first, then stop. " + NEW_CANARY + "\n"
CHUNK_MAX_CHARS = 1000
OTHER_MODEL = "other-model-v1"


@dataclass(frozen=True)
class World:
    alice: Principal
    # Same tenant, another group; another tenant; same tenant, no group at all.
    bob: Principal
    carol: Principal
    dave: Principal
    document_id: UUID


def service(engine: AsyncEngine, embedder: FakeEmbedder | None = None) -> DocumentService:
    return DocumentService(
        engine,
        embedder or FakeEmbedder(),
        chunk_max_chars=CHUNK_MAX_CHARS,
        max_chunks_per_document=200,
    )


def replacement(
    content: str, title: str = "Runbook v2", content_type: str = "text/markdown"
) -> DocumentReplacement:
    headers = parse_replacement_headers(content_type=content_type, title=title)
    return document_replacement(headers, content.encode())


async def world(engine: AsyncEngine) -> World:
    await migrate(engine, "down", "base")
    await migrate(engine, "up", "head")
    async with engine.begin() as connection:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        board = await insert(connection, "groups", tenant_id=acme.id, slug="board")
        bob = await insert(connection, "principals", tenant_id=acme.id, name="bob")
        await insert(
            connection, "principal_groups", tenant_id=acme.id, principal_id=bob, group_id=board
        )
    alice = Principal(id=acme.principal_id, tenant_id=acme.id, group_ids=frozenset({acme.group_id}))
    stored = await service(engine).create(
        alice,
        NewDocument(
            title="Runbook",
            media_type="text/markdown",
            group_slugs=frozenset({"staff"}),
            content=OLD,
            checksum_sha256="0" * 64,
            byte_size=len(OLD.encode()),
        ),
    )
    return World(
        alice=alice,
        bob=Principal(id=bob, tenant_id=acme.id, group_ids=frozenset({board})),
        carol=Principal(
            id=other.principal_id, tenant_id=other.id, group_ids=frozenset({other.group_id})
        ),
        dave=Principal(id=uuid4(), tenant_id=acme.id, group_ids=frozenset()),
        document_id=stored.id,
    )


async def state(engine: AsyncEngine, document_id: UUID) -> dict[str, Any]:
    """Everything stored about the document: its row, its links, its chunks and vectors."""
    async with engine.connect() as connection:
        document = (
            await connection.execute(
                text(
                    "SELECT version, title, media_type, content, checksum_sha256, byte_size, "
                    "updated_at > created_at AS touched FROM documents WHERE id = :id"
                ),
                {"id": document_id},
            )
        ).one()
        groups = (
            await connection.execute(
                text("SELECT group_id FROM document_groups WHERE document_id = :id"),
                {"id": document_id},
            )
        ).scalars()
        chunks = (
            await connection.execute(
                text(
                    "SELECT id, document_version, text FROM chunks "
                    "WHERE document_id = :id ORDER BY ordinal"
                ),
                {"id": document_id},
            )
        ).all()
        vectors = (
            await connection.execute(
                text("SELECT chunk_id, embedding_model_id FROM chunk_embeddings ORDER BY 1, 2")
            )
        ).all()
        paths = (
            await connection.execute(
                text(
                    "SELECT id, text, heading_path FROM chunks "
                    "WHERE document_id = :id ORDER BY ordinal"
                ),
                {"id": document_id},
            )
        ).all()
    return {
        "document": tuple(document),
        "groups": sorted(groups),
        "chunks": [tuple(row) for row in chunks],
        "vectors": [tuple(row) for row in vectors],
        "chunk_paths": [tuple(row) for row in paths],
    }


async def search(
    engine: AsyncEngine, principal: Principal, content: str
) -> set[tuple[UUID, int, str]]:
    """Every chunk the caller finds, as (id, version, title): the title comes from the document
    row, the rest from the chunk, so a chunk shown under another version's title is seen."""
    first = chunk_document(content, "text/markdown", max_chars=CHUNK_MAX_CHARS)[0].text
    (vector,) = await FakeEmbedder().embed_documents([first])
    async with engine.connect() as connection:
        passages = await retrieve_visible_passages(
            connection, principal, vector, FakeEmbedder().model_id, 10
        )
    return {(p.chunk.chunk_id, p.chunk.document_version, p.chunk.title) for p in passages}


def test_an_update_is_a_new_version_whose_chunks_replace_the_old_ones(
    db_settings_for: Callable[..., Settings],
) -> None:
    new = replacement(NEW)

    async def scenario(engine: AsyncEngine) -> tuple[Any, ...]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        # A vector of another model for one old chunk: an update must remove it too.
        old_chunk = before["chunks"][0][0]
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
                    f"VALUES (:id, :model, {vector_parameter('v')})"
                ),
                {"id": old_chunk, "model": OTHER_MODEL, "v": vector_literal([1.0, 0.0, 0.0])},
            )
        updated = await service(engine).update(w.alice, w.document_id, new)
        return (
            before,
            await state(engine, w.document_id),
            updated,
            await search(engine, w.alice, NEW),
        )

    before, after, updated, found = run_with_engine(db_settings_for(), scenario)

    expected = chunk_document(NEW, "text/markdown", max_chars=CHUNK_MAX_CHARS)
    assert (updated.version, updated.checksum_sha256, updated.byte_size) == (
        2,
        new.checksum_sha256,
        new.byte_size,
    )
    assert after["document"] == (
        2,
        "Runbook v2",
        "text/markdown",
        NEW,
        new.checksum_sha256,
        new.byte_size,
        True,
    )
    # Who may read it did not change.
    assert after["groups"] == before["groups"]
    assert [(version, chunk_text) for _, version, chunk_text in after["chunks"]] == [
        (2, chunk.text) for chunk in expected
    ]
    new_ids = {chunk_id for chunk_id, _, _ in after["chunks"]}
    old_ids = {chunk_id for chunk_id, _, _ in before["chunks"]}
    assert not new_ids & old_ids
    # One vector per new chunk, of the embedder in use; none of any model for an old chunk.
    assert after["vectors"] == sorted((chunk_id, "fake-embedder-v1") for chunk_id in new_ids)
    assert found == {(chunk_id, 2, "Runbook v2") for chunk_id in new_ids}
    assert all(OLD_CANARY not in chunk_text for _, _, chunk_text in after["chunks"])


def test_the_same_bytes_again_are_still_a_new_version_with_new_chunks(
    db_settings_for: Callable[..., Settings],
) -> None:
    # P7-D3: this is how a document is re-chunked with today's settings.
    async def scenario(engine: AsyncEngine) -> tuple[dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        await service(engine).update(w.alice, w.document_id, replacement(OLD, title="Runbook"))
        return before, await state(engine, w.document_id)

    before, after = run_with_engine(db_settings_for(), scenario)

    assert after["document"][0] == 2
    assert [t for _, _, t in after["chunks"]] == [t for _, _, t in before["chunks"]]
    assert not {c for c, _, _ in after["chunks"]} & {c for c, _, _ in before["chunks"]}


@pytest.mark.parametrize("who", ["another tenant", "another group", "no groups", "no such id"])
def test_a_document_the_caller_may_not_read_is_not_found_and_stays_as_it_was(
    who: str, db_settings_for: Callable[..., Settings]
) -> None:
    embedder = FakeEmbedder()

    async def scenario(engine: AsyncEngine) -> tuple[ErrorCode, dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        caller, document_id = {
            "another tenant": (w.carol, w.document_id),
            "another group": (w.bob, w.document_id),
            "no groups": (w.dave, w.document_id),
            "no such id": (w.alice, uuid4()),
        }[who]
        with pytest.raises(DomainError) as refused:
            await service(engine, embedder).update(caller, document_id, replacement(NEW))
        return refused.value.code, before, await state(engine, w.document_id)

    code, before, after = run_with_engine(db_settings_for(), scenario)

    assert code is ErrorCode.NOT_FOUND
    assert after == before
    # Refused before any embedding.
    assert embedder.calls == 0


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (ProviderTimeoutError(), ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), ErrorCode.PROVIDER_UNAVAILABLE),
    ],
    ids=["timeout", "unavailable"],
)
def test_an_embedder_failure_leaves_the_old_version_whole(
    fault: ProviderError, code: ErrorCode, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(engine: AsyncEngine) -> tuple[ErrorCode, dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        failing = service(engine, FakeEmbedder(faults=[fault]))
        with pytest.raises(DomainError) as refused:
            await failing.update(w.alice, w.document_id, replacement(NEW))
        return refused.value.code, before, await state(engine, w.document_id)

    refused, before, after = run_with_engine(db_settings_for(), scenario)

    assert refused is code
    assert after == before


def test_too_many_chunks_is_refused_before_embedding_and_changes_nothing(
    db_settings_for: Callable[..., Settings],
) -> None:
    embedder = FakeEmbedder()
    many = "# Many\n\n" + "".join(f"## Part {i}\n\nText {i}.\n\n" for i in range(3))

    async def scenario(engine: AsyncEngine) -> tuple[ErrorCode, dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        capped = DocumentService(
            engine, embedder, chunk_max_chars=CHUNK_MAX_CHARS, max_chunks_per_document=2
        )
        with pytest.raises(DomainError) as refused:
            await capped.update(w.alice, w.document_id, replacement(many))
        return refused.value.code, before, await state(engine, w.document_id)

    code, before, after = run_with_engine(db_settings_for(), scenario)

    assert code is ErrorCode.TOO_MANY_CHUNKS
    assert after == before
    assert embedder.calls == 0


class MeanwhileEmbedder(FakeEmbedder):
    """Runs `meanwhile` while it embeds: something another request does in that time."""

    def __init__(self, meanwhile: Callable[[], Awaitable[None]]) -> None:
        super().__init__()
        self._meanwhile = meanwhile

    async def embed_documents(self, texts: Any) -> list[list[float]]:
        await self._meanwhile()
        return await super().embed_documents(texts)


@pytest.mark.parametrize("change", ["deleted", "unshared"])
def test_a_document_deleted_or_unshared_while_embedding_is_not_found_and_nothing_is_written(
    change: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(engine: AsyncEngine) -> tuple[ErrorCode, dict[str, Any], int]:
        w = await world(engine)

        async def meanwhile() -> None:
            statement = (
                "DELETE FROM documents WHERE id = :id"
                if change == "deleted"
                else "DELETE FROM document_groups WHERE document_id = :id"
            )
            async with engine.begin() as connection:
                await connection.execute(text(statement), {"id": w.document_id})

        racing = service(engine, MeanwhileEmbedder(meanwhile))
        with pytest.raises(DomainError) as refused:
            await racing.update(w.alice, w.document_id, replacement(NEW))
        async with engine.connect() as connection:
            versions = (
                await connection.execute(
                    text("SELECT count(*) FROM chunks WHERE document_version = 2")
                )
            ).scalar_one()
        return refused.value.code, await _maybe_state(engine, w.document_id), int(versions)

    code, after, new_chunks = run_with_engine(db_settings_for(), scenario)

    assert code is ErrorCode.NOT_FOUND
    assert new_chunks == 0
    if change == "unshared":
        # Still version 1 with its old chunks: the update wrote nothing.
        assert after["document"][0] == 1
        assert all(version == 1 for _, version, _ in after["chunks"])


async def _maybe_state(engine: AsyncEngine, document_id: UUID) -> dict[str, Any]:
    async with engine.connect() as connection:
        exists = (
            await connection.execute(
                text("SELECT count(*) FROM documents WHERE id = :id"), {"id": document_id}
            )
        ).scalar_one()
    return await state(engine, document_id) if exists else {}


class Paused:
    """Holds the first update open inside its transaction, right after its new chunks are in."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.release = asyncio.Event()
        self.calls = 0

    async def insert_chunks(self, *args: Any, **kwargs: Any) -> None:
        await real_insert_chunks(*args, **kwargs)
        self.calls += 1
        if self.calls == 1:
            self.reached.set()
            await self.release.wait()


# Every wait below is bounded: an update that fails before it pauses must fail the test, not
# leave it waiting for a pause that never comes.
WAIT_S = 10.0


async def until_paused(paused: Paused, update: asyncio.Task[Any]) -> None:
    """Returns once `update` holds its transaction open; raises what it raised if it ended first."""
    reached = asyncio.ensure_future(paused.reached.wait())
    done, _ = await asyncio.wait({reached, update}, timeout=WAIT_S, return_when="FIRST_COMPLETED")
    if reached not in done:
        reached.cancel()
        if update in done:
            update.result()
        raise AssertionError("the update never reached its pause")


def test_a_search_during_an_update_sees_the_old_chunks_until_the_commit_then_only_the_new(
    db_settings_for: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    paused = Paused()

    async def scenario(engine: AsyncEngine) -> tuple[Any, ...]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        old = {(chunk_id, 1, "Runbook") for chunk_id, _, _ in before["chunks"]}
        monkeypatch.setattr(service_module, "insert_chunks", paused.insert_chunks)
        update = asyncio.create_task(
            service(engine).update(w.alice, w.document_id, replacement(NEW))
        )
        await until_paused(paused, update)
        # The row is updated, the old chunks deleted and the new ones inserted: none committed.
        during = await search(engine, w.alice, OLD) | await search(engine, w.alice, NEW)
        row_during = (await state(engine, w.document_id))["document"]
        paused.release.set()
        await asyncio.wait_for(update, WAIT_S)
        after = await search(engine, w.alice, OLD) | await search(engine, w.alice, NEW)
        chunks_after = (await state(engine, w.document_id))["chunks"]
        new = {(chunk_id, 2, "Runbook v2") for chunk_id, _, _ in chunks_after}
        return before, old, during, row_during, new, after

    before, old, during, row_during, new, after = run_with_engine(db_settings_for(), scenario)

    # k = 10 holds every chunk of the document: each search sees the whole set.
    assert len(before["chunks"]) < 10
    assert old
    assert during == old
    assert row_during == before["document"]
    assert after == new
    assert not {c for c, _, _ in old} & {c for c, _, _ in new}


async def until_waiting_on_a_lock(engine: AsyncEngine) -> None:
    """Returns once a session of this database waits on a lock: the second update's UPDATE."""
    async with asyncio.timeout(WAIT_S):
        while True:
            async with engine.connect() as connection:
                waiting = (
                    await connection.execute(
                        text(
                            "SELECT count(*) FROM pg_stat_activity "
                            "WHERE datname = current_database() AND wait_event_type = 'Lock'"
                        )
                    )
                ).scalar_one()
            if waiting:
                return
            await asyncio.sleep(0.02)


def test_two_updates_at_once_are_two_versions_one_after_the_other(
    db_settings_for: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    paused = Paused()
    second_text = "# Runbook\n\n## Restart\n\nThe second update's text.\n"

    async def scenario(engine: AsyncEngine) -> tuple[Any, ...]:
        w = await world(engine)
        monkeypatch.setattr(service_module, "insert_chunks", paused.insert_chunks)
        first = asyncio.create_task(
            service(engine).update(w.alice, w.document_id, replacement(NEW))
        )
        await until_paused(paused, first)
        # Waits on the first one's row lock once it has embedded.
        second = asyncio.create_task(
            service(engine).update(w.alice, w.document_id, replacement(second_text))
        )
        await until_waiting_on_a_lock(engine)
        assert not second.done()
        paused.release.set()
        versions = (
            (await asyncio.wait_for(first, WAIT_S)).version,
            (await asyncio.wait_for(second, WAIT_S)).version,
        )
        return versions, await state(engine, w.document_id)

    versions, after = run_with_engine(db_settings_for(), scenario)

    assert versions == (2, 3)
    assert after["document"][0] == 3
    expected = chunk_document(second_text, "text/markdown", max_chars=CHUNK_MAX_CHARS)
    assert [(version, t) for _, version, t in after["chunks"]] == [(3, c.text) for c in expected]
    assert len(after["vectors"]) == len(expected)


@pytest.mark.parametrize("table", ["chunks", "chunk_embeddings"])
def test_a_database_error_while_storing_the_new_version_changes_nothing(
    table: str, db_settings_for: Callable[..., Settings]
) -> None:
    # The row is updated and the old chunks deleted before the insert fails: all of it must go.
    async def scenario(engine: AsyncEngine) -> tuple[dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
                    f"SELECT id, :model, {vector_parameter('v')} FROM chunks LIMIT 1"
                ),
                {"model": OTHER_MODEL, "v": vector_literal([1.0, 0.0, 0.0])},
            )
            await connection.execute(
                text(
                    "CREATE FUNCTION refuse_row() RETURNS trigger LANGUAGE plpgsql "
                    "AS $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$"
                )
            )
            await connection.execute(
                text(
                    f"CREATE TRIGGER refuse_row BEFORE INSERT ON {table} "
                    "FOR EACH ROW EXECUTE FUNCTION refuse_row()"
                )
            )
        try:
            before = await state(engine, w.document_id)
            with pytest.raises(DBAPIError):
                await service(engine).update(w.alice, w.document_id, replacement(NEW))
            return before, await state(engine, w.document_id)
        finally:
            async with engine.begin() as connection:
                await connection.execute(text("DROP FUNCTION refuse_row() CASCADE"))

    before, after = run_with_engine(db_settings_for(), scenario)

    assert {model for _, model in before["vectors"]} == {"fake-embedder-v1", OTHER_MODEL}
    assert after == before


def test_an_update_to_plain_text_is_stored_and_chunked_as_plain_text(
    db_settings_for: Callable[..., Settings],
) -> None:
    plain = "# Not a heading here\n\nJust lines of text.\n"

    async def scenario(engine: AsyncEngine) -> dict[str, Any]:
        w = await world(engine)
        await service(engine).update(
            w.alice, w.document_id, replacement(plain, content_type="text/plain")
        )
        return await state(engine, w.document_id)

    after = run_with_engine(db_settings_for(), scenario)

    expected = chunk_document(plain, "text/plain", max_chars=CHUNK_MAX_CHARS)
    # Chunked as Markdown, the first line would be a heading: the two rules differ here.
    assert chunk_document(plain, "text/markdown", max_chars=CHUNK_MAX_CHARS)[0].heading_path
    assert all(not chunk.heading_path for chunk in expected)
    assert after["document"][2] == "text/plain"
    assert [(t, p) for _, t, p in after["chunk_paths"]] == [
        (c.text, list(c.heading_path)) for c in expected
    ]


def test_vectors_of_the_wrong_size_on_an_update_are_refused_and_change_nothing(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(engine: AsyncEngine) -> tuple[ErrorCode, dict[str, Any], dict[str, Any]]:
        w = await world(engine)
        before = await state(engine, w.document_id)
        bent = service(engine, ReshapingEmbedder(lambda vectors: [[*v, 0.0] for v in vectors]))
        with pytest.raises(DomainError) as refused:
            await bent.update(w.alice, w.document_id, replacement(NEW))
        return refused.value.code, before, await state(engine, w.document_id)

    code, before, after = run_with_engine(db_settings_for(), scenario)

    assert code is ErrorCode.PROVIDER_UNAVAILABLE
    assert after == before


def test_a_document_stored_without_chunks_gets_them_by_an_update(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Phase 2 stored documents without chunks (P3-D5); an update chunks and embeds them (P7-D3).
    async def scenario(engine: AsyncEngine) -> tuple[dict[str, Any], set[tuple[UUID, int, str]]]:
        w = await world(engine)
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM chunks WHERE document_id = :id"), {"id": w.document_id}
            )
        assert (await state(engine, w.document_id))["chunks"] == []
        await service(engine).update(w.alice, w.document_id, replacement(NEW))
        return await state(engine, w.document_id), await search(engine, w.alice, NEW)

    after, found = run_with_engine(db_settings_for(), scenario)

    expected = chunk_document(NEW, "text/markdown", max_chars=CHUNK_MAX_CHARS)
    assert [(v, t) for _, v, t in after["chunks"]] == [(2, c.text) for c in expected]
    assert len(after["vectors"]) == len(expected)
    assert found == {(chunk_id, 2, "Runbook v2") for chunk_id, _, _ in after["chunks"]}
