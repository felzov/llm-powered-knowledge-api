"""An upload is chunked, embedded and stored whole, or not at all.

Real PostgreSQL, fake embedders.
"""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.vectors import vector_literal, vector_parameter
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.providers.errors import (
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api

# Stands in for document text: must never appear in a log line or an error body.
CANARY = "CANARY-ingest-3b7d"
CONTENT = (
    "# Runbook\n\nIntro.\n\n"
    "## Restart\n\nStop the worker, then start it.\n\n"
    "```sh\n# not a heading\nsystemctl restart worker\n```\n\n"
    "### Café 数据\n\n" + CANARY + "\n"
)
TABLES = ("documents", "document_groups", "chunks", "chunk_embeddings")


def headers(key: str, groups: str = "staff") -> dict[str, str]:
    return {
        **bearer(key),
        "Content-Type": "text/markdown",
        "Document-Title": "Runbook",
        "Document-Groups": groups,
    }


def envelope(code: ErrorCode) -> dict[str, Any]:
    return {"error": {"code": code.value, "message": MESSAGES[code]}}


async def counts(engine: AsyncEngine) -> dict[str, int]:
    async with engine.connect() as connection:
        return {
            table: int(
                (await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
            )
            for table in TABLES
        }


NOTHING = dict.fromkeys(TABLES, 0)


class ReshapingEmbedder(FakeEmbedder):
    """A fake whose answer has been bent by `reshape`: an embedder that misbehaves."""

    def __init__(self, reshape: Callable[[list[list[float]]], list[list[float]]]) -> None:
        super().__init__()
        self._reshape = reshape

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._reshape(await super().embed_documents(texts))


def test_an_upload_stores_its_chunks_and_one_vector_each(
    db_settings_for: Callable[..., Settings],
) -> None:
    embedder = FakeEmbedder()
    expected = chunk_document(CONTENT, "text/markdown", max_chars=1500)
    expected_vectors = asyncio.run(FakeEmbedder().embed_documents([c.text for c in expected]))

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        async with engine.connect() as connection:
            chunks = await connection.execute(
                text(
                    "SELECT c.ordinal, c.heading_path, c.char_start, c.char_end, c.text, "
                    "c.document_version, c.tenant_id = d.tenant_id, "
                    "c.text = substr(d.content, c.char_start + 1, c.char_end - c.char_start) "
                    "FROM chunks c JOIN documents d ON d.id = c.document_id ORDER BY c.ordinal"
                )
            )
            # Each vector is compared with the fake's vector for its own chunk's text: a vector
            # stored under another chunk would not match.
            vectors = []
            for chunk, vector in zip(expected, expected_vectors, strict=True):
                row = await connection.execute(
                    text(
                        "SELECT c.ordinal, e.embedding_model_id, vector_dims(e.embedding), "
                        f"e.embedding = {vector_parameter('own')} "
                        "FROM chunk_embeddings e JOIN chunks c ON c.id = e.chunk_id "
                        "WHERE c.ordinal = :ordinal"
                    ),
                    {"ordinal": chunk.ordinal, "own": vector_literal(vector)},
                )
                vectors.append(row.one())
            return response.status_code, list(chunks.all()), vectors

    status, chunks, vectors = run_api(db_settings_for(), scenario, embedder=embedder)

    assert status == 201
    assert [
        (row.ordinal, tuple(row.heading_path), row.char_start, row.char_end, row.text)
        for row in chunks
    ] == [(c.ordinal, c.heading_path, c.char_start, c.char_end, c.text) for c in expected]
    # A section per heading; the fence's `#` line is not one.
    assert [c.heading_path for c in expected] == [
        ("Runbook",),
        ("Runbook", "Restart"),
        ("Runbook", "Restart", "Café 数据"),
    ]
    # Every stored chunk is the stored text at its offsets, in its document's tenant and version.
    for row in chunks:
        assert row[5:] == (1, True, True)
    assert vectors == [(c.ordinal, "fake-embedder-v1", 8, True) for c in expected]
    # One call for the whole document.
    assert (embedder.calls, embedder.texts_embedded) == (1, len(expected))


def test_the_chunk_cap_comes_from_settings(db_settings_for: Callable[..., Settings]) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> int:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return (await counts(engine))["chunks"]

    chunks = run_api(db_settings_for(chunk_max_chars=40), scenario)

    assert chunks == len(chunk_document(CONTENT, "text/markdown", max_chars=40))
    assert chunks > 3


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (ProviderUnavailableError(), 503, ErrorCode.PROVIDER_UNAVAILABLE),
        (ProviderTimeoutError(), 504, ErrorCode.PROVIDER_TIMEOUT),
        (ProviderError(), 503, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_an_embedding_failure_stores_nothing(
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
    fault: ProviderError,
    status: int,
    code: ErrorCode,
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response, await counts(engine)

    with capturing_all_logs(caplog):
        response, stored = run_api(
            db_settings_for(), scenario, embedder=FakeEmbedder(faults=[fault])
        )

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert stored == NOTHING
    logged = captured_log_text(caplog)
    assert "nothing stored" in logged
    assert CANARY not in logged
    assert CANARY not in response.text


@pytest.mark.parametrize(
    "reshape",
    [
        lambda vectors: vectors[:-1],
        lambda vectors: [*vectors, vectors[0]],
        lambda vectors: [vector[:-1] for vector in vectors],
        lambda vectors: [[*vector, 0.5] for vector in vectors],
        lambda vectors: [[float("nan")] * len(vector) for vector in vectors],
        lambda vectors: [[0.0] * len(vector) for vector in vectors],
        lambda vectors: None,
        lambda vectors: [0.5 for _ in vectors],
        lambda vectors: [[None] * len(vector) for vector in vectors],
    ],
    ids=[
        "one short",
        "one extra",
        "too few dims",
        "too many dims",
        "nan",
        "all zero",
        "none",
        "numbers, not vectors",
        "none in a vector",
    ],
)
def test_vectors_that_cannot_be_stored_or_searched_store_nothing(
    db_settings_for: Callable[..., Settings],
    reshape: Callable[[list[list[float]]], list[list[float]]],
) -> None:
    # A vector of the wrong size would be stored without complaint (the column has no size)
    # and make every later search of the tenant fail: refused here instead.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response, await counts(engine)

    response, stored = run_api(db_settings_for(), scenario, embedder=ReshapingEmbedder(reshape))

    assert response.status_code == 503
    assert response.json() == envelope(ErrorCode.PROVIDER_UNAVAILABLE)
    assert stored == NOTHING


def test_the_embedders_own_dimension_and_model_id_are_used(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, set[tuple[str, int]]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT DISTINCT embedding_model_id, vector_dims(embedding) "
                    "FROM chunk_embeddings"
                )
            )
            return response.status_code, {(row[0], row[1]) for row in rows}

    embedder = FakeEmbedder(dimension=16, model_id="fake-b")
    status, stored = run_api(db_settings_for(), scenario, embedder=embedder)

    assert (status, stored) == (201, {("fake-b", 16)})


def test_vectors_of_another_embedders_size_are_refused(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The fake's default size, 8, from an embedder that says it makes 16.
    class EightUnderSixteen(FakeEmbedder):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return await FakeEmbedder().embed_documents(texts)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response.status_code, await counts(engine)

    embedder = EightUnderSixteen(dimension=16)
    status, stored = run_api(db_settings_for(), scenario, embedder=embedder)

    assert (status, stored) == (503, NOTHING)


def test_a_document_with_too_many_chunks_is_refused_before_embedding(
    db_settings_for: Callable[..., Settings],
) -> None:
    embedder = FakeEmbedder()
    chunks = len(chunk_document(CONTENT, "text/markdown", max_chars=1500))

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response, await counts(engine)

    settings = db_settings_for(max_chunks_per_document=chunks - 1)
    response, stored = run_api(settings, scenario, embedder=embedder)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.TOO_MANY_CHUNKS)
    assert stored == NOTHING
    assert embedder.calls == 0


def test_a_document_exactly_at_the_chunk_cap_is_stored(
    db_settings_for: Callable[..., Settings],
) -> None:
    chunks = len(chunk_document(CONTENT, "text/markdown", max_chars=1500))

    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> int:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response.status_code

    assert run_api(db_settings_for(max_chunks_per_document=chunks), scenario) == 201


@pytest.mark.parametrize("case", ["duplicate", "unknown group"])
def test_an_upload_that_stores_nothing_new_never_reaches_the_embedder(
    db_settings_for: Callable[..., Settings], case: str
) -> None:
    embedder = FakeEmbedder()

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, int, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        first = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        assert first.status_code == 201
        calls_before = embedder.calls
        groups = "staff" if case == "duplicate" else "nowhere"
        second = await client.post(
            "/documents", content=CONTENT.encode(), headers=headers(key, groups=groups)
        )
        return second.status_code, embedder.calls - calls_before, await counts(engine)

    status, calls, stored = run_api(db_settings_for(), scenario, embedder=embedder)

    assert status == (200 if case == "duplicate" else 422)
    assert calls == 0
    chunks = len(chunk_document(CONTENT, "text/markdown", max_chars=1500))
    assert stored == {
        "documents": 1,
        "document_groups": 1,
        "chunks": chunks,
        "chunk_embeddings": chunks,
    }


@pytest.mark.parametrize("table", ["chunks", "chunk_embeddings"])
def test_a_database_error_while_storing_chunks_stores_nothing(
    db_settings_for: Callable[..., Settings], table: str
) -> None:
    # The database refuses the chunks, or their vectors, after the document and its links were
    # written in the same transaction: all of them go.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.begin() as connection:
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
            response = await client.post(
                "/documents", content=CONTENT.encode(), headers=headers(key)
            )
            return response, await counts(engine)
        finally:
            async with engine.begin() as connection:
                await connection.execute(text("DROP FUNCTION refuse_row() CASCADE"))

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == 500
    assert response.json() == envelope(ErrorCode.INTERNAL_ERROR)
    assert CANARY not in response.text
    assert stored == NOTHING


def test_deleting_a_document_through_the_api_deletes_its_chunks_and_vectors(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[dict[str, int], int, dict[str, int]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        kept = await client.post(
            "/documents", content=b"# Kept\n\nOther text.\n", headers=headers(key)
        )
        deleted = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        before = await counts(engine)
        response = await client.delete(f"/documents/{deleted.json()['id']}", headers=bearer(key))
        assert kept.status_code == 201
        return before, response.status_code, await counts(engine)

    before, status, after = run_api(db_settings_for(), scenario)

    chunks = len(chunk_document(CONTENT, "text/markdown", max_chars=1500))
    assert status == 204
    assert before["chunks"] == chunks + 1
    assert after == {"documents": 1, "document_groups": 1, "chunks": 1, "chunk_embeddings": 1}


def test_chunk_text_never_appears_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> int:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post("/documents", content=CONTENT.encode(), headers=headers(key))
        return response.status_code

    with capturing_all_logs(caplog):
        status = run_api(db_settings_for(), scenario)

    logged = captured_log_text(caplog)
    assert status == 201
    # The chunk statements are in the captured text, so it could have held their values.
    assert "INSERT INTO chunks" in logged
    assert "INSERT INTO chunk_embeddings" in logged
    assert CANARY not in logged
