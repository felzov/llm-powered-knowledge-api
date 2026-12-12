"""`POST /search` through HTTP against a real PostgreSQL, with fake embedders.

The fake embedder gives a text the same vector every time, so a query that is exactly a chunk's
text finds that chunk first with a score of 1. Nothing here says anything about how well a real
model ranks.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.domain.search import BODY_MAX_BYTES, K_MAX, QUERY_MAX_CHARS
from knowledge_api.providers.errors import ProviderTimeoutError, ProviderUnavailableError
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.local_embedder import DIMENSION, MODEL_NAME, LocalEmbedder
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api
from tests.unit.test_local_embedder import StubModel

# Stands in for document text and for query text: neither may appear in a log line or a body
# other than the query's own response, which must not hold document text either.
DOCUMENT_CANARY = "CANARY-search-doc-41f0"
QUERY_CANARY = "CANARY-search-query-7c2e"
CONTENT = (
    "# Runbook\n\nIntro.\n\n"
    "## Restart\n\nStop the worker, then start it.\n\n"
    "## Rotate\n\n" + DOCUMENT_CANARY + " rotates the keys.\n"
)
CHUNKS = chunk_document(CONTENT, "text/markdown", max_chars=1500)
RESTART = next(chunk for chunk in CHUNKS if chunk.heading_path == ("Runbook", "Restart"))
FIELDS = {
    "document_id",
    "document_version",
    "title",
    "heading_path",
    "char_start",
    "char_end",
    "score",
}


def upload_headers(key: str, groups: str = "staff", title: str = "Runbook") -> dict[str, str]:
    return {
        **bearer(key),
        "Content-Type": "text/markdown",
        "Document-Title": title,
        "Document-Groups": groups,
    }


async def upload(client: httpx.AsyncClient, key: str, **headers: str) -> str:
    response = await client.post(
        "/documents", content=CONTENT.encode(), headers=upload_headers(key, **headers)
    )
    assert response.status_code == 201
    document_id: str = response.json()["id"]
    return document_id


async def search(client: httpx.AsyncClient, key: str, query: str, **fields: Any) -> httpx.Response:
    return await client.post("/search", json={"query": query, **fields}, headers=bearer(key))


def envelope(code: ErrorCode) -> dict[str, Any]:
    return {"error": {"code": code.value, "message": MESSAGES[code]}}


def test_a_search_finds_the_matching_chunk_as_a_reference_without_its_text(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, httpx.Response]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        return document_id, await search(client, key, RESTART.text)

    document_id, response = run_api(db_settings_for(), scenario)

    assert response.status_code == 200
    results = response.json()["results"]
    assert len(results) == len(CHUNKS)
    assert all(set(result) == FIELDS for result in results)
    assert results[0] == {
        "document_id": document_id,
        "document_version": 1,
        "title": "Runbook",
        "heading_path": ["Runbook", "Restart"],
        "char_start": RESTART.char_start,
        "char_end": RESTART.char_end,
        "score": pytest.approx(1.0),
    }
    assert [result["score"] for result in results] == sorted(
        (result["score"] for result in results), reverse=True
    )
    assert DOCUMENT_CANARY not in response.text
    assert "Stop the worker" not in response.text


def test_k_limits_the_results_and_defaults_to_five(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        # Two documents with the same bytes but different groups: both stored, 2 x 3 chunks.
        await upload(client, key, groups="staff")
        await upload(client, key, groups="all")
        default = await search(client, key, "worker")
        one = await search(client, key, "worker", k=1)
        return len(default.json()["results"]), len(one.json()["results"])

    assert run_api(db_settings_for(), scenario) == (5, 1)


def test_only_documents_the_caller_may_read_are_found(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> dict[str, list[Any]]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["board"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff"])
        mallory = await issue_key(engine, tenant="other", principal="mallory", groups=["board"])
        await upload(client, alice, groups="board")
        found = {}
        for name, key in (("alice", alice), ("bob", bob), ("mallory", mallory)):
            response = await search(client, key, RESTART.text)
            assert response.status_code == 200
            found[name] = response.json()["results"]
        return found

    found = run_api(db_settings_for(), scenario)

    assert len(found["alice"]) == len(CHUNKS)
    # Another group of the same tenant, and the same group slug in another tenant: nothing.
    assert found["bob"] == []
    assert found["mallory"] == []


def test_a_deleted_document_is_never_found(db_settings_for: Callable[..., Settings]) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, int, int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = len((await search(client, key, RESTART.text)).json()["results"])
        deleted = await client.delete(f"/documents/{document_id}", headers=bearer(key))
        assert deleted.status_code == 204
        after = len((await search(client, key, RESTART.text)).json()["results"])
        async with engine.connect() as connection:
            chunks = (await connection.execute(text("SELECT count(*) FROM chunks"))).scalar_one()
            vectors = (
                await connection.execute(text("SELECT count(*) FROM chunk_embeddings"))
            ).scalar_one()
        return before, after, int(chunks), int(vectors)

    assert run_api(db_settings_for(), scenario) == (len(CHUNKS), 0, 0, 0)


INVALID_BODIES = [
    b"",
    b"not json",
    b"{}",
    json.dumps({"query": ""}).encode(),
    json.dumps({"query": "   "}).encode(),
    json.dumps({"query": "a" * (QUERY_MAX_CHARS + 1)}).encode(),
    json.dumps({"query": "q", "k": 0}).encode(),
    json.dumps({"query": "q", "k": K_MAX + 1}).encode(),
    json.dumps({"query": "q", "k": True}).encode(),
    json.dumps({"query": "q", "k": "5"}).encode(),
    json.dumps({"query": "q", "k": 5.0}).encode(),
    json.dumps({"query": "q", "extra": 1}).encode(),
]


def test_an_invalid_body_is_a_422_and_an_oversized_one_a_413(
    db_settings_for: Callable[..., Settings],
) -> None:
    embedder = FakeEmbedder()

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[tuple[int, Any]], tuple[int, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        invalid = []
        for body in INVALID_BODIES:
            response = await client.post("/search", content=body, headers=bearer(key))
            invalid.append((response.status_code, response.json()))
        oversized = await client.post(
            "/search",
            content=json.dumps({"query": "q", "pad": "x" * BODY_MAX_BYTES}).encode(),
            headers=bearer(key),
        )
        return invalid, (oversized.status_code, oversized.json())

    invalid, oversized = run_api(db_settings_for(), scenario, embedder=embedder)

    assert invalid == [(422, envelope(ErrorCode.INVALID_REQUEST))] * len(INVALID_BODIES)
    assert oversized == (413, envelope(ErrorCode.PAYLOAD_TOO_LARGE))
    # Nothing was embedded for a request that was refused.
    assert embedder.calls == 0


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (ProviderTimeoutError(), 504, ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), 503, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
    ids=["timeout", "unavailable"],
)
def test_an_embedder_failure_is_a_provider_error_without_the_query_in_the_log(
    fault: ProviderTimeoutError | ProviderUnavailableError,
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        # No upload: the first embedder call is the search's.
        return await search(client, key, QUERY_CANARY)

    with capturing_all_logs(caplog):
        response = run_api(db_settings_for(), scenario, embedder=FakeEmbedder(faults=[fault]))

    assert response.status_code == status
    assert response.json() == envelope(code)
    logged = captured_log_text(caplog)
    assert f"POST /search {status}" in logged
    assert QUERY_CANARY not in logged


class WrongSizeEmbedder(FakeEmbedder):
    """Documents are embedded as usual; the query gets a vector one value short."""

    async def embed_query(self, text: str) -> list[float]:
        return (await super().embed_query(text))[:-1]


def test_a_query_vector_of_the_wrong_size_is_a_503_not_an_empty_result(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        return await search(client, key, RESTART.text)

    response = run_api(db_settings_for(), scenario, embedder=WrongSizeEmbedder())

    assert response.status_code == 503
    assert response.json() == envelope(ErrorCode.PROVIDER_UNAVAILABLE)


def test_neither_the_query_nor_the_document_text_is_logged(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> list[int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        statuses = []
        for fields in ({}, {"k": 0}):
            response = await search(client, key, QUERY_CANARY, **fields)
            statuses.append(response.status_code)
        return statuses

    with capturing_all_logs(caplog) as result_rows:
        statuses = run_api(db_settings_for(), scenario)

    assert statuses == [200, 422]
    # The search's result rows were seen by SQLAlchemy, so the log could have held them.
    assert any("Runbook" in row for row in result_rows)
    logged = captured_log_text(caplog)
    assert "POST /search 200" in logged
    assert "POST /search 422" in logged
    assert QUERY_CANARY not in logged
    assert DOCUMENT_CANARY not in logged


def test_vectors_from_the_local_embedder_are_stored_and_found(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The real adapter over a stub model: its numpy output must arrive as storable floats.
    embedder = LocalEmbedder(StubModel(), timeout_s=5)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, Any]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        response = await search(client, key, "anything", k=1)
        async with engine.connect() as connection:
            stored = (
                await connection.execute(
                    text(
                        "SELECT DISTINCT embedding_model_id, vector_dims(embedding) "
                        "FROM chunk_embeddings"
                    )
                )
            ).all()
        return response, stored

    try:
        response, stored = run_api(db_settings_for(), scenario, embedder=embedder)
    finally:
        embedder.close()

    assert response.status_code == 200
    # The stub gives a query the same vector as a document's first chunk.
    [result] = response.json()["results"]
    assert result["char_start"] == CHUNKS[0].char_start
    assert result["score"] == pytest.approx(1.0)
    assert [tuple(row) for row in stored] == [(MODEL_NAME, DIMENSION)]
