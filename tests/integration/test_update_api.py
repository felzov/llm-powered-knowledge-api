"""`PUT /documents/{id}` through HTTP, against a real PostgreSQL.

The service's own guarantees (one transaction, a search during an update never sees a mix) are
tested in `test_update.py`; here: what the route accepts, refuses, answers and logs.
"""

import hashlib
from collections.abc import Callable, Sequence
from typing import Any
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.errors import ErrorCode
from knowledge_api.providers.errors import (
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api
from tests.integration.test_documents_read import fingerprint, leave_all_groups, upload
from tests.integration.test_upload import BODY, BODY_CANARY, TITLE_CANARY, envelope
from tests.integration.test_upload_limits import CAP, StreamedBody

NEW_CANARY = "CANARY-put-body-2a7f"
NEW_TITLE_CANARY = "CANARY-put-title-6d13"
NEW_BODY = f"# Runbook\n\n## Restart\n\nDrain first. {NEW_CANARY}\n".encode()
FIRST_NEW_CHUNK = chunk_document(NEW_BODY.decode(), "text/markdown")[0].text


def put_headers(key: str, **overrides: str | None) -> dict[str, str]:
    """Valid update headers; an override of None leaves that header out."""
    headers: dict[str, str | None] = {
        **bearer(key),
        "Content-Type": "text/markdown",
        "Document-Title": NEW_TITLE_CANARY,
        **overrides,
    }
    return {name: value for name, value in headers.items() if value is not None}


async def put(
    client: httpx.AsyncClient, key: str, document_id: str, body: bytes = NEW_BODY, **headers: Any
) -> httpx.Response:
    return await client.put(
        f"/documents/{document_id}", content=body, headers=put_headers(key, **headers)
    )


async def stored(engine: AsyncEngine) -> list[tuple[Any, ...]]:
    """Each document's version, title and checksum, and the versions its chunks carry."""
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT d.version, d.title, d.checksum_sha256, "
                "(SELECT array_agg(DISTINCT c.document_version) FROM chunks c "
                "WHERE c.document_id = d.id) FROM documents d ORDER BY d.created_at"
            )
        )
        return [tuple(row) for row in rows]


def test_an_update_answers_its_new_version_and_the_document_reads_back_changed(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, str, list[Any], httpx.Response]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        response = await put(client, key, document_id)
        read = await client.get(f"/documents/{document_id}", headers=bearer(key))
        found = await client.post("/search", json={"query": FIRST_NEW_CHUNK}, headers=bearer(key))
        return response, read, document_id, await stored(engine), found

    response, read, document_id, rows, found = run_api(db_settings_for(), scenario)

    checksum = hashlib.sha256(NEW_BODY).hexdigest()
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {
        "id": document_id,
        "version": 2,
        "checksum_sha256": checksum,
        "byte_size": len(NEW_BODY),
    }
    document = read.json()
    assert (document["version"], document["title"], document["checksum_sha256"]) == (
        2,
        NEW_TITLE_CANARY,
        checksum,
    )
    # The sharing did not change.
    assert document["groups"] == ["staff"]
    # Every chunk is the new version's, and search finds the new text under the new title.
    assert rows == [(2, NEW_TITLE_CANARY, checksum, [2])]
    results = found.json()["results"]
    assert results
    assert {(r["document_version"], r["title"]) for r in results} == {(2, NEW_TITLE_CANARY)}
    assert results[0]["score"] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("overrides", "body", "status", "code"),
    [
        ({"Content-Type": "application/pdf"}, NEW_BODY, 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ({"Content-Type": None}, NEW_BODY, 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ({"Document-Title": None}, NEW_BODY, 422, ErrorCode.MISSING_TITLE),
        ({"Document-Title": TITLE_CANARY + "x" * 200}, NEW_BODY, 422, ErrorCode.INVALID_REQUEST),
        ({}, b"", 422, ErrorCode.EMPTY_DOCUMENT),
        ({}, NEW_BODY + b"\xff", 422, ErrorCode.INVALID_ENCODING),
        # Even the groups the document already has: an update never changes who may read it.
        ({"Document-Groups": "staff"}, NEW_BODY, 422, ErrorCode.INVALID_REQUEST),
        ({"Document-Groups": ""}, NEW_BODY, 422, ErrorCode.INVALID_REQUEST),
    ],
    ids=[
        "pdf",
        "no content type",
        "no title",
        "title too long",
        "empty body",
        "not utf-8",
        "groups named",
        "groups empty",
    ],
)
def test_an_update_an_upload_would_refuse_is_refused_and_changes_nothing(
    overrides: dict[str, str | None],
    body: bytes,
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        response = await put(client, key, document_id, body, **overrides)
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(), scenario)

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert NEW_CANARY not in response.text and TITLE_CANARY not in response.text
    assert after == before


@pytest.mark.parametrize("name", ["content-type", "document-title"])
def test_a_header_sent_twice_is_refused(
    name: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        headers = list(put_headers(key).items())
        value = dict(headers)["Content-Type" if name == "content-type" else "Document-Title"]
        response = await client.put(
            f"/documents/{document_id}", content=NEW_BODY, headers=[*headers, (name, value)]
        )
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.INVALID_REQUEST)
    assert after == before


@pytest.mark.parametrize(
    ("overrides", "path", "status", "code"),
    [
        ({"Authorization": None}, "", 401, ErrorCode.UNAUTHORIZED),
        ({}, "not-a-document-id", 404, ErrorCode.NOT_FOUND),
        ({"Content-Type": "application/pdf"}, "", 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ({"Document-Title": None}, "", 422, ErrorCode.MISSING_TITLE),
        ({"Document-Groups": "staff"}, "", 422, ErrorCode.INVALID_REQUEST),
    ],
    ids=["no key", "not an id", "pdf", "no title", "groups named"],
)
def test_an_update_refused_before_its_body_has_none_of_it_read(
    overrides: dict[str, str | None],
    path: str,
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
) -> None:
    body = StreamedBody(CAP * 100)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        response = await client.put(
            f"/documents/{path or document_id}",
            content=body.chunks(),
            headers=put_headers(key, **overrides),
        )
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert body.taken == 0
    assert after == before


def test_a_declared_length_over_the_cap_is_refused_without_reading_the_body(
    db_settings_for: Callable[..., Settings],
) -> None:
    body = StreamedBody(CAP * 100)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        response = await client.put(
            f"/documents/{document_id}",
            content=body.chunks(),
            headers=put_headers(key, **{"Content-Length": str(CAP * 100)}),
        )
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
    assert body.taken == 0
    assert after == before


def test_too_many_chunks_is_a_413_of_its_own_and_changes_nothing(
    db_settings_for: Callable[..., Settings],
) -> None:
    many = "# Many\n\n" + "".join(f"## Part {i}\n\nText {i}.\n\n" for i in range(3))

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        response = await put(client, key, document_id, many.encode())
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(max_chunks_per_document=2), scenario)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.TOO_MANY_CHUNKS)
    assert after == before


class FailingLater(FakeEmbedder):
    """Embeds until a fault is set, then raises it on every call."""

    fault: ProviderError | None = None

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.fault is not None:
            raise self.fault
        return await super().embed_documents(texts)


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (ProviderTimeoutError(), 504, ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), 503, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
    ids=["timeout", "unavailable"],
)
def test_an_embedder_failure_answers_its_code_and_the_old_version_stays(
    fault: ProviderError,
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The upload embeds first and succeeds; the update's call is the one that fails.
    embedder = FailingLater()

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        embedder.fault = fault
        response = await put(client, key, document_id)
        return response, await client.get(f"/documents/{document_id}", headers=bearer(key))

    with capturing_all_logs(caplog):
        response, read = run_api(db_settings_for(), scenario, embedder=embedder)

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert (read.json()["version"], read.json()["title"]) == (1, TITLE_CANARY)
    assert "nothing stored or changed" in captured_log_text(caplog)


def test_a_body_over_the_cap_is_refused_and_changes_nothing(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        response = await put(client, key, document_id, NEW_BODY + b"x" * len(BODY) * 4)
        return response, before, await stored(engine)

    response, before, after = run_api(db_settings_for(max_document_bytes=len(NEW_BODY)), scenario)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
    assert after == before


def test_a_document_the_caller_may_not_update_is_exactly_a_missing_one(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Every way of not being allowed, and every way of not existing, is one answer down to the
    # last byte and header, and changes nothing.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[dict[str, httpx.Response], list[Any], list[Any]]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        carol = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        dave = await issue_key(engine, tenant="acme", principal="dave", groups=["staff"])
        document_id = await upload(client, alice)
        deleted_id = await upload(client, alice, body=b"# Gone\n\nSoon deleted.\n")
        deleted = await client.delete(f"/documents/{deleted_id}", headers=bearer(alice))
        assert deleted.status_code == 204
        await leave_all_groups(engine, "dave")
        before = await stored(engine)
        answers = {
            "deleted": await put(client, alice, deleted_id),
            "another tenant": await put(client, carol, document_id),
            "same tenant, another group": await put(client, bob, document_id),
            "no groups": await put(client, dave, document_id),
            "an id nothing has": await put(client, alice, str(uuid4())),
            "not an id": await put(client, alice, "not-a-document-id"),
            "the id in braces": await put(client, alice, "{" + document_id + "}"),
            "the id without hyphens": await put(client, alice, document_id.replace("-", "")),
            "the id as a urn": await put(client, alice, "urn:uuid:" + document_id),
            "the id with a space": await put(client, alice, document_id + "%20"),
            "a number": await put(client, alice, "1"),
        }
        return answers, before, await stored(engine)

    answers, before, after = run_api(db_settings_for(), scenario)

    expected = fingerprint(answers["an id nothing has"])
    assert expected[0] == 404
    assert answers["an id nothing has"].json() == envelope(ErrorCode.NOT_FOUND)
    for case, response in answers.items():
        assert fingerprint(response) == expected, case
    assert after == before


def test_an_update_needs_a_key_before_anything_else_is_looked_at(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, list[Any], list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        before = await stored(engine)
        no_key = await client.put(
            f"/documents/{document_id}",
            content=NEW_BODY,
            headers={"Content-Type": "application/pdf", "Document-Groups": "staff"},
        )
        wrong_key = await put(client, key[:-1] + ("a" if key[-1] != "a" else "b"), document_id)
        return no_key, wrong_key, before, await stored(engine)

    no_key, wrong_key, before, after = run_api(db_settings_for(), scenario)

    for response in (no_key, wrong_key):
        assert response.status_code == 401
        assert response.json() == envelope(ErrorCode.UNAUTHORIZED)
    assert after == before


def test_update_text_title_and_key_never_appear_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, str]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        assert (await put(client, key, document_id)).status_code == 200
        assert (await put(client, key, str(uuid4()))).status_code == 404
        refused = await put(client, key, document_id, NEW_BODY + b"\x00")
        assert refused.status_code == 422
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "CREATE FUNCTION refuse_row() RETURNS trigger LANGUAGE plpgsql "
                    "AS $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$"
                )
            )
            await connection.execute(
                text(
                    "CREATE TRIGGER refuse_row BEFORE INSERT ON chunks "
                    "FOR EACH ROW EXECUTE FUNCTION refuse_row()"
                )
            )
        try:
            failed = await put(client, key, document_id)
            assert failed.status_code == 500
            assert failed.json() == envelope(ErrorCode.INTERNAL_ERROR)
            for response in (refused, failed):
                assert NEW_CANARY not in response.text
                assert NEW_TITLE_CANARY not in response.text
        finally:
            async with engine.begin() as connection:
                await connection.execute(text("DROP FUNCTION refuse_row() CASCADE"))
        return key, document_id

    with capturing_all_logs(caplog) as rows:
        key, document_id = run_api(db_settings_for(), scenario)

    # SQLAlchemy did try to log the new title, in the row the update's pre-check read back.
    assert any(NEW_TITLE_CANARY in row for row in rows)
    logged = captured_log_text(caplog)
    # The statements and the access lines are in the captured text, so it could have held them.
    for line in (
        "UPDATE documents",
        "DELETE FROM chunks",
        "PUT /documents/{document_id} 200",
        "PUT /documents/{document_id} 404",
        "PUT /documents/{document_id} 422",
        "PUT /documents/{document_id} 500",
    ):
        assert line in logged, line
    _, public_id, secret = key.split("_")
    # The id is a statement parameter and part of the path; the key's parts identify a caller.
    for hidden in (
        NEW_CANARY,
        NEW_TITLE_CANARY,
        BODY_CANARY,
        TITLE_CANARY,
        secret,
        public_id,
        document_id,
    ):
        assert hidden not in logged, hidden
