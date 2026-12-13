"""`POST /documents` through HTTP, against a real PostgreSQL."""

import hashlib
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.documents import new_document, parse_upload_headers
from knowledge_api.domain.errors import MESSAGES, DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api

# Stand in for document text and a title: must never appear in a log line or an error body.
BODY_CANARY = "CANARY-body-91c4"
TITLE_CANARY = "CANARY-title-5e08"
BODY = f"# Runbook\n\n{BODY_CANARY}\n".encode()


def upload_headers(key: str, **overrides: str | None) -> dict[str, str]:
    """Valid upload headers; an override of None leaves that header out."""
    headers: dict[str, str | None] = {
        **bearer(key),
        "Content-Type": "text/markdown",
        "Document-Title": TITLE_CANARY,
        "Document-Groups": "staff",
        **overrides,
    }
    return {name: value for name, value in headers.items() if value is not None}


def envelope(code: ErrorCode) -> dict[str, Any]:
    return {"error": {"code": code.value, "message": MESSAGES[code]}}


async def count(engine: AsyncEngine, table: str) -> int:
    async with engine.connect() as connection:
        return int((await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one())


def test_an_upload_is_stored_for_the_callers_tenant_and_groups(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        response = await client.post(
            "/documents",
            content=BODY,
            headers=upload_headers(key, **{"Document-Groups": "staff, board"}),
        )
        async with engine.connect() as connection:
            row = await connection.execute(
                text(
                    "SELECT CAST(d.id AS text) AS id, t.slug AS tenant, p.name AS created_by, "
                    "d.title, d.media_type, d.content, d.checksum_sha256, d.byte_size, d.version, "
                    "d.source_name, "
                    "(SELECT array_agg(g.slug ORDER BY g.slug) FROM document_groups dg "
                    " JOIN groups g ON g.id = dg.group_id WHERE dg.document_id = d.id) AS groups "
                    "FROM documents d JOIN tenants t ON t.id = d.tenant_id "
                    "JOIN principals p ON p.id = d.created_by"
                )
            )
            return response, dict(row.mappings().one())

    response, stored = run_api(db_settings_for(), scenario)

    checksum = hashlib.sha256(BODY).hexdigest()
    assert response.status_code == 201
    assert response.json() == {
        "id": stored["id"],
        "checksum_sha256": checksum,
        "byte_size": len(BODY),
    }
    assert stored == {
        "id": stored["id"],
        "tenant": "acme",
        "created_by": "alice",
        "title": TITLE_CANARY,
        "media_type": "text/markdown",
        "content": BODY.decode(),
        "checksum_sha256": checksum,
        "byte_size": len(BODY),
        "version": 1,
        "source_name": None,
        "groups": ["board", "staff"],
    }


@pytest.mark.parametrize(
    "body",
    [
        b"line one\r\nline two\r\n",
        b"\xef\xbb\xbf# With a byte order mark\n",
        b"  spaces kept  \n\n\n",
        "tabs\t\u00e9 \u65e5\u672c\u8a9e \U0001f600 e\u0301".encode(),
    ],
    ids=["CRLF", "byte order mark", "surrounding whitespace", "non-ASCII"],
)
def test_the_stored_content_is_the_uploaded_bytes(
    body: bytes, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, bytes, str, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        headers = upload_headers(key, **{"Content-Type": "text/plain; charset=utf-8"})
        response = await client.post("/documents", content=body, headers=headers)
        async with engine.connect() as connection:
            row = await connection.execute(
                text(
                    "SELECT convert_to(content, 'UTF8'), media_type, octet_length(content) "
                    "FROM documents"
                )
            )
            stored, media_type, octets = row.one()
        return response.status_code, bytes(stored), str(media_type), int(octets)

    assert run_api(db_settings_for(), scenario) == (201, body, "text/plain", len(body))


@pytest.mark.parametrize(
    ("overrides", "body", "status", "code"),
    [
        ({"Content-Type": "application/pdf"}, BODY, 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ({"Content-Type": None}, BODY, 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        (
            {"Content-Type": "text/plain; charset=latin-1"},
            BODY,
            415,
            ErrorCode.UNSUPPORTED_MEDIA_TYPE,
        ),
        ({"Document-Title": None}, BODY, 422, ErrorCode.MISSING_TITLE),
        ({"Document-Title": "   "}, BODY, 422, ErrorCode.MISSING_TITLE),
        ({"Document-Title": TITLE_CANARY + "x" * 200}, BODY, 422, ErrorCode.INVALID_REQUEST),
        ({"Document-Groups": None}, BODY, 422, ErrorCode.UNKNOWN_GROUP),
        ({"Document-Groups": "Not A Slug"}, BODY, 422, ErrorCode.UNKNOWN_GROUP),
        ({}, b"", 422, ErrorCode.EMPTY_DOCUMENT),
        ({}, b" \n\t\n", 422, ErrorCode.EMPTY_DOCUMENT),
        ({}, BODY + b"\xff", 422, ErrorCode.INVALID_ENCODING),
        ({}, BODY + b"\x00", 422, ErrorCode.INVALID_ENCODING),
        ({}, BODY.decode().encode("utf-16"), 422, ErrorCode.INVALID_ENCODING),
    ],
    ids=[
        "pdf",
        "no content type",
        "another charset",
        "no title",
        "blank title",
        "title too long",
        "no groups",
        "groups not slugs",
        "empty body",
        "blank body",
        "invalid utf-8",
        "NUL byte",
        "utf-16",
    ],
)
def test_an_invalid_upload_gets_its_code_and_stores_nothing(
    overrides: dict[str, str | None],
    body: bytes,
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post(
            "/documents", content=body, headers=upload_headers(key, **overrides)
        )
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == status
    assert response.json() == envelope(code)
    # The challenge belongs to a 401 only.
    assert "www-authenticate" not in response.headers
    assert BODY_CANARY not in response.text
    assert TITLE_CANARY not in response.text
    assert stored == 0


@pytest.mark.parametrize("name", ["Document-Groups", "Document-Title", "Content-Type"])
def test_a_header_sent_twice_is_refused_instead_of_half_used(
    name: str, db_settings_for: Callable[..., Settings]
) -> None:
    # Two `Document-Groups` lines must not become a document only the first group can read.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        headers = [(key_.encode(), value.encode()) for key_, value in upload_headers(key).items()]
        second = {
            "Document-Groups": "board",
            "Document-Title": "Other",
            "Content-Type": "text/plain",
        }
        headers.append((name.encode(), second[name].encode()))
        response = await client.post("/documents", content=BODY, headers=headers)
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.INVALID_REQUEST)
    assert stored == 0


def test_a_document_is_not_stored_when_its_group_links_cannot_be(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The database refuses the second write of the upload. The first, the document row, must
    # go with it: a document without group links could be read and deleted by nobody.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "CREATE FUNCTION refuse_document_group() RETURNS trigger LANGUAGE plpgsql "
                    "AS $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$"
                )
            )
            await connection.execute(
                text(
                    "CREATE TRIGGER refuse_document_group BEFORE INSERT ON document_groups "
                    "FOR EACH ROW EXECUTE FUNCTION refuse_document_group()"
                )
            )
        try:
            response = await client.post("/documents", content=BODY, headers=upload_headers(key))
            return (
                response,
                await count(engine, "documents"),
                await count(engine, "document_groups"),
            )
        finally:
            # The trigger goes with its table on the next downgrade; the function would stay.
            async with engine.begin() as connection:
                await connection.execute(text("DROP FUNCTION refuse_document_group() CASCADE"))

    response, documents, links = run_api(db_settings_for(), scenario)

    assert response.status_code == 500
    assert response.json() == envelope(ErrorCode.INTERNAL_ERROR)
    assert BODY_CANARY not in response.text
    assert TITLE_CANARY not in response.text
    assert (documents, links) == (0, 0)


def test_a_group_id_of_another_tenant_is_not_usable_even_if_a_principal_holds_it(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Authentication never builds such a principal, and the database would refuse the link.
    # The query must not depend on either: it filters on the caller's tenant itself.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ErrorCode, int]:
        await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        async with engine.connect() as connection:
            row = await connection.execute(
                text(
                    "SELECT p.id, p.tenant_id, "
                    "(SELECT g.id FROM groups g JOIN tenants t ON t.id = g.tenant_id "
                    " WHERE t.slug = 'other' AND g.slug = 'staff') AS foreign_group "
                    "FROM principals p JOIN tenants t ON t.id = p.tenant_id WHERE t.slug = 'acme'"
                )
            )
            principal_id, tenant_id, foreign_group = row.one()
        principal = Principal(
            id=principal_id, tenant_id=tenant_id, group_ids=frozenset({foreign_group})
        )
        document = new_document(
            parse_upload_headers(content_type="text/markdown", title="Runbook", groups="staff"),
            BODY,
        )
        with pytest.raises(DomainError) as caught:
            await DocumentService(
                engine, FakeEmbedder(), chunk_max_chars=1500, max_chunks_per_document=200
            ).create(principal, document)
        return caught.value.code, await count(engine, "documents")

    assert run_api(db_settings_for(), scenario) == (ErrorCode.UNKNOWN_GROUP, 0)


def test_a_title_with_bytes_outside_ascii_is_refused(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        # Sent as raw bytes: an HTTP client refuses to encode such a header itself.
        headers = [
            (name.encode(), value.encode())
            for name, value in upload_headers(key, **{"Document-Title": None}).items()
        ]
        headers.append((b"Document-Title", f"caf\u00e9 {TITLE_CANARY}".encode()))
        response = await client.post("/documents", content=BODY, headers=headers)
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.INVALID_REQUEST)
    assert TITLE_CANARY not in response.text
    assert stored == 0


def test_a_group_the_caller_cannot_use_is_unknown_whatever_the_reason(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[dict[str, httpx.Response], int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        # `board` exists in alice's tenant, but she is not in it; `partners` exists only in
        # another tenant; `nowhere` does not exist at all.
        await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        await issue_key(engine, tenant="other", principal="carol", groups=["partners", "staff"])
        attempts = {
            "does not exist": "nowhere",
            "same tenant, not a member": "board",
            "another tenant's group": "partners",
            "one usable, one not": "staff,board",
            "one usable, one missing": "staff,nowhere",
        }
        responses = {
            name: await client.post(
                "/documents",
                content=BODY,
                headers=upload_headers(key, **{"Document-Groups": groups}),
            )
            for name, groups in attempts.items()
        }
        return responses, await count(engine, "documents"), await count(engine, "document_groups")

    responses, documents, links = run_api(db_settings_for(), scenario)

    for name, response in responses.items():
        assert response.status_code == 422, name
        assert response.json() == envelope(ErrorCode.UNKNOWN_GROUP), name
    # Byte for byte, headers included: the answer does not say which case it was.
    assert len({response.content for response in responses.values()}) == 1
    assert len({tuple(sorted(response.headers.items())) for response in responses.values()}) == 1
    assert (documents, links) == (0, 0)


def test_a_slug_shared_by_two_tenants_resolves_to_the_callers_own_group(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        response = await client.post("/documents", content=BODY, headers=upload_headers(key))
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT t.slug FROM document_groups dg JOIN groups g ON g.id = dg.group_id "
                    "JOIN tenants t ON t.id = g.tenant_id"
                )
            )
            return response.status_code, [str(slug) for slug in rows.scalars()]

    assert run_api(db_settings_for(), scenario) == (201, ["acme"])


def test_a_principal_without_groups_cannot_upload(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.begin() as connection:
            await connection.execute(text("DELETE FROM principal_groups"))
        response = await client.post("/documents", content=BODY, headers=upload_headers(key))
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.UNKNOWN_GROUP)
    assert stored == 0


@pytest.mark.parametrize("case", ["no key", "wrong secret", "revoked key"])
def test_an_upload_without_a_valid_key_is_refused_and_stores_nothing(
    case: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        prefix, public_id, _ = key.split("_")
        authorization: str | None = f"Bearer {key}"
        if case == "no key":
            authorization = None
        elif case == "wrong secret":
            authorization = f"Bearer {prefix}_{public_id}_{'0' * 64}"
        else:
            async with engine.begin() as connection:
                await connection.execute(text("UPDATE api_keys SET revoked_at = now()"))
        headers = upload_headers(key, Authorization=authorization)
        response = await client.post("/documents", content=BODY, headers=headers)
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(), scenario)

    assert response.status_code == 401
    assert response.json() == envelope(ErrorCode.UNAUTHORIZED)
    assert stored == 0


def test_document_text_title_and_key_never_appear_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> str:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        attempts: list[tuple[dict[str, str | None], bytes, int]] = [
            ({}, BODY, 201),
            ({"Document-Groups": "nowhere"}, BODY, 422),
            ({}, BODY + b"\xff", 422),
            ({}, BODY + b"\x00", 422),
            ({"Content-Type": "application/pdf"}, BODY, 415),
            ({"Document-Title": TITLE_CANARY + "x" * 200}, BODY, 422),
        ]
        for overrides, body, status in attempts:
            response = await client.post(
                "/documents", content=body, headers=upload_headers(key, **overrides)
            )
            assert response.status_code == status
            if status != 201:
                assert BODY_CANARY not in response.text
                assert TITLE_CANARY not in response.text
        return key

    with capturing_all_logs(caplog):
        key = run_api(db_settings_for(), scenario)

    logged = captured_log_text(caplog)
    # The statements and the access lines are in the captured text, so it could have held them.
    assert "INSERT INTO documents" in logged
    assert "POST /documents 201" in logged
    assert "POST /documents 422" in logged
    for secret in (BODY_CANARY, TITLE_CANARY, key.rsplit("_", 1)[1]):
        assert secret not in logged
