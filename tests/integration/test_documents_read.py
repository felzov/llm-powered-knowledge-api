"""Listing, reading and deleting documents through HTTP, against a real PostgreSQL."""

import hashlib
import re
from collections.abc import Callable
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.documents import (
    delete_readable_document,
    select_readable_document,
    select_readable_documents,
)
from knowledge_api.domain.errors import ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api
from tests.integration.test_upload import (
    BODY,
    BODY_CANARY,
    TITLE_CANARY,
    count,
    envelope,
    upload_headers,
)

# Stands in for text put into the query string: must never reach a log line.
QUERY_CANARY = "CANARY-query-4c2e"


async def upload(
    client: httpx.AsyncClient, key: str, groups: str = "staff", body: bytes = BODY, title: str = ""
) -> str:
    """Upload a document and return its id."""
    headers = upload_headers(key, **{"Document-Groups": groups})
    if title:
        headers["Document-Title"] = title
    response = await client.post("/documents", content=body, headers=headers)
    assert response.status_code == 201, response.status_code
    return str(response.json()["id"])


async def leave_all_groups(engine: AsyncEngine, principal: str) -> None:
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "DELETE FROM principal_groups WHERE principal_id IN "
                "(SELECT id FROM principals WHERE name = :name)"
            ),
            {"name": principal},
        )


def fingerprint(response: httpx.Response) -> tuple[int, bytes, list[tuple[str, str]]]:
    """Everything a client receives: status, the body's bytes, and every header."""
    return response.status_code, response.content, sorted(response.headers.items())


def test_a_document_is_read_back_without_its_text(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, httpx.Response, httpx.Response]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        document_id = await upload(client, key, groups="staff, board")
        return (
            document_id,
            await client.get(f"/documents/{document_id}", headers=bearer(key)),
            await client.get(f"/documents/{document_id.upper()}", headers=bearer(key)),
        )

    document_id, response, upper = run_api(db_settings_for(), scenario)

    assert response.status_code == 200
    body = response.json()
    created_at = body.pop("created_at")
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(\.\d+)?(Z|\+00:00)", created_at)
    assert body == {
        "id": document_id,
        "title": TITLE_CANARY,
        "media_type": "text/markdown",
        "checksum_sha256": hashlib.sha256(BODY).hexdigest(),
        "byte_size": len(BODY),
        "version": 1,
        "groups": ["board", "staff"],
    }
    assert BODY_CANARY not in response.text
    # The same id in capitals is the same document.
    assert upper.status_code == 200
    assert upper.json()["id"] == document_id


@pytest.mark.parametrize("method", ["GET", "DELETE"])
def test_a_document_the_caller_may_not_read_is_exactly_a_missing_one(
    method: str, db_settings_for: Callable[..., Settings]
) -> None:
    # Every way of not being allowed, and every way of not existing, must be one answer down
    # to the last byte and header. Any difference tells a caller that a document is there.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[dict[str, httpx.Response], httpx.Response, int, int]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        carol = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        dave = await issue_key(engine, tenant="acme", principal="dave", groups=["staff"])
        document_id = await upload(client, alice)
        # dave's key stays valid, but he is in no group any more, not even `all`.
        await leave_all_groups(engine, "dave")

        async def ask(key: str, path_id: str) -> httpx.Response:
            return await client.request(method, f"/documents/{path_id}", headers=bearer(key))

        answers = {
            "another tenant": await ask(carol, document_id),
            "same tenant, another group": await ask(bob, document_id),
            "no groups": await ask(dave, document_id),
            "an id nothing has": await ask(alice, str(uuid4())),
            "not an id": await ask(alice, "not-a-document-id"),
            "the id without hyphens": await ask(alice, document_id.replace("-", "")),
            "the id in braces": await ask(alice, "{" + document_id + "}"),
            "the id as a urn": await ask(alice, "urn:uuid:" + document_id),
            "the id with a space": await ask(alice, document_id + "%20"),
            "a number": await ask(alice, "1"),
        }
        # The document is still there, with its group link, for the one who may read it.
        still_there = await client.get(f"/documents/{document_id}", headers=bearer(alice))
        return (
            answers,
            still_there,
            await count(engine, "documents"),
            await count(engine, "document_groups"),
        )

    answers, still_there, documents, links = run_api(db_settings_for(), scenario)

    expected = fingerprint(answers["an id nothing has"])
    assert expected[0] == 404
    assert answers["an id nothing has"].json() == envelope(ErrorCode.NOT_FOUND)
    for case, response in answers.items():
        assert fingerprint(response) == expected, case
    assert still_there.status_code == 200
    assert (documents, links) == (1, 1)


def test_the_list_holds_only_what_the_caller_may_read_newest_first(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[dict[str, str], dict[str, httpx.Response]]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        erin = await issue_key(engine, tenant="acme", principal="erin", groups=["staff", "board"])
        carol = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        dave = await issue_key(engine, tenant="acme", principal="dave", groups=["staff"])
        ids = {
            "staff, oldest": await upload(client, alice, body=b"one\n"),
            "board": await upload(client, bob, groups="board", body=b"two\n"),
            "other tenant": await upload(client, carol, body=b"three\n"),
            "staff and board": await upload(client, erin, groups="staff, board", body=b"four\n"),
            "everyone": await upload(client, bob, groups="all", body=b"five\n"),
            "other tenant, newest": await upload(client, carol, body=b"six\n"),
        }
        async with engine.begin() as connection:
            # One minute apart, in upload order: the order does not hang on the clock.
            for age, document_id in enumerate(reversed(list(ids.values()))):
                await connection.execute(
                    text(
                        "UPDATE documents SET created_at = now() - make_interval(mins => :age) "
                        "WHERE id = :id"
                    ),
                    {"age": age, "id": UUID(document_id)},
                )
        await leave_all_groups(engine, "dave")
        requests = {
            "alice": (alice, ""),
            "bob": (bob, ""),
            "erin": (erin, ""),
            "carol": (carol, ""),
            "dave": (dave, ""),
            # Hidden documents lie between the readable ones. If the limit were applied
            # before the access rule, they would use up places and the answer would be short.
            "alice, two": (alice, "?limit=2"),
            "bob, three": (bob, "?limit=3"),
            "carol, one": (carol, "?limit=1"),
        }
        return ids, {
            name: await client.get(f"/documents{query}", headers=bearer(key))
            for name, (key, query) in requests.items()
        }

    ids, lists = run_api(db_settings_for(), scenario)

    def listed(name: str) -> list[str]:
        assert lists[name].status_code == 200
        assert set(lists[name].json()) == {"documents"}
        return [document["id"] for document in lists[name].json()["documents"]]

    def groups(name: str) -> dict[str, list[str]]:
        return {d["id"]: d["groups"] for d in lists[name].json()["documents"]}

    assert listed("alice") == [ids["everyone"], ids["staff and board"], ids["staff, oldest"]]
    assert listed("bob") == [ids["everyone"], ids["staff and board"], ids["board"]]
    # In both groups of one document: it is listed once, with both.
    assert listed("erin") == [
        ids["everyone"],
        ids["staff and board"],
        ids["board"],
        ids["staff, oldest"],
    ]
    assert listed("carol") == [ids["other tenant, newest"], ids["other tenant"]]
    assert listed("dave") == []
    assert listed("alice, two") == [ids["everyone"], ids["staff and board"]]
    assert listed("bob, three") == [ids["everyone"], ids["staff and board"], ids["board"]]
    assert listed("carol, one") == [ids["other tenant, newest"]]
    # Of a document's groups, a reader is shown only their own.
    assert groups("alice") == {
        ids["everyone"]: ["all"],
        ids["staff and board"]: ["staff"],
        ids["staff, oldest"]: ["staff"],
    }
    assert groups("bob") == {
        ids["everyone"]: ["all"],
        ids["staff and board"]: ["board"],
        ids["board"]: ["board"],
    }
    assert groups("erin")[ids["staff and board"]] == ["board", "staff"]
    # No text, under any name: only what `DocumentOut` lists.
    for response in lists.values():
        for document in response.json()["documents"]:
            assert set(document) == {
                "id",
                "title",
                "media_type",
                "checksum_sha256",
                "byte_size",
                "version",
                "groups",
                "created_at",
            }


def test_the_list_honours_its_limit_and_breaks_ties_by_id(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[str], dict[str, list[str]]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        ids = [await upload(client, key, body=f"document {n}\n".encode()) for n in range(8)]
        async with engine.begin() as connection:
            # The same instant for all eight: only the id can order them now.
            await connection.execute(text("UPDATE documents SET created_at = now()"))

        async def listed(query: str) -> list[str]:
            response = await client.get(f"/documents{query}", headers=bearer(key))
            assert response.status_code == 200
            return [document["id"] for document in response.json()["documents"]]

        return ids, {
            query: await listed(query) for query in ("", "?limit=1", "?limit=3", "?limit=100")
        }

    ids, lists = run_api(db_settings_for(), scenario)

    by_id_descending = sorted(ids, key=lambda value: UUID(value).int, reverse=True)
    assert lists[""] == by_id_descending
    assert lists["?limit=1"] == by_id_descending[:1]
    assert lists["?limit=3"] == by_id_descending[:3]
    assert lists["?limit=100"] == by_id_descending


def test_the_list_returns_the_newest_fifty_documents_unless_asked_for_more(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[str], list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        async with engine.begin() as connection:
            # 60 documents and their links, written directly: uploading them is not the point.
            await connection.execute(
                text(
                    "WITH made AS (INSERT INTO documents (tenant_id, title, media_type, content, "
                    "checksum_sha256, byte_size, created_by) "
                    "SELECT p.tenant_id, 'bulk', 'text/plain', 'x', repeat('a', 64), 1, p.id "
                    "FROM principals p, generate_series(1, 60) WHERE p.name = 'alice' "
                    "RETURNING id, tenant_id) "
                    "INSERT INTO document_groups (tenant_id, document_id, group_id) "
                    "SELECT made.tenant_id, made.id, g.id FROM made "
                    "JOIN groups g ON g.tenant_id = made.tenant_id AND g.slug = 'staff'"
                )
            )
        assert await count(engine, "documents") == 60
        answers = []
        for query in ("", "?limit=100"):
            response = await client.get(f"/documents{query}", headers=bearer(key))
            assert response.status_code == 200
            answers.append([document["id"] for document in response.json()["documents"]])
        return answers[0], answers[1]

    default, more = run_api(db_settings_for(), scenario)

    assert (len(default), len(more), len(set(more))) == (50, 60, 60)
    # The default answer is the head of the longer one, not some other fifty.
    assert default == more[:50]


@pytest.mark.parametrize(
    "query",
    [
        "?limit=0",
        "?limit=101",
        "?limit=-1",
        "?limit=abc",
        "?limit=",
        "?limit=1.5",
        "?limit=5.0",
        "?limit=05",
        "?limit=%2B5",
        "?limit=1_0",
        "?limit=2&limit=2",
        "?limit=200&limit=2",
        f"?limit={TITLE_CANARY}",
    ],
)
def test_a_limit_that_is_not_plain_digits_from_one_to_a_hundred_is_an_invalid_request(
    query: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        return await client.get(f"/documents{query}", headers=bearer(key))

    response = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.INVALID_REQUEST)
    assert TITLE_CANARY not in response.text


def test_a_deleted_document_is_gone_for_every_read_and_cannot_be_deleted_twice(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[httpx.Response], list[str], int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        document_id = await upload(client, key, groups="staff, board")
        kept = await upload(client, key, body=b"kept\n")
        path = f"/documents/{document_id}"
        responses = [
            await client.delete(path, headers=bearer(key)),
            await client.get(path, headers=bearer(key)),
            await client.delete(path, headers=bearer(key)),
            await client.get("/documents", headers=bearer(key)),
            await client.get(f"/documents/{uuid4()}", headers=bearer(key)),
        ]
        # The same bytes again are a new document: nothing of the deleted one is found.
        again = await upload(client, key, groups="staff, board")
        return (
            responses,
            [document_id, kept, again],
            await count(engine, "documents"),
            await count(engine, "document_groups"),
        )

    responses, (document_id, kept, again), documents, links = run_api(db_settings_for(), scenario)
    deleted, read, deleted_again, listing, missing = responses

    assert deleted.status_code == 204
    assert deleted.content == b""
    assert fingerprint(read) == fingerprint(missing)
    assert fingerprint(deleted_again) == fingerprint(missing)
    assert missing.status_code == 404
    assert [document["id"] for document in listing.json()["documents"]] == [kept]
    assert again != document_id
    # `kept` with one link and the re-upload with two; the deleted document's links are gone.
    assert (documents, links) == (2, 3)


def test_a_reader_who_did_not_upload_a_document_can_delete_it(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, int, int]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff"])
        document_id = await upload(client, alice)
        deleted = await client.delete(f"/documents/{document_id}", headers=bearer(bob))
        for_alice = await client.get(f"/documents/{document_id}", headers=bearer(alice))
        return deleted.status_code, for_alice.status_code, await count(engine, "documents")

    assert run_api(db_settings_for(), scenario) == (204, 404, 0)


def test_a_reader_in_one_of_a_documents_groups_sees_that_group_and_can_delete_it(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Being in one of the groups is enough to read, and whoever may read may delete: the
    # whole document goes, with the link to the group the reader is not in.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int, int, int, int]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        document_id = await upload(client, alice, groups="staff, board")
        path = f"/documents/{document_id}"
        read = await client.get(path, headers=bearer(bob))
        deleted = await client.delete(path, headers=bearer(bob))
        for_alice = await client.get(path, headers=bearer(alice))
        return (
            read,
            deleted.status_code,
            for_alice.status_code,
            await count(engine, "documents"),
            await count(engine, "document_groups"),
        )

    read, deleted, for_alice, documents, links = run_api(db_settings_for(), scenario)

    assert read.status_code == 200
    assert read.json()["groups"] == ["board"]
    assert (deleted, for_alice, documents, links) == (204, 404, 0, 0)


def test_a_database_error_during_a_delete_is_a_500_and_deletes_nothing(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The database refuses to remove the links. The delete is one statement, so PostgreSQL
    # itself keeps the document with them; what is pinned here is the answer: the fixed 500,
    # not a 204 and not a 404. Once a delete has more than one statement (chunks), this is
    # also the test that the document does not go without them.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, int, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        async with engine.begin() as connection:
            await connection.execute(
                text(
                    "CREATE FUNCTION refuse_unlink() RETURNS trigger LANGUAGE plpgsql "
                    "AS $$ BEGIN RAISE EXCEPTION 'refused by the test'; END $$"
                )
            )
            await connection.execute(
                text(
                    "CREATE TRIGGER refuse_unlink BEFORE DELETE ON document_groups "
                    "FOR EACH ROW EXECUTE FUNCTION refuse_unlink()"
                )
            )
        try:
            deleted = await client.delete(f"/documents/{document_id}", headers=bearer(key))
            read = await client.get(f"/documents/{document_id}", headers=bearer(key))
            return (
                deleted,
                read,
                await count(engine, "documents"),
                await count(engine, "document_groups"),
            )
        finally:
            async with engine.begin() as connection:
                await connection.execute(text("DROP FUNCTION refuse_unlink() CASCADE"))

    deleted, read, documents, links = run_api(db_settings_for(), scenario)

    assert deleted.status_code == 500
    assert deleted.json() == envelope(ErrorCode.INTERNAL_ERROR)
    assert read.status_code == 200
    assert (documents, links) == (1, 1)


def test_the_queries_themselves_stay_inside_the_callers_tenant(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Authentication never builds a principal holding another tenant's group, and the schema
    # ties a document's groups to its tenant. The queries must not depend on either.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[object], list[object], int]:
        await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        carol_key = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        document_id = UUID(await upload(client, carol_key))
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT t.slug, p.id, p.tenant_id, g.id FROM principals p "
                    "JOIN tenants t ON t.id = p.tenant_id "
                    "JOIN groups g ON g.tenant_id = t.id AND g.slug = 'staff'"
                )
            )
            by_tenant = {
                slug: (principal, tenant, group) for slug, principal, tenant, group in rows
            }
        alice_id, acme_id, _ = by_tenant["acme"]
        carol_id, other_id, other_staff = by_tenant["other"]
        forged = Principal(id=alice_id, tenant_id=acme_id, group_ids=frozenset({other_staff}))
        carol = Principal(id=carol_id, tenant_id=other_id, group_ids=frozenset({other_staff}))
        async with engine.begin() as connection:
            for_forged: list[object] = [
                await select_readable_documents(connection, forged, 100),
                await select_readable_document(connection, forged, document_id),
                await delete_readable_document(connection, forged, document_id),
            ]
            # The same questions from inside the other tenant do find it: the queries can match.
            found = await select_readable_document(connection, carol, document_id)
            for_carol: list[object] = [
                [d.id for d in await select_readable_documents(connection, carol, 100)],
                found.id if found is not None else None,
            ]
        return for_forged, for_carol, await count(engine, "documents")

    for_forged, for_carol, documents = run_api(db_settings_for(), scenario)

    assert for_forged == [[], None, False]
    assert for_carol[0] == [for_carol[1]]
    assert for_carol[1] is not None
    assert documents == 1


def test_reading_and_deleting_leave_no_title_text_key_or_id_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, str]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        statuses = [
            (await client.get("/documents", headers=bearer(key))).status_code,
            (await client.get(f"/documents/{document_id}", headers=bearer(key))).status_code,
            (await client.get(f"/documents?limit={QUERY_CANARY}", headers=bearer(key))).status_code,
            (await client.get(f"/documents/{TITLE_CANARY}", headers=bearer(key))).status_code,
            (await client.delete(f"/documents/{document_id}", headers=bearer(key))).status_code,
            (await client.delete(f"/documents/{document_id}", headers=bearer(key))).status_code,
        ]
        assert statuses == [200, 200, 422, 404, 204, 404]
        return key, document_id

    with capturing_all_logs(caplog) as rows:
        key, document_id = run_api(db_settings_for(), scenario)

    # SQLAlchemy did try to log the title and the id, in the rows the reads returned.
    assert any(TITLE_CANARY in row for row in rows)
    assert any(document_id in row for row in rows)
    logged = captured_log_text(caplog)
    # The statements and the access lines are in the captured text, so it could have held them.
    for line in (
        "FROM documents d WHERE d.id =",
        "DELETE FROM documents d",
        "GET /documents 200",
        "GET /documents 422",
        "GET /documents/{document_id} 200",
        "GET /documents/{document_id} 404",
        "DELETE /documents/{document_id} 204",
        "DELETE /documents/{document_id} 404",
    ):
        assert line in logged, line
    _, public_id, secret = key.split("_")
    # The title and the key's hash come back in result rows; the id is a statement parameter
    # and part of the path. None of them may be written.
    for hidden in (BODY_CANARY, TITLE_CANARY, QUERY_CANARY, secret, public_id, document_id):
        assert hidden not in logged
    assert hashlib.sha256(secret.encode()).hexdigest() not in logged
