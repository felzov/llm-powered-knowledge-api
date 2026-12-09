"""`POST /documents`: the size cap and repeated uploads, against a real PostgreSQL."""

import hashlib
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.documents import select_shared_duplicate
from knowledge_api.domain.errors import ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import captured_log_text, capturing_all_logs, run_api
from tests.integration.test_upload import (
    BODY,
    BODY_CANARY,
    TITLE_CANARY,
    count,
    envelope,
    upload_headers,
)

CAP = 1024
# Does not divide the cap, so the cap is crossed in the middle of a chunk.
CHUNK = 100
OTHER_BODY = b"# Another document\n"


class StreamedBody:
    """A request body sent in chunks, with no `Content-Length` unless the test sets one.

    It starts with the canary. `taken` counts the bytes the application actually took: the
    in-process transport asks for the next chunk only when the application reads on.
    """

    def __init__(self, size: int) -> None:
        self.content = (BODY_CANARY.encode() + b"x" * size)[:size]
        self.taken = 0

    async def chunks(self) -> AsyncIterator[bytes]:
        while self.taken < len(self.content):
            chunk = self.content[self.taken : self.taken + CHUNK]
            self.taken += len(chunk)
            yield chunk


async def groups_by_document(engine: AsyncEngine) -> dict[str, list[str]]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT CAST(dg.document_id AS text), array_agg(g.slug ORDER BY g.slug) "
                "FROM document_groups dg JOIN groups g ON g.id = dg.group_id "
                "GROUP BY dg.document_id"
            )
        )
        return {str(document_id): list(slugs) for document_id, slugs in rows}


@pytest.mark.parametrize(
    ("size", "status"), [(CAP - 1, 201), (CAP, 201), (CAP + 1, 413), (CAP * 3, 413)]
)
def test_a_body_with_a_declared_length_is_accepted_up_to_the_cap(
    size: int, status: int, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        body = (BODY_CANARY.encode() + b"x" * size)[:size]
        response = await client.post("/documents", content=body, headers=upload_headers(key))
        assert response.request.headers["content-length"] == str(size)
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == status
    if status == 201:
        assert response.json()["byte_size"] == size
        assert stored == 1
    else:
        assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
        assert stored == 0


@pytest.mark.parametrize(
    ("size", "status", "most_taken"),
    [
        (CAP, 201, CAP),
        (CAP + 1, 413, CAP + 1),
        # A hundred times the cap: the cap, not the client, decides how much is taken.
        (CAP * 100, 413, CAP + CHUNK),
    ],
    ids=["exactly the cap", "one byte over", "a hundred times the cap"],
)
def test_a_streamed_body_is_counted_and_not_read_past_the_cap(
    size: int, status: int, most_taken: int, db_settings_for: Callable[..., Settings]
) -> None:
    body = StreamedBody(size)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[tuple[str, int, str]]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        response = await client.post(
            "/documents", content=body.chunks(), headers=upload_headers(key)
        )
        # No length was declared: only the count can refuse this body.
        assert "content-length" not in response.request.headers
        async with engine.connect() as connection:
            rows = await connection.execute(
                text("SELECT checksum_sha256, byte_size, content FROM documents")
            )
            return response, [(str(c), int(n), str(t)) for c, n, t in rows]

    response, stored = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == status
    if status == 201:
        checksum = hashlib.sha256(body.content).hexdigest()
        assert response.json()["checksum_sha256"] == checksum
        assert response.json()["byte_size"] == size
        # The chunks were joined in order into the stored text.
        assert stored == [(checksum, size, body.content.decode())]
        assert body.taken == size
    else:
        assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
        assert BODY_CANARY not in response.text
        assert stored == []
        # Reading stopped with the chunk that crossed the cap.
        assert CAP < body.taken <= most_taken


def test_a_declared_length_over_the_cap_is_refused_without_reading_the_body(
    db_settings_for: Callable[..., Settings],
) -> None:
    body = StreamedBody(CAP * 100)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        headers = upload_headers(key, **{"Content-Length": str(CAP * 100)})
        return await client.post("/documents", content=body.chunks(), headers=headers)

    response = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
    assert body.taken == 0


def test_a_body_longer_than_its_declared_length_is_still_refused(
    db_settings_for: Callable[..., Settings],
) -> None:
    # A real server would cut the body at the declared length. The application does not rely
    # on that: it counts what it is given.
    body = StreamedBody(CAP * 100)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        headers = upload_headers(key, **{"Content-Length": "10"})
        response = await client.post("/documents", content=body.chunks(), headers=headers)
        # The understated length really was what the application saw.
        assert response.request.headers["content-length"] == "10"
        assert "transfer-encoding" not in response.request.headers
        return response, await count(engine, "documents")

    response, stored = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == 413
    assert response.json() == envelope(ErrorCode.PAYLOAD_TOO_LARGE)
    assert stored == 0
    assert CAP < body.taken <= CAP + CHUNK


@pytest.mark.parametrize(
    ("overrides", "status", "code"),
    [
        ({"Authorization": None}, 401, ErrorCode.UNAUTHORIZED),
        ({"Content-Type": "application/pdf"}, 415, ErrorCode.UNSUPPORTED_MEDIA_TYPE),
        ({"Document-Groups": "not a slug"}, 422, ErrorCode.UNKNOWN_GROUP),
    ],
    ids=["no key", "wrong media type", "malformed groups"],
)
def test_a_request_refused_for_its_headers_has_none_of_its_body_read(
    overrides: dict[str, str | None],
    status: int,
    code: ErrorCode,
    db_settings_for: Callable[..., Settings],
) -> None:
    body = StreamedBody(CAP * 100)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        headers = upload_headers(key, **overrides)
        return await client.post("/documents", content=body.chunks(), headers=headers)

    response = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert body.taken == 0


def test_the_same_upload_again_returns_the_existing_document_unchanged(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, list[dict[str, Any]], dict[str, list[str]]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        first = await client.post("/documents", content=BODY, headers=upload_headers(key))
        # The same bytes for the same group. Another title and media type are not applied.
        again = await client.post(
            "/documents",
            content=BODY,
            headers=upload_headers(
                key, **{"Document-Title": "Second title", "Content-Type": "text/plain"}
            ),
        )
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT CAST(id AS text) AS id, title, media_type, version, "
                    "updated_at = created_at AS untouched FROM documents"
                )
            )
            return (
                first,
                again,
                [dict(row) for row in rows.mappings()],
                await groups_by_document(engine),
            )

    first, again, rows, groups = run_api(db_settings_for(), scenario)

    assert first.status_code == 201
    assert again.status_code == 200
    assert again.json() == first.json()
    assert rows == [
        {
            "id": first.json()["id"],
            "title": TITLE_CANARY,
            "media_type": "text/markdown",
            "version": 1,
            "untouched": True,
        }
    ]
    assert groups == {first.json()["id"]: ["staff"]}


def test_a_group_the_existing_copy_lacks_gets_a_document_of_its_own(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Answering 200 here would tell the caller the document is shared with `board` when only
    # `staff` can read it.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[httpx.Response], dict[str, list[str]]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        responses = [
            await client.post(
                "/documents",
                content=BODY,
                headers=upload_headers(key, **{"Document-Groups": named}),
            )
            for named in ("staff", "board", "staff, board", "board", "board, staff", "staff")
        ]
        return responses, await groups_by_document(engine)

    responses, groups = run_api(db_settings_for(), scenario)

    assert [response.status_code for response in responses] == [201, 201, 201, 200, 200, 200]
    ids = [response.json()["id"] for response in responses]
    assert len(set(ids[:3])) == 3
    # Each repeat gets the oldest copy that has every group it named.
    assert ids[3:] == [ids[1], ids[2], ids[0]]
    assert groups == {ids[0]: ["staff"], ids[1]: ["board"], ids[2]: ["board", "staff"]}


def test_a_copy_shared_more_widely_than_asked_is_the_existing_document(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        first = await client.post(
            "/documents",
            content=BODY,
            headers=upload_headers(key, **{"Document-Groups": "staff, board"}),
        )
        again = await client.post("/documents", content=BODY, headers=upload_headers(key))
        return first, again, await count(engine, "documents")

    first, again, stored = run_api(db_settings_for(), scenario)

    assert (first.status_code, again.status_code, stored) == (201, 200, 1)
    assert again.json()["id"] == first.json()["id"]


def test_other_bytes_are_another_document(db_settings_for: Callable[..., Settings]) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        first = await client.post("/documents", content=BODY, headers=upload_headers(key))
        # One byte more, and the same title.
        second = await client.post("/documents", content=BODY + b"\n", headers=upload_headers(key))
        return first, second, await count(engine, "documents")

    first, second, stored = run_api(db_settings_for(), scenario)

    assert (first.status_code, second.status_code, stored) == (201, 201, 2)
    assert first.json()["id"] != second.json()["id"]


def test_a_colleague_in_the_same_group_gets_the_existing_document(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, int]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff", "board"])
        first = await client.post("/documents", content=BODY, headers=upload_headers(alice))
        again = await client.post("/documents", content=BODY, headers=upload_headers(bob))
        return first, again, await count(engine, "documents")

    first, again, stored = run_api(db_settings_for(), scenario)

    assert (first.status_code, again.status_code, stored) == (201, 200, 1)
    assert again.json()["id"] == first.json()["id"]


def test_the_same_bytes_in_a_document_the_caller_cannot_read_are_stored_anew(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Same tenant, another group. Answering with the hidden document's id, or with anything
    # but a plain 201, would tell the caller that the text already exists somewhere.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[httpx.Response], dict[str, list[str]]]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["board"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff"])
        hidden = await client.post(
            "/documents",
            content=BODY,
            headers=upload_headers(alice, **{"Document-Groups": "board"}),
        )
        mine = await client.post("/documents", content=BODY, headers=upload_headers(bob))
        # What bob gets when no such bytes exist anywhere: the comparison for `mine`.
        fresh = await client.post("/documents", content=OTHER_BODY, headers=upload_headers(bob))
        # The older hidden copy must not stand in the way of finding bob's own.
        again = await client.post("/documents", content=BODY, headers=upload_headers(bob))
        return [hidden, mine, fresh, again], await groups_by_document(engine)

    (hidden, mine, fresh, again), groups = run_api(db_settings_for(), scenario)

    assert [r.status_code for r in (hidden, mine, fresh, again)] == [201, 201, 201, 200]
    assert mine.json()["id"] != hidden.json()["id"]
    assert mine.json()["checksum_sha256"] == hidden.json()["checksum_sha256"]
    assert set(mine.json()) == set(fresh.json())
    assert dict(mine.headers).keys() == dict(fresh.headers).keys()
    assert again.json()["id"] == mine.json()["id"]
    assert groups == {
        hidden.json()["id"]: ["board"],
        mine.json()["id"]: ["staff"],
        fresh.json()["id"]: ["staff"],
    }


def test_a_document_for_everyone_is_found_only_when_everyone_is_named(
    db_settings_for: Callable[..., Settings],
) -> None:
    # `all` is a group like any other: nothing here knows that it contains `staff`.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[int], list[str]]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["board"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff"])
        responses = [
            await client.post(
                "/documents",
                content=BODY,
                headers=upload_headers(key, **{"Document-Groups": named}),
            )
            for key, named in ((alice, "all"), (bob, "all"), (bob, "staff"))
        ]
        return [r.status_code for r in responses], [r.json()["id"] for r in responses]

    statuses, ids = run_api(db_settings_for(), scenario)

    assert statuses == [201, 200, 201]
    assert ids[1] == ids[0]
    assert ids[2] != ids[0]


def test_the_same_bytes_in_another_tenant_are_stored_anew(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, httpx.Response, int]:
        acme = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        other = await issue_key(engine, tenant="other", principal="alice", groups=["staff"])
        first = await client.post(
            "/documents", content=BODY, headers=upload_headers(acme, **{"Document-Groups": "all"})
        )
        second = await client.post(
            "/documents", content=BODY, headers=upload_headers(other, **{"Document-Groups": "all"})
        )
        return first, second, await count(engine, "documents")

    first, second, stored = run_api(db_settings_for(), scenario)

    assert (first.status_code, second.status_code, stored) == (201, 201, 2)
    assert first.json()["id"] != second.json()["id"]


def test_the_duplicate_query_itself_stays_inside_the_callers_tenant(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The service only ever passes the caller's own groups, and the schema ties a document's
    # groups to its tenant. The query must not depend on either: asked for another tenant's
    # group, it still finds nothing outside the caller's tenant.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[object, object, str]:
        await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        other = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        foreign = await client.post("/documents", content=BODY, headers=upload_headers(other))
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
            checksum = foreign.json()["checksum_sha256"]
            alice = Principal(id=alice_id, tenant_id=acme_id, group_ids=frozenset({other_staff}))
            carol = Principal(id=carol_id, tenant_id=other_id, group_ids=frozenset({other_staff}))
            return (
                await select_shared_duplicate(connection, alice, checksum, [other_staff]),
                await select_shared_duplicate(connection, carol, checksum, [other_staff]),
                foreign.json()["id"],
            )

    for_acme, for_other, foreign_id = run_api(db_settings_for(), scenario)

    assert for_acme is None
    # The same question from inside the other tenant does find it: the query can match.
    assert str(for_other) == foreign_id


def test_of_several_copies_with_the_named_group_the_oldest_is_returned(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[int], list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff", "board"])
        responses = [
            await client.post(
                "/documents",
                content=BODY,
                headers=upload_headers(key, **{"Document-Groups": named}),
            )
            # The second is a new copy, since the first lacks `board`. Both have `staff`.
            for named in ("staff", "staff, board", "staff")
        ]
        return [r.status_code for r in responses], [r.json()["id"] for r in responses]

    statuses, ids = run_api(db_settings_for(), scenario)

    assert statuses == [201, 201, 200]
    assert ids[0] != ids[1]
    assert ids[2] == ids[0]


def test_a_repeated_upload_with_a_group_the_caller_cannot_use_is_still_refused(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> httpx.Response:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await issue_key(engine, tenant="acme", principal="bob", groups=["board"])
        await client.post("/documents", content=BODY, headers=upload_headers(alice))
        return await client.post(
            "/documents",
            content=BODY,
            headers=upload_headers(alice, **{"Document-Groups": "staff, board"}),
        )

    response = run_api(db_settings_for(), scenario)

    assert response.status_code == 422
    assert response.json() == envelope(ErrorCode.UNKNOWN_GROUP)


def test_an_oversized_or_repeated_upload_leaves_no_text_in_the_logs(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # Streamed, so the application has taken the first chunks, canary included, when it
    # refuses. A body refused for its declared length would never be held at all.
    oversized = StreamedBody(CAP * 3)

    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> str:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        statuses = []
        for body in (BODY, BODY, oversized.chunks()):
            response = await client.post("/documents", content=body, headers=upload_headers(key))
            statuses.append(response.status_code)
            assert BODY_CANARY not in response.text
        assert statuses == [201, 200, 413]
        return key

    with capturing_all_logs(caplog):
        key = run_api(db_settings_for(max_document_bytes=CAP), scenario)

    assert oversized.taken > len(BODY_CANARY)
    logged = captured_log_text(caplog)
    for line in ("POST /documents 201", "POST /documents 200", "POST /documents 413"):
        assert line in logged
    for secret in (BODY_CANARY, TITLE_CANARY, key.rsplit("_", 1)[1]):
        assert secret not in logged
