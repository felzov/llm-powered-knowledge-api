"""Isolation across every endpoint, and what a delete guarantees once it commits.

One document belongs to alice's group. Three callers may not read it: another tenant (with a
group of the same slug), another group of alice's tenant, and a caller in no group at all. Each
of them, at every endpoint, gets exactly what they would get if the document did not exist.
Then alice deletes it, and no endpoint returns it again, nor shows it to the model.
"""

import json
from collections.abc import Callable
from typing import Any
from uuid import uuid4

import httpx
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import ModelOutput, ModelReply, StopReason, Usage
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, run_api
from tests.integration.test_documents_read import fingerprint, leave_all_groups

CANARY = "CANARY-isolation-doc-5b09"
CONTENT = (
    "# Runbook\n\nIntro.\n\n"
    "## Restart\n\nStop the worker, then start it again with the new settings.\n\n"
    f"## Rotate\n\n{CANARY} rotates the keys every ninety days.\n"
)
CHUNK_TEXTS = [chunk.text for chunk in chunk_document(CONTENT, "text/markdown")]
QUESTION = CHUNK_TEXTS[1]
OTHER_CONTENT = "# Handbook\n\n## Holidays\n\nThe office closes on public holidays.\n"
OTHER_TEXTS = [chunk.text for chunk in chunk_document(OTHER_CONTENT, "text/markdown")]
PUT_BODY = b"# Runbook\n\nReplaced.\n"
# Every caller who may not read the document, and the group each uploads to.
OUTSIDERS = {
    "another tenant": ("other", "carol", "staff"),
    "same tenant, another group": ("acme", "bob", "board"),
    "no groups": ("acme", "dave", "staff"),
}
NOT_FOUND = {"error": {"code": "not_found", "message": MESSAGES[ErrorCode.NOT_FOUND]}}
ABSTAINED = {"status": "abstained", "reason": "insufficient_evidence"}


def abstaining_reply() -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=100, output_tokens=10),
        output=ModelOutput(status="insufficient_evidence", answer="", citations=()),
    )


async def upload(
    client: httpx.AsyncClient, key: str, groups: str, content: str = CONTENT
) -> httpx.Response:
    return await client.post(
        "/documents",
        content=content.encode(),
        headers={
            **bearer(key),
            "Content-Type": "text/markdown",
            "Document-Title": "Runbook",
            "Document-Groups": groups,
        },
    )


async def by_id(client: httpx.AsyncClient, key: str, document_id: str) -> dict[str, httpx.Response]:
    """The three requests on one id; the delete last, so it cannot hide the others' answers."""
    path = f"/documents/{document_id}"
    return {
        "GET": await client.get(path, headers=bearer(key)),
        "PUT": await client.put(
            path,
            content=PUT_BODY,
            headers={**bearer(key), "Content-Type": "text/markdown", "Document-Title": "New"},
        ),
        "DELETE": await client.delete(path, headers=bearer(key)),
    }


async def search(client: httpx.AsyncClient, key: str) -> httpx.Response:
    return await client.post("/search", json={"query": QUESTION}, headers=bearer(key))


async def ask(client: httpx.AsyncClient, key: str) -> httpx.Response:
    return await client.post("/ask", json={"question": QUESTION}, headers=bearer(key))


async def document_state(engine: AsyncEngine) -> list[tuple[Any, ...]]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT CAST(d.id AS text), d.version, d.title, d.checksum_sha256, "
                "(SELECT count(*) FROM chunks c WHERE c.document_id = d.id) "
                "FROM documents d ORDER BY d.created_at"
            )
        )
        return [tuple(row) for row in rows]


async def chunk_ids(engine: AsyncEngine, document_id: str) -> set[str]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text("SELECT CAST(id AS text) FROM chunks WHERE document_id = CAST(:id AS uuid)"),
            {"id": document_id},
        )
        return {str(row[0]) for row in rows}


async def query_log_text(engine: AsyncEngine) -> str:
    """Every `query_log` row as JSON text. The table has no text columns (pinned in
    `test_query_log.py`), so this checks that nothing put text in it some other way."""
    async with engine.connect() as connection:
        rows = await connection.execute(
            text("SELECT CAST(row_to_json(q) AS text) FROM query_log q")
        )
        texts = [str(row[0]) for row in rows]
    assert texts
    return json.dumps(texts)


def document_ids(response: httpx.Response, field: str) -> list[str]:
    """The document ids a list (`documents`) or search (`results`) answer names, in order."""
    assert response.status_code == 200
    key = "id" if field == "documents" else "document_id"
    return [str(item[key]) for item in response.json()[field]]


async def logged_retrievals(engine: AsyncEngine) -> list[list[str]]:
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT CAST(retrieved_chunk_ids AS text[]) FROM query_log ORDER BY created_at, id"
            )
        )
        return [list(row[0]) for row in rows]


def test_every_endpoint_answers_an_outsider_as_if_the_document_did_not_exist(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Only alice's own question may reach the model; anything an outsider retrieved would.
    model = FakeAnswerModel([abstaining_reply()])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> dict[str, Any]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        keys = {
            case: await issue_key(engine, tenant=tenant, principal=name, groups=[group])
            for case, (tenant, name, group) in OUTSIDERS.items()
        }
        await leave_all_groups(engine, "dave")
        created = await upload(client, alice, "staff")
        assert created.status_code == 201
        document_id: str = created.json()["id"]
        before = await document_state(engine)

        seen: dict[str, Any] = {"document_id": document_id, "cases": {}}
        for case, key in keys.items():
            group = OUTSIDERS[case][2]
            seen["cases"][case] = {
                "by id": await by_id(client, key, document_id),
                "missing": await by_id(client, key, str(uuid4())),
                "list": await client.get("/documents", headers=bearer(key)),
                "search": await search(client, key),
                "ask": await ask(client, key),
                # The same bytes to the caller's own group: never "already stored as D".
                "upload": await upload(client, key, group),
                # Now the caller has a copy with the same text, so the same vectors and scores:
                # only access control can keep alice's document out of these answers.
                "list after": await client.get("/documents", headers=bearer(key)),
                "search after": await search(client, key),
            }
        seen["model calls before alice"] = model.calls
        seen["alice list"] = await client.get("/documents", headers=bearer(alice))
        seen["alice search"] = await search(client, alice)
        seen["alice ask"] = await ask(client, alice)
        seen["alice chunks"] = await chunk_ids(engine, document_id)
        seen["retrievals"] = await logged_retrievals(engine)
        seen["state"] = (before, await document_state(engine))
        return seen

    seen = run_api(db_settings_for(ask_min_score=-1.0), scenario, answer_model=model)

    document_id = seen["document_id"]
    own_ids = {}
    for case, answers in seen["cases"].items():
        # The id that exists and an id nothing has: the same answer, byte for byte, for each
        # method; and every method's 404 is the same one.
        expected = fingerprint(answers["missing"]["GET"])
        assert expected[0] == 404, case
        assert answers["missing"]["GET"].json() == NOT_FOUND, case
        for method in ("GET", "PUT", "DELETE"):
            assert fingerprint(answers["by id"][method]) == expected, (case, method)
            assert fingerprint(answers["missing"][method]) == expected, (case, method)
        assert document_ids(answers["list"], "documents") == [], case
        assert document_ids(answers["search"], "results") == [], case
        assert answers["ask"].status_code == 200, case
        assert answers["ask"].json() == ABSTAINED, case
        assert document_id not in answers["upload"].text, case
        assert CANARY not in answers["upload"].text, case
        if case == "no groups":
            # One in no group cannot upload, and still sees nothing.
            no_groups = answers["upload"]
            assert (no_groups.status_code, no_groups.json()["error"]["code"]) == (
                422,
                "unknown_group",
            )
            assert document_ids(answers["list after"], "documents") == []
            assert document_ids(answers["search after"], "results") == []
            continue
        # A caller in a group gets a new document of their own, and sees only that one.
        assert answers["upload"].status_code == 201, case
        own = str(answers["upload"].json()["id"])
        own_ids[case] = own
        assert document_ids(answers["list after"], "documents") == [own], case
        found = document_ids(answers["search after"], "results")
        assert found == [own] * len(CHUNK_TEXTS), case
    # Nothing an outsider asked reached the model, and nothing was logged as retrieved for them.
    assert seen["model calls before alice"] == 0
    *outsider_rows, alice_row = seen["retrievals"]
    assert outsider_rows == [[] for _ in OUTSIDERS]
    # The document is there all along, and alice sees exactly hers, not the outsiders' copies.
    assert document_ids(seen["alice list"], "documents") == [document_id]
    assert document_ids(seen["alice search"], "results") == [document_id] * len(CHUNK_TEXTS)
    assert seen["alice ask"].json() == ABSTAINED
    assert model.calls == 1
    sources = model.requests[0].sources
    assert sorted(source.text for source in sources) == sorted(CHUNK_TEXTS)
    assert set(alice_row) == seen["alice chunks"]
    assert len(alice_row) == len(CHUNK_TEXTS)
    # No outsider's PUT or DELETE changed it; only their own uploads were added.
    before, after = seen["state"]
    assert before == [after[0]]
    assert {row[0] for row in after[1:]} == set(own_ids.values())
    assert len(after) == 1 + len(own_ids)


def test_once_a_delete_commits_no_endpoint_returns_the_document_or_shows_it_to_the_model(
    db_settings_for: Callable[..., Settings],
) -> None:
    # One question before the delete, then one from each reader of the group after it.
    model = FakeAnswerModel([abstaining_reply() for _ in range(3)])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> dict[str, Any]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        erin = await issue_key(engine, tenant="acme", principal="erin", groups=["staff"])
        created = await upload(client, alice, "staff")
        kept = await upload(client, alice, "staff", content=OTHER_CONTENT)
        assert (created.status_code, kept.status_code) == (201, 201)
        document_id: str = created.json()["id"]
        gone_chunks = await chunk_ids(engine, document_id)
        assert len(gone_chunks) == len(CHUNK_TEXTS)
        seen: dict[str, Any] = {
            "document_id": document_id,
            "kept_id": str(kept.json()["id"]),
            "gone_chunks": gone_chunks,
            "kept_chunks": await chunk_ids(engine, str(kept.json()["id"])),
            "search before": await search(client, alice),
            "ask before": await ask(client, alice),
        }
        deleted = await client.delete(f"/documents/{document_id}", headers=bearer(alice))
        assert deleted.status_code == 204
        seen |= {
            "by id": await by_id(client, alice, document_id),
            "missing": await by_id(client, alice, str(uuid4())),
            "list": {
                name: await client.get("/documents", headers=bearer(key))
                for name, key in (("alice", alice), ("erin", erin))
            },
            "search": {
                name: await search(client, key) for name, key in (("alice", alice), ("erin", erin))
            },
            "ask": {
                name: await ask(client, key) for name, key in (("alice", alice), ("erin", erin))
            },
            "upload again": await upload(client, alice, "staff"),
            "retrievals": await logged_retrievals(engine),
            "query_log": await query_log_text(engine),
        }
        return seen

    seen = run_api(db_settings_for(ask_min_score=-1.0), scenario, answer_model=model)

    document_id, kept_id = seen["document_id"], seen["kept_id"]
    # Before the delete the same search and question find it and show it to the model.
    assert document_ids(seen["search before"], "results")[0] == document_id
    assert seen["ask before"].json() == ABSTAINED
    assert set(CHUNK_TEXTS) <= {source.text for source in model.requests[0].sources}
    # After it, every request on its id answers as for an id nothing has.
    expected = fingerprint(seen["missing"]["GET"])
    assert seen["missing"]["GET"].json() == NOT_FOUND
    for method in ("GET", "PUT", "DELETE"):
        assert fingerprint(seen["by id"][method]) == expected, method
    # Neither the reader who deleted it nor another reader of the group sees it again.
    for name in ("alice", "erin"):
        assert document_ids(seen["list"][name], "documents") == [kept_id], name
        assert document_ids(seen["search"][name], "results") == [kept_id] * len(OTHER_TEXTS)
        assert seen["ask"][name].json() == ABSTAINED, name
    # Both questions after the delete reached the model with exactly the kept document's
    # passages, though k (5) had room for the deleted ones.
    assert model.calls == 3
    for request in model.requests[1:]:
        assert sorted(source.text for source in request.sources) == sorted(OTHER_TEXTS)
        assert all(CANARY not in source.text for source in request.sources)
    # The log keeps the deleted chunks' ids where a question retrieved them before the delete,
    # as ids only; no question after the delete retrieved one.
    before, *after = seen["retrievals"]
    assert set(before) == seen["gone_chunks"] | seen["kept_chunks"]
    assert [set(retrieved) for retrieved in after] == [seen["kept_chunks"]] * 2
    # The same bytes again are a new document, not the deleted one coming back.
    again = seen["upload again"]
    assert again.status_code == 201
    assert again.json()["id"] != document_id
    # Neither the deleted document's text nor the question is in any row, before or after.
    assert CANARY not in seen["query_log"]
    assert "Stop the worker" not in seen["query_log"]
