"""The one retrieval query against a real PostgreSQL: who finds what, and in which order.

Every test writes inside a transaction that is rolled back.
"""

import logging
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.config import Settings
from knowledge_api.data.documents import delete_readable_document
from knowledge_api.data.retrieval import retrieve_visible_chunks, retrieve_visible_passages
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.retrieval import RetrievedChunk
from tests.integration.test_chunk_schema import MODEL, embed, make_chunk
from tests.integration.test_schema import (
    Tenant,
    insert,
    make_document,
    make_tenant,
    run_in_rolled_back_transaction,
)

# The query of most tests. A chunk with this very vector is its exact nearest neighbour.
QUERY = [1.0, 0.0]


def caller(tenant: Tenant, *group_ids: Any) -> Principal:
    """The tenant's principal, in its `staff` group unless other groups are given."""
    return Principal(
        id=tenant.principal_id,
        tenant_id=tenant.id,
        group_ids=frozenset(group_ids or (tenant.group_id,)),
    )


async def make_group(connection: AsyncConnection, tenant: Tenant, slug: str) -> Any:
    return await insert(connection, "groups", tenant_id=tenant.id, slug=slug)


async def store(
    connection: AsyncConnection,
    tenant: Tenant,
    *vectors: list[float],
    groups: Sequence[Any] | None = None,
    model: str = MODEL,
    title: str = "Runbook",
) -> tuple[Any, list[Any]]:
    """A document shared with `groups` (`staff` by default), with one chunk per vector."""
    document_id = await make_document(connection, tenant, title=title)
    for group_id in [tenant.group_id] if groups is None else groups:
        await insert(
            connection,
            "document_groups",
            tenant_id=tenant.id,
            document_id=document_id,
            group_id=group_id,
        )
    chunk_ids = []
    for ordinal, vector in enumerate(vectors):
        chunk_id = await make_chunk(connection, tenant, document_id, ordinal=ordinal)
        await embed(connection, chunk_id, vector, model=model)
        chunk_ids.append(chunk_id)
    return document_id, chunk_ids


async def find(
    connection: AsyncConnection,
    principal: Principal,
    query: Sequence[float] = QUERY,
    *,
    model: str = MODEL,
    k: int = 5,
) -> list[RetrievedChunk]:
    return await retrieve_visible_chunks(connection, principal, query, model, k)


def ids(found: list[RetrievedChunk]) -> list[UUID]:
    return [chunk.chunk_id for chunk in found]


async def find_passage_chunks(
    connection: AsyncConnection, principal: Principal, *, k: int
) -> list[RetrievedChunk]:
    passages = await retrieve_visible_passages(connection, principal, QUERY, MODEL, k)
    return [passage.chunk for passage in passages]


@pytest.mark.parametrize("finder", [find, find_passage_chunks], ids=["chunks", "passages"])
def test_a_forbidden_nearest_chunk_is_not_returned_and_takes_no_place(
    db_settings_for: Callable[..., Settings], finder: Callable[..., Any]
) -> None:
    # The leak test. More forbidden chunks than k, all exact matches: a query that limited first
    # and filtered afterwards would come back empty, not only a query that forgot to filter.
    k = 3

    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[Any], list[Any]]:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        board = await make_group(connection, acme, "board")
        _, hidden = await store(connection, acme, *[QUERY] * (k + 1), groups=[board])
        _, foreign = await store(connection, other, *[QUERY] * (k + 1))
        _, unshared = await store(connection, acme, *[QUERY] * (k + 1), groups=[])
        _, visible = await store(
            connection, acme, [0.1, 1.0], [0.5, 1.0], [0.3, 1.0], [0.0, 1.0], [0.0, -1.0]
        )
        found = ids(await finder(connection, caller(acme), k=k))
        return found, [visible[1], visible[2], visible[0]], [*hidden, *foreign, *unshared]

    found, nearest_visible, forbidden = run_in_rolled_back_transaction(db_settings_for(), body)

    assert found == nearest_visible
    assert not set(found) & set(forbidden)


def test_each_caller_finds_only_what_they_may_read(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> dict[str, tuple[list[UUID], list[Any]]]:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        board = await make_group(connection, acme, "board")
        empty = await make_group(connection, acme, "empty")
        _, staff_chunk = await store(connection, acme, [1.0, 0.1])
        _, board_chunk = await store(connection, acme, [1.0, 0.2], groups=[board])
        _, both_chunk = await store(connection, acme, [1.0, 0.3], groups=[acme.group_id, board])
        _, other_chunk = await store(connection, other, [1.0, 0.0])
        return {
            "staff": (ids(await find(connection, caller(acme))), staff_chunk + both_chunk),
            "board": (ids(await find(connection, caller(acme, board))), board_chunk + both_chunk),
            # A document shared with two of the caller's groups is found once.
            "staff and board": (
                ids(await find(connection, caller(acme, acme.group_id, board))),
                staff_chunk + board_chunk + both_chunk,
            ),
            "a group with no documents": (ids(await find(connection, caller(acme, empty))), []),
            "another tenant": (ids(await find(connection, caller(other))), other_chunk),
        }

    for who, (found, expected) in run_in_rolled_back_transaction(db_settings_for(), body).items():
        assert found == expected, who


def test_the_tenant_is_checked_as_well_as_the_groups(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Cannot happen through the API: a principal's groups are of its own tenant. If that ever
    # broke, the tenant still has to keep the document in.
    async def body(connection: AsyncConnection) -> tuple[int, int]:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        await store(connection, acme, QUERY)
        mixed = replace(caller(acme), tenant_id=other.id)
        return len(await find(connection, caller(acme))), len(await find(connection, mixed))

    assert run_in_rolled_back_transaction(db_settings_for(), body) == (1, 0)


def test_only_vectors_of_the_named_model_are_compared(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[UUID], list[UUID], Any]:
        acme = await make_tenant(connection, "acme")
        _, (chunk,) = await store(connection, acme, [0.0, 1.0])
        # The same chunk under a second model, and a chunk only the second model knows: both
        # exact matches, so either would be first if the model were not looked at.
        await embed(connection, chunk, QUERY, model="other-model")
        _, (other_only,) = await store(connection, acme, QUERY, model="other-model")
        return (
            ids(await find(connection, caller(acme))),
            sorted(ids(await find(connection, caller(acme), model="other-model"))),
            ids(await find(connection, caller(acme), model="unknown-model")),
            (chunk, other_only),
        )

    mine, others, unknown, (chunk, other_only) = run_in_rolled_back_transaction(
        db_settings_for(), body
    )

    assert mine == [chunk]
    assert others == sorted([chunk, other_only])
    assert unknown == []


def test_a_vector_of_another_size_is_passed_over_instead_of_failing_the_search(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[UUID], Any]:
        acme = await make_tenant(connection, "acme")
        _, (good, _) = await store(connection, acme, [0.5, 0.5], [1.0, 0.0, 0.0])
        return (
            ids(await find(connection, caller(acme))),
            ids(await find(connection, caller(acme), [1.0, 0.0, 0.0, 0.0])),
            good,
        )

    found, wrong_query, good = run_in_rolled_back_transaction(db_settings_for(), body)

    assert found == [good]
    assert wrong_query == []


def test_chunks_are_ranked_by_direction_not_by_distance(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Euclidean distance would rank the first one last and the inner product would rank it
    # first; by angle it is second.
    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[Any], list[float]]:
        acme = await make_tenant(connection, "acme")
        _, chunks = await store(connection, acme, [10.0, 1.0], [0.5, 0.0], [-1.0, 0.0], [0.0, 2.0])
        found = await find(connection, caller(acme))
        return ids(found), chunks, [chunk.score for chunk in found]

    found, chunks, scores = run_in_rolled_back_transaction(db_settings_for(), body)

    assert found == [chunks[1], chunks[0], chunks[3], chunks[2]]
    # The cosine of the angle: 1 - cosine distance.
    assert scores == pytest.approx([1.0, 10 / 101**0.5, 0.0, -1.0])


def test_equal_scores_are_ordered_by_chunk_id(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[Any]]:
        acme = await make_tenant(connection, "acme")
        _, chunks = await store(connection, acme, *[QUERY] * 12)
        return ids(await find(connection, caller(acme), k=5)), chunks

    found, chunks = run_in_rolled_back_transaction(db_settings_for(), body)

    assert found == sorted(chunks)[:5]


@pytest.mark.parametrize(("k", "expected"), [(1, 1), (2, 2), (3, 3), (20, 3)])
def test_at_most_k_chunks_are_returned(
    k: int, expected: int, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> int:
        acme = await make_tenant(connection, "acme")
        await store(connection, acme, [1.0, 0.1], [1.0, 0.2])
        await store(connection, acme, [1.0, 0.3])
        return len(await find(connection, caller(acme), k=k))

    assert run_in_rolled_back_transaction(db_settings_for(), body) == expected


def test_a_result_says_where_the_chunk_is(db_settings_for: Callable[..., Settings]) -> None:
    content = "# Runbook\n\n## Restart\n\nStop it.\n"
    start = content.index("## Restart")

    async def body(connection: AsyncConnection) -> tuple[list[RetrievedChunk], Any, Any]:
        acme = await make_tenant(connection, "acme")
        document_id, _ = await store(connection, acme, title="On-call")
        chunk_id = await make_chunk(
            connection,
            acme,
            document_id,
            document_version=3,
            ordinal=1,
            heading_path=["Runbook", "Restart"],
            char_start=start,
            char_end=len(content),
            text=content[start:],
        )
        await embed(connection, chunk_id, QUERY)
        return await find(connection, caller(acme)), document_id, chunk_id

    found, document_id, chunk_id = run_in_rolled_back_transaction(db_settings_for(), body)

    assert found == [
        RetrievedChunk(
            chunk_id=chunk_id,
            document_id=document_id,
            document_version=3,
            title="On-call",
            heading_path=("Runbook", "Restart"),
            char_start=start,
            char_end=len(content),
            score=1.0,
        )
    ]


def test_a_deleted_document_is_not_found(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> tuple[list[UUID], list[UUID], Any, Any]:
        acme = await make_tenant(connection, "acme")
        deleted, (gone,) = await store(connection, acme, QUERY)
        _, (kept,) = await store(connection, acme, [0.0, 1.0])
        before = ids(await find(connection, caller(acme)))
        assert await delete_readable_document(connection, caller(acme), deleted)
        return before, ids(await find(connection, caller(acme))), gone, kept

    before, after, gone, kept = run_in_rolled_back_transaction(db_settings_for(), body)

    assert before == [gone, kept]
    assert after == [kept]


def test_passages_are_the_same_chunks_with_their_stored_text(
    db_settings_for: Callable[..., Settings],
) -> None:
    texts = ["First section text.", "Second, longer section text.", "Third."]

    async def body(connection: AsyncConnection) -> tuple[list[Any], list[Any]]:
        acme = await make_tenant(connection, "acme")
        document_id = await make_document(connection, acme)
        await insert(
            connection,
            "document_groups",
            tenant_id=acme.id,
            document_id=document_id,
            group_id=acme.group_id,
        )
        for ordinal, (text, vector) in enumerate(
            zip(texts, [[0.0, 1.0], [1.0, 0.0], [1.0, 1.0]], strict=True)
        ):
            chunk_id = await make_chunk(
                connection, acme, document_id, ordinal=ordinal, text=text, char_end=len(text)
            )
            await embed(connection, chunk_id, vector)
        chunks = await find(connection, caller(acme))
        passages = await retrieve_visible_passages(connection, caller(acme), QUERY, MODEL, 5)
        return chunks, passages

    chunks, passages = run_in_rolled_back_transaction(db_settings_for(), body)

    assert [passage.chunk for passage in passages] == chunks
    assert [passage.text for passage in passages] == [texts[1], texts[2], texts[0]]


def test_a_caller_in_no_group_gets_no_passages(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> list[Any]:
        acme = await make_tenant(connection, "acme")
        await store(connection, acme, QUERY)
        nobody = replace(caller(acme), group_ids=frozenset())
        return await retrieve_visible_passages(connection, nobody, QUERY, MODEL, 5)

    assert run_in_rolled_back_transaction(db_settings_for(), body) == []


def test_chunk_text_never_reaches_the_log_at_debug(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # The statement now returns chunk text, and SQLAlchemy logs every result row at DEBUG. The
    # engine's filter (`data/engine.py`) must drop those records whatever level is set.
    canary = "CANARY-chunk-text-6d0b"

    async def body(connection: AsyncConnection) -> list[Any]:
        acme = await make_tenant(connection, "acme")
        document_id = await make_document(connection, acme)
        await insert(
            connection,
            "document_groups",
            tenant_id=acme.id,
            document_id=document_id,
            group_id=acme.group_id,
        )
        chunk_id = await make_chunk(
            connection, acme, document_id, text=canary, char_end=len(canary)
        )
        await embed(connection, chunk_id, QUERY)
        return await retrieve_visible_passages(connection, caller(acme), QUERY, MODEL, 5)

    with caplog.at_level(logging.DEBUG, logger="sqlalchemy.engine"):
        passages = run_in_rolled_back_transaction(db_settings_for(), body)

    assert [passage.text for passage in passages] == [canary]
    # Statements are logged at INFO: the capture is working, and the rows are what is missing.
    assert any("chunk_embeddings" in record.getMessage() for record in caplog.records)
    assert not any(canary in record.getMessage() for record in caplog.records)
