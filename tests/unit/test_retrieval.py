"""What retrieval decides before any query is sent."""

import asyncio
from collections.abc import Sequence
from typing import Any, cast
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.data.retrieval import retrieve_visible_chunks
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.retrieval import RetrievedChunk

SOMEONE = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))


class NoQueries:
    """A connection that must not be used."""

    async def execute(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("queried")


async def retrieve(
    connection: NoQueries, principal: Principal, query: Sequence[float] = (1.0, 0.0), k: int = 5
) -> list[RetrievedChunk]:
    return await retrieve_visible_chunks(
        cast(AsyncConnection, connection), principal, query, "fake-embedder-v1", k
    )


def test_a_caller_in_no_group_finds_nothing_without_a_query() -> None:
    nobody = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset())

    assert asyncio.run(retrieve(NoQueries(), nobody)) == []


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_refused(k: int) -> None:
    with pytest.raises(ValueError, match="k must be"):
        asyncio.run(retrieve(NoQueries(), SOMEONE, k=k))


@pytest.mark.parametrize("query", [[], [0.0, 0.0], [float("nan"), 1.0]])
def test_a_query_that_is_not_a_direction_is_refused(query: list[float]) -> None:
    with pytest.raises(ValueError, match="vector"):
        asyncio.run(retrieve(NoQueries(), SOMEONE, query))
