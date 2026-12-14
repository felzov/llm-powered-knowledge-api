"""The query log table against a real PostgreSQL: what it holds, and that text has no place in it.

Like `test_schema.py`, tests that change the schema migrate down and up first, and writes happen
inside a transaction that is rolled back.
"""

from collections.abc import Callable
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.query_log import insert_query_log
from knowledge_api.domain.query_log import OUTCOMES, QueryLogEntry
from tests.integration.conftest import run_with_engine
from tests.integration.test_schema import (
    CHECK_VIOLATION,
    NOT_NULL_VIOLATION,
    assert_refused,
    run_in_rolled_back_transaction,
    server_field,
)
from tests.migration_helpers import migrate

FOUND = [uuid4(), uuid4()]

# Every column, its type and whether it may be NULL. A new column fails this test, so one that
# could hold text (a question, an answer) cannot be added without changing it here on purpose.
# NULL matters too: a CHECK that reads a NULL passes, so a nullable column escapes its checks.
COLUMNS = {
    "id": ("uuid", "NO"),
    "tenant_id": ("uuid", "NO"),
    "principal_id": ("uuid", "NO"),
    "created_at": ("timestamp with time zone", "NO"),
    "outcome": ("text", "NO"),
    "retrieved_chunk_ids": ("ARRAY", "NO"),
    "cited_chunk_ids": ("ARRAY", "NO"),
    "rejected_citations": ("integer", "NO"),
    "prompt_version": ("text", "YES"),
    "model_id": ("text", "YES"),
    "latency_ms": ("integer", "NO"),
    "input_tokens": ("integer", "YES"),
    "output_tokens": ("integer", "YES"),
}


def row(**overrides: Any) -> dict[str, Any]:
    """Column values of an answered request, as raw SQL parameters."""
    return {
        "tenant_id": uuid4(),
        "principal_id": uuid4(),
        "outcome": "answered",
        "retrieved_chunk_ids": FOUND,
        "cited_chunk_ids": FOUND[:1],
        "rejected_citations": 0,
        "prompt_version": "answer-2026-12-13.2",
        "model_id": "fake-answer-model-v1",
        "latency_ms": 5,
        "input_tokens": 100,
        "output_tokens": 20,
        **overrides,
    }


async def insert_raw(connection: AsyncConnection, values: dict[str, Any]) -> None:
    """Insert without `QueryLogEntry`, so the table's own rules are what is tested."""
    columns = ", ".join(values)
    placeholders = ", ".join(
        f"CAST(:{name} AS uuid[])" if name.endswith("_chunk_ids") else f":{name}" for name in values
    )
    await connection.execute(
        text(f"INSERT INTO query_log ({columns}) VALUES ({placeholders})"), values
    )


async def table_exists(engine: AsyncEngine) -> bool:
    async with engine.connect() as connection:
        result = await connection.execute(text("SELECT to_regclass('query_log') IS NOT NULL"))
        return bool(result.scalar_one())


def test_the_migration_adds_the_table_and_removes_it_again(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> list[bool]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        states = [await table_exists(engine)]
        await migrate(engine, "down", "0002")
        states.append(await table_exists(engine))
        await migrate(engine, "up", "head")
        states.append(await table_exists(engine))
        return states

    assert run_with_engine(db_settings_for(), body) == [True, False, True]


def test_the_columns_are_ids_counts_and_names_only(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> dict[str, tuple[str, str]]:
        result = await connection.execute(
            text(
                "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = 'query_log'"
            )
        )
        return {str(name): (str(kind), str(nullable)) for name, kind, nullable in result}

    assert run_in_rolled_back_transaction(db_settings_for(), body) == COLUMNS


def test_an_entry_is_stored_as_given(db_settings_for: Callable[..., Settings]) -> None:
    entry = QueryLogEntry(
        tenant_id=uuid4(),
        principal_id=uuid4(),
        outcome="answered",
        retrieved_chunk_ids=tuple(FOUND),
        cited_chunk_ids=(FOUND[1],),
        rejected_citations=2,
        prompt_version="answer-2026-12-13.2",
        model_id="fake-answer-model-v1",
        latency_ms=37,
        input_tokens=1200,
        output_tokens=80,
    )

    async def body(connection: AsyncConnection) -> tuple[Any, ...]:
        await insert_query_log(connection, entry)
        result = await connection.execute(
            text(
                "SELECT tenant_id, principal_id, outcome, retrieved_chunk_ids, cited_chunk_ids, "
                "rejected_citations, prompt_version, model_id, latency_ms, input_tokens, "
                "output_tokens, created_at IS NOT NULL, id IS NOT NULL FROM query_log"
            )
        )
        return tuple(result.one())

    stored = run_in_rolled_back_transaction(db_settings_for(), body)

    assert stored == (
        entry.tenant_id,
        entry.principal_id,
        "answered",
        FOUND,
        [FOUND[1]],
        2,
        "answer-2026-12-13.2",
        "fake-answer-model-v1",
        37,
        1200,
        80,
        True,
        True,
    )
    assert all(isinstance(value, UUID) for value in stored[3])


def test_an_abstention_before_the_model_is_stored(
    db_settings_for: Callable[..., Settings],
) -> None:
    entry = QueryLogEntry(
        tenant_id=uuid4(),
        principal_id=uuid4(),
        outcome="insufficient_evidence",
        retrieved_chunk_ids=(),
        cited_chunk_ids=(),
        rejected_citations=0,
        prompt_version=None,
        model_id=None,
        latency_ms=3,
        input_tokens=None,
        output_tokens=None,
    )

    async def body(connection: AsyncConnection) -> tuple[Any, ...]:
        await insert_query_log(connection, entry)
        result = await connection.execute(
            text("SELECT retrieved_chunk_ids, prompt_version, input_tokens FROM query_log")
        )
        return tuple(result.one())

    assert run_in_rolled_back_transaction(db_settings_for(), body) == ([], None, None)


@pytest.mark.parametrize("outcome", sorted(OUTCOMES - {"answered"}))
def test_every_outcome_of_the_code_is_accepted(
    db_settings_for: Callable[..., Settings], outcome: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        await insert_raw(connection, row(outcome=outcome, cited_chunk_ids=[]))

    run_in_rolled_back_transaction(db_settings_for(), body)


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"outcome": "maybe", "cited_chunk_ids": []}, "ck_query_log_outcome_known"),
        ({"cited_chunk_ids": []}, "ck_query_log_citations_only_in_answers"),
        ({"outcome": "refused"}, "ck_query_log_citations_only_in_answers"),
        ({"cited_chunk_ids": [uuid4()]}, "ck_query_log_cited_were_retrieved"),
        ({"rejected_citations": -1}, "ck_query_log_counts_not_negative"),
        ({"latency_ms": -1}, "ck_query_log_counts_not_negative"),
        ({"prompt_version": None}, "ck_query_log_prompt_and_model_together"),
        # Not an answer, so only the pairing rule applies (an answer also needs its model).
        (
            {
                "outcome": "refused",
                "cited_chunk_ids": [],
                "model_id": None,
                "input_tokens": None,
                "output_tokens": None,
            },
            "ck_query_log_prompt_and_model_together",
        ),
        ({"prompt_version": ""}, "ck_query_log_names_not_empty"),
        ({"model_id": ""}, "ck_query_log_names_not_empty"),
        ({"output_tokens": None}, "ck_query_log_tokens_from_a_reply"),
        (
            {"outcome": "refused", "cited_chunk_ids": [], "prompt_version": None, "model_id": None},
            "ck_query_log_tokens_from_a_reply",
        ),
        ({"input_tokens": -1}, "ck_query_log_tokens_from_a_reply"),
        ({"output_tokens": -1}, "ck_query_log_tokens_from_a_reply"),
        (
            {"prompt_version": None, "model_id": None, "input_tokens": None, "output_tokens": None},
            "ck_query_log_answer_has_a_model",
        ),
    ],
)
def test_a_row_that_cannot_happen_is_refused(
    db_settings_for: Callable[..., Settings], overrides: dict[str, Any], constraint: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        with pytest.raises(IntegrityError) as caught:
            await insert_raw(connection, row(**overrides))
        assert_refused(caught.value, CHECK_VIOLATION, constraint)

    run_in_rolled_back_transaction(db_settings_for(), body)


TWO_D = [[uuid4()], [uuid4()]]


@pytest.mark.parametrize(
    "overrides",
    [
        {"outcome": "refused", "retrieved_chunk_ids": TWO_D, "cited_chunk_ids": []},
        {"outcome": "refused", "retrieved_chunk_ids": [None], "cited_chunk_ids": []},
        # An answer whose citations are the retrieved ids, nested: `<@` ignores dimensions, so
        # only the flatness rule refuses it.
        {"retrieved_chunk_ids": [ids[0] for ids in TWO_D], "cited_chunk_ids": TWO_D},
        # A NULL among the citations needs no case here: `<@` never counts a NULL as
        # contained, so `ck_query_log_cited_were_retrieved` refuses it first.
    ],
    ids=["retrieved-2d", "retrieved-null", "cited-2d"],
)
def test_id_arrays_are_flat_and_without_nulls(
    db_settings_for: Callable[..., Settings], overrides: dict[str, Any]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        with pytest.raises(IntegrityError) as caught:
            await insert_raw(connection, row(**overrides))
        assert_refused(caught.value, CHECK_VIOLATION, "ck_query_log_id_arrays_flat_no_nulls")

    run_in_rolled_back_transaction(db_settings_for(), body)


@pytest.mark.parametrize(
    "column",
    [
        "tenant_id",
        "principal_id",
        "outcome",
        "retrieved_chunk_ids",
        "cited_chunk_ids",
        "rejected_citations",
        "latency_ms",
    ],
)
def test_a_row_without_a_required_value_is_refused(
    db_settings_for: Callable[..., Settings], column: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        with pytest.raises(IntegrityError) as caught:
            await insert_raw(connection, row(**{column: None}))
        assert getattr(caught.value.orig, "sqlstate", None) == NOT_NULL_VIOLATION
        assert server_field(caught.value, "column_name") == column

    run_in_rolled_back_transaction(db_settings_for(), body)
