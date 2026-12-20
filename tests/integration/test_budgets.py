"""Tenant budgets and the usage ledger against a real PostgreSQL (migration 0004, ADR 0005).

The reservation is one conditional UPDATE: these tests hold it to never passing the limit, also
under 20 concurrent reservations and when a second reservation waits for the first's row lock.
Tests that commit start from an empty, freshly migrated database.
"""

import asyncio
from collections.abc import Awaitable, Callable
from datetime import date
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.budgets import (
    BudgetRow,
    BudgetRowMissingError,
    reserve_budget,
    select_budget,
    settle_budget,
    upsert_limit,
)
from knowledge_api.data.engine import make_engine
from knowledge_api.data.usage_ledger import insert_usage
from knowledge_api.domain.cost import MAX_MICRO_USD, Reservation, UsageEntry
from tests.integration.conftest import run_with_engine
from tests.integration.test_schema import (
    CHECK_VIOLATION,
    FOREIGN_KEY_VIOLATION,
    assert_refused,
    run_in_rolled_back_transaction,
)
from tests.migration_helpers import migrate

PERIOD = date(2026, 12, 1)

BUDGET_COLUMNS = {
    "tenant_id": ("uuid", "NO"),
    "period_start": ("date", "NO"),
    "limit_micro_usd": ("bigint", "NO"),
    "reserved_micro_usd": ("bigint", "NO"),
    "spent_micro_usd": ("bigint", "NO"),
}
# A new column fails this test, so one that could hold text cannot be added by accident.
LEDGER_COLUMNS = {
    "id": ("uuid", "NO"),
    "tenant_id": ("uuid", "NO"),
    "principal_id": ("uuid", "NO"),
    "period_start": ("date", "NO"),
    "kind": ("text", "NO"),
    "model_id": ("text", "NO"),
    "input_tokens": ("integer", "YES"),
    "output_tokens": ("integer", "YES"),
    "cost_micro_usd": ("bigint", "NO"),
    "created_at": ("timestamp with time zone", "NO"),
}


async def new_tenant(connection: AsyncConnection, slug: str | None = None) -> UUID:
    result = await connection.execute(
        text("INSERT INTO tenants (slug) VALUES (:slug) RETURNING id"),
        {"slug": slug or f"t-{uuid4().hex[:12]}"},
    )
    return UUID(str(result.scalar_one()))


async def budget(connection: AsyncConnection, tenant_id: UUID, limit: int) -> None:
    await upsert_limit(connection, tenant_id, PERIOD, limit, release=False)


async def stored(connection: AsyncConnection, tenant_id: UUID) -> BudgetRow:
    row = await select_budget(connection, tenant_id, PERIOD)
    assert row is not None
    return row


def amounts(row: BudgetRow) -> tuple[int, int, int]:
    return row.limit_micro_usd, row.reserved_micro_usd, row.spent_micro_usd


def run_fresh[T](settings: Settings, body: Callable[[AsyncEngine], Awaitable[T]]) -> T:
    """Run `body` on an empty database at head; it may commit."""

    async def scenario(engine: AsyncEngine) -> T:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        return await body(engine)

    return run_with_engine(settings, scenario)


async def table_names(engine: AsyncEngine) -> set[str]:
    async with engine.connect() as connection:
        result = await connection.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = current_schema() "
                "AND table_name IN ('tenant_budgets', 'usage_ledger')"
            )
        )
        return {str(name) for name in result.scalars()}


async def log_outcome(connection: AsyncConnection, outcome: str) -> None:
    await connection.execute(
        text(
            "INSERT INTO query_log (tenant_id, principal_id, outcome, retrieved_chunk_ids, "
            "cited_chunk_ids, rejected_citations, latency_ms) VALUES (:t, :p, :outcome, "
            "'{}', '{}', 0, 1)"
        ),
        {"t": uuid4(), "p": uuid4(), "outcome": outcome},
    )


# --- migration ---------------------------------------------------------------------------------


def test_the_migration_adds_the_tables_and_outcomes_and_removes_them_again(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def accepts(engine: AsyncEngine, outcome: str) -> bool:
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                await log_outcome(connection, outcome)
            except IntegrityError:
                return False
            finally:
                await transaction.rollback()
            return True

    async def state(engine: AsyncEngine) -> tuple[set[str], bool, bool]:
        return (
            await table_names(engine),
            await accepts(engine, "provider_error"),
            await accepts(engine, "budget_exceeded"),
        )

    async def body(engine: AsyncEngine) -> list[tuple[set[str], bool, bool]]:
        states = [await state(engine)]
        await migrate(engine, "down", "0003")
        states.append(await state(engine))
        await migrate(engine, "up", "head")
        states.append(await state(engine))
        return states

    both = {"tenant_budgets", "usage_ledger"}
    assert run_fresh(db_settings_for(), body) == [
        (both, True, True),
        (set(), False, False),
        (both, True, True),
    ]


def test_the_downgrade_keeps_log_rows_with_a_new_outcome_and_refuses_new_ones(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Decided 2026-12-20: the old check comes back NOT VALID, so a recorded 502 neither blocks
    # the downgrade nor is deleted by it; rows written afterwards are checked.
    async def body(engine: AsyncEngine) -> tuple[list[str], str | None, list[str]]:
        async with engine.begin() as connection:
            await log_outcome(connection, "provider_error")
        await migrate(engine, "down", "0003")
        async with engine.connect() as connection:
            kept = list((await connection.execute(text("SELECT outcome FROM query_log"))).scalars())
        async with engine.connect() as connection:
            transaction = await connection.begin()
            with pytest.raises(IntegrityError) as raised:
                await log_outcome(connection, "budget_exceeded")
            await transaction.rollback()
        await migrate(engine, "up", "head")
        async with engine.connect() as connection:
            validated = list(
                (
                    await connection.execute(
                        text(
                            "SELECT conname FROM pg_constraint "
                            "WHERE conname = 'ck_query_log_outcome_known' AND convalidated"
                        )
                    )
                ).scalars()
            )
        return kept, getattr(raised.value.orig, "sqlstate", None), validated

    kept, sqlstate, validated = run_fresh(db_settings_for(), body)

    assert kept == ["provider_error"]
    assert sqlstate == CHECK_VIOLATION
    assert validated == ["ck_query_log_outcome_known"]


@pytest.mark.parametrize(
    ("table", "columns"), [("tenant_budgets", BUDGET_COLUMNS), ("usage_ledger", LEDGER_COLUMNS)]
)
def test_the_columns_are_ids_amounts_and_names_only(
    db_settings_for: Callable[..., Settings], table: str, columns: dict[str, tuple[str, str]]
) -> None:
    async def body(connection: AsyncConnection) -> dict[str, tuple[str, str]]:
        result = await connection.execute(
            text(
                "SELECT column_name, data_type, is_nullable FROM information_schema.columns "
                "WHERE table_schema = current_schema() AND table_name = :table"
            ),
            {"table": table},
        )
        return {str(name): (str(kind), str(nullable)) for name, kind, nullable in result}

    assert run_in_rolled_back_transaction(db_settings_for(), body) == columns


# --- table rules -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("values", "sqlstate", "constraint"),
    [
        ({"limit_micro_usd": -1}, CHECK_VIOLATION, "ck_tenant_budgets_amounts_not_negative"),
        ({"reserved_micro_usd": -1}, CHECK_VIOLATION, "ck_tenant_budgets_amounts_not_negative"),
        ({"spent_micro_usd": -1}, CHECK_VIOLATION, "ck_tenant_budgets_amounts_not_negative"),
        (
            {"period_start": date(2026, 12, 2)},
            CHECK_VIOLATION,
            "ck_tenant_budgets_period_is_a_month",
        ),
        ({"tenant_id": None}, FOREIGN_KEY_VIOLATION, "fk_tenant_budgets_tenant"),
    ],
)
def test_a_budget_row_that_breaks_a_rule_is_refused(
    db_settings_for: Callable[..., Settings],
    values: dict[str, Any],
    sqlstate: str,
    constraint: str,
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant_id = await new_tenant(connection)
        row = {
            "tenant_id": tenant_id,
            "period_start": PERIOD,
            "limit_micro_usd": 10,
            "reserved_micro_usd": 0,
            "spent_micro_usd": 0,
            **values,
        }
        if row["tenant_id"] is None:
            row["tenant_id"] = uuid4()  # a tenant that does not exist
        with pytest.raises(IntegrityError) as raised:
            await connection.execute(
                text(
                    "INSERT INTO tenant_budgets (tenant_id, period_start, limit_micro_usd, "
                    "reserved_micro_usd, spent_micro_usd) VALUES (:tenant_id, :period_start, "
                    ":limit_micro_usd, :reserved_micro_usd, :spent_micro_usd)"
                ),
                row,
            )
        assert_refused(raised.value, sqlstate, constraint)

    run_in_rolled_back_transaction(db_settings_for(), body)


LEDGER_ROW: dict[str, Any] = {
    "period_start": PERIOD,
    "kind": "answer",
    "model_id": "fake-answer-model-v1",
    "input_tokens": 1000,
    "output_tokens": 100,
    "cost_micro_usd": 6000,
}


@pytest.mark.parametrize(
    ("values", "constraint"),
    [
        ({"kind": "embedding"}, "ck_usage_ledger_kind_known"),
        ({"model_id": ""}, "ck_usage_ledger_model_named"),
        ({"period_start": date(2026, 12, 31)}, "ck_usage_ledger_period_is_a_month"),
        ({"input_tokens": None}, "ck_usage_ledger_tokens_from_a_reply"),
        ({"output_tokens": -1}, "ck_usage_ledger_tokens_from_a_reply"),
        ({"cost_micro_usd": -1}, "ck_usage_ledger_cost_not_negative"),
    ],
)
def test_a_ledger_row_that_breaks_a_rule_is_refused(
    db_settings_for: Callable[..., Settings], values: dict[str, Any], constraint: str
) -> None:
    async def body(connection: AsyncConnection) -> None:
        row = {"tenant_id": uuid4(), "principal_id": uuid4(), **LEDGER_ROW, **values}
        with pytest.raises(IntegrityError) as raised:
            await connection.execute(
                text(
                    "INSERT INTO usage_ledger (tenant_id, principal_id, period_start, kind, "
                    "model_id, input_tokens, output_tokens, cost_micro_usd) VALUES (:tenant_id, "
                    ":principal_id, :period_start, :kind, :model_id, :input_tokens, "
                    ":output_tokens, :cost_micro_usd)"
                ),
                row,
            )
        assert_refused(raised.value, CHECK_VIOLATION, constraint)

    run_in_rolled_back_transaction(db_settings_for(), body)


def test_a_usage_entry_is_stored_as_given(db_settings_for: Callable[..., Settings]) -> None:
    timed_out = UsageEntry(
        tenant_id=uuid4(),
        principal_id=uuid4(),
        period_start=PERIOD,
        kind="answer",
        model_id="fake-answer-model-v1",
        input_tokens=None,
        output_tokens=None,
        cost_micro_usd=48_000,
    )

    async def body(connection: AsyncConnection) -> tuple[Any, ...]:
        await insert_usage(connection, timed_out)
        result = await connection.execute(
            text(
                "SELECT tenant_id, principal_id, period_start, kind, model_id, input_tokens, "
                "output_tokens, cost_micro_usd, created_at IS NOT NULL FROM usage_ledger"
            )
        )
        return tuple(result.one())

    assert run_in_rolled_back_transaction(db_settings_for(), body) == (
        timed_out.tenant_id,
        timed_out.principal_id,
        PERIOD,
        "answer",
        "fake-answer-model-v1",
        None,
        None,
        48_000,
        True,
    )


# --- reserve and settle ------------------------------------------------------------------------


def test_without_a_row_for_the_period_nothing_can_be_reserved(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[bool, bool]:
        tenant_id = await new_tenant(connection)
        no_row = await reserve_budget(connection, Reservation(tenant_id, PERIOD, 0))
        # Last month's row is not this month's budget.
        await upsert_limit(connection, tenant_id, date(2026, 11, 1), 1_000, release=False)
        other_month = await reserve_budget(connection, Reservation(tenant_id, PERIOD, 1))
        return no_row, other_month

    assert run_in_rolled_back_transaction(db_settings_for(), body) == (False, False)


def test_a_reservation_fits_up_to_the_limit_exactly_and_no_further(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[Any]:
        tenant_id = await new_tenant(connection)
        await budget(connection, tenant_id, 100)
        steps: list[Any] = [await reserve_budget(connection, Reservation(tenant_id, PERIOD, 60))]
        steps.append(await reserve_budget(connection, Reservation(tenant_id, PERIOD, 41)))
        steps.append(amounts(await stored(connection, tenant_id)))
        steps.append(await reserve_budget(connection, Reservation(tenant_id, PERIOD, 40)))
        steps.append(amounts(await stored(connection, tenant_id)))
        return steps

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [
        True,
        False,  # 60 + 41 > 100: refused, nothing changed
        (100, 60, 0),
        True,  # 60 + 40 == 100: allowed
        (100, 100, 0),
    ]


def test_spent_counts_against_the_limit_as_reserved_does(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[Any]:
        tenant_id = await new_tenant(connection)
        await budget(connection, tenant_id, 100)
        held = Reservation(tenant_id, PERIOD, 50)
        assert await reserve_budget(connection, held)
        await settle_budget(connection, held, 70)
        return [
            amounts(await stored(connection, tenant_id)),
            await reserve_budget(connection, Reservation(tenant_id, PERIOD, 31)),
            await reserve_budget(connection, Reservation(tenant_id, PERIOD, 30)),
        ]

    # The call cost more than its estimate: spent is what it cost, and only 30 is left.
    assert run_in_rolled_back_transaction(db_settings_for(), body) == [(100, 0, 70), False, True]


def test_settling_may_take_spent_past_the_limit(db_settings_for: Callable[..., Settings]) -> None:
    async def body(connection: AsyncConnection) -> list[Any]:
        tenant_id = await new_tenant(connection)
        await budget(connection, tenant_id, 100)
        held = Reservation(tenant_id, PERIOD, 100)
        assert await reserve_budget(connection, held)
        await settle_budget(connection, held, 130)
        return [
            amounts(await stored(connection, tenant_id)),
            await reserve_budget(connection, Reservation(tenant_id, PERIOD, 0)),
        ]

    # The call happened, so its cost is recorded; nothing more fits, not even a 0 estimate.
    assert run_in_rolled_back_transaction(db_settings_for(), body) == [(100, 0, 130), False]


def test_settling_a_reservation_whose_row_is_gone_raises(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant_id = await new_tenant(connection)
        with pytest.raises(BudgetRowMissingError):
            await settle_budget(connection, Reservation(tenant_id, PERIOD, 10), 10)

    run_in_rolled_back_transaction(db_settings_for(), body)


def test_settling_more_than_is_reserved_clamps_at_zero_and_still_records_the_cost(
    db_settings_for: Callable[..., Settings],
) -> None:
    # What `make budget RELEASE=1` while a call runs causes. Decided 2026-12-20 (P6 S4): the
    # release is clamped and reported, and the cost is recorded, rather than the settlement
    # refused by the CHECK and the spend lost.
    async def body(connection: AsyncConnection) -> list[Any]:
        tenant_id = await new_tenant(connection)
        await budget(connection, tenant_id, 100)
        assert await reserve_budget(connection, Reservation(tenant_id, PERIOD, 4))
        clamped = await settle_budget(connection, Reservation(tenant_id, PERIOD, 10), 7)
        exact = Reservation(tenant_id, PERIOD, 5)
        assert await reserve_budget(connection, exact)
        not_clamped = await settle_budget(connection, exact, 3)
        return [clamped, not_clamped, amounts(await stored(connection, tenant_id))]

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [True, False, (100, 0, 10)]


def test_reserving_near_the_largest_amount_is_no_room_not_an_overflow(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Decided 2026-12-20 (P6 S4, B): the sum is taken in `numeric`; in `bigint` it would fail
    # with SQLSTATE 22003 instead of answering "no room".
    async def body(connection: AsyncConnection) -> list[Any]:
        tenant_id = await new_tenant(connection)
        await budget(connection, tenant_id, MAX_MICRO_USD)
        full = await reserve_budget(connection, Reservation(tenant_id, PERIOD, MAX_MICRO_USD))
        more = await reserve_budget(connection, Reservation(tenant_id, PERIOD, MAX_MICRO_USD))
        return [full, more, amounts(await stored(connection, tenant_id))]

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [
        True,
        False,
        (MAX_MICRO_USD, MAX_MICRO_USD, 0),
    ]


def test_a_negative_cost_is_refused_before_the_database(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant_id = await new_tenant(connection)
        with pytest.raises(ValueError, match="negative"):
            await settle_budget(connection, Reservation(tenant_id, PERIOD, 0), -1)

    run_in_rolled_back_transaction(db_settings_for(), body)


def test_one_tenant_never_touches_another_tenants_budget(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[Any]:
        alpha = await new_tenant(connection)
        beta = await new_tenant(connection)
        await budget(connection, alpha, 100)
        await budget(connection, beta, 5)
        reserved = await reserve_budget(connection, Reservation(beta, PERIOD, 5))
        refused = await reserve_budget(connection, Reservation(beta, PERIOD, 1))
        await settle_budget(connection, Reservation(beta, PERIOD, 5), 5)
        return [
            reserved,
            refused,
            amounts(await stored(connection, alpha)),
            amounts(await stored(connection, beta)),
        ]

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [
        True,
        False,  # beta's limit, although alpha has room
        (100, 0, 0),
        (5, 0, 5),
    ]


def test_settling_touches_only_the_reservations_period(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[tuple[int, int, int]]:
        tenant_id = await new_tenant(connection)
        november = date(2026, 11, 1)
        await upsert_limit(connection, tenant_id, november, 100, release=False)
        held_november = Reservation(tenant_id, november, 30)
        assert await reserve_budget(connection, held_november)
        await budget(connection, tenant_id, 100)
        held = Reservation(tenant_id, PERIOD, 30)
        assert await reserve_budget(connection, held)
        await settle_budget(connection, held, 25)
        last_month = await select_budget(connection, tenant_id, november)
        assert last_month is not None
        return [amounts(last_month), amounts(await stored(connection, tenant_id))]

    # November keeps its own reservation; only December was settled.
    assert run_in_rolled_back_transaction(db_settings_for(), body) == [
        (100, 30, 0),
        (100, 0, 25),
    ]


# --- concurrency (committed) -------------------------------------------------------------------

# How a waiting reservation shows in `pg_stat_activity`: asyncpg sends the statement with `$1`.
_RESERVING = "UPDATE tenant_budgets SET reserved_micro_usd = reserved_micro_usd + %"


async def wait_for_lock_waiters(engine: AsyncEngine, count: int, timeout_s: float = 10.0) -> None:
    """Return once `count` reservations are waiting on a row lock; fail after `timeout_s`.

    Each poll is its own transaction: PostgreSQL keeps one snapshot of `pg_stat_activity` per
    transaction, so polling inside one would see the same answer every time.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    waiting = 0
    async with engine.connect() as connection:
        while loop.time() < deadline:
            waiting = (
                await connection.execute(
                    text(
                        "SELECT count(*) FROM pg_stat_activity "
                        "WHERE datname = current_database() AND wait_event_type = 'Lock' "
                        "AND query LIKE :reserving"
                    ),
                    {"reserving": _RESERVING},
                )
            ).scalar_one()
            await connection.rollback()
            if waiting >= count:
                return
            await asyncio.sleep(0.02)
    raise AssertionError(f"{waiting} of {count} reservations were waiting on the row lock")


async def lock_row(connection: AsyncConnection, tenant_id: UUID) -> None:
    await connection.execute(
        text("SELECT 1 FROM tenant_budgets WHERE tenant_id = :tenant_id FOR UPDATE"),
        {"tenant_id": tenant_id},
    )


def test_twenty_concurrent_reservations_never_pass_the_limit(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The row is locked first, and released only once 15 reservations (the whole pool,
    # SQLAlchemy's default 5 + 10) wait on it: they really contend, rather than run one after
    # another. A read-then-write reservation would not wait on the lock and fails the poll.
    estimate = 48_123
    limit = 7 * estimate + estimate // 2  # room for 7, not 8
    settings = db_settings_for(db_pool_timeout_s=30.0)

    async def body(engine: AsyncEngine) -> tuple[list[bool], BudgetRow]:
        async with engine.begin() as connection:
            tenant_id = await new_tenant(connection)
            await budget(connection, tenant_id, limit)

        async def one() -> bool:
            async with engine.begin() as connection:
                return await reserve_budget(connection, Reservation(tenant_id, PERIOD, estimate))

        # The lock holder and the observer use their own engine: the pool is for the 20.
        side = make_engine(settings)
        try:
            async with side.connect() as holder:
                await holder.begin()
                await lock_row(holder, tenant_id)
                tasks = [asyncio.create_task(one()) for _ in range(20)]
                try:
                    await wait_for_lock_waiters(side, 15)
                finally:
                    await holder.commit()
                results = await asyncio.gather(*tasks)
        finally:
            await side.dispose()
        async with engine.connect() as connection:
            return list(results), await stored(connection, tenant_id)

    results, row = run_fresh(settings, body)

    assert results.count(True) == 7
    assert amounts(row) == (limit, 7 * estimate, 0)


def test_a_reservation_waiting_on_the_row_sees_what_the_first_one_reserved(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The check-and-increment is one step: the second UPDATE waits for the first's row lock,
    # then evaluates its WHERE again on the committed row (READ COMMITTED), so it cannot pass on
    # the amounts it would have read before the first committed. The test commits the first
    # only once the second is seen waiting on the lock.
    async def body(engine: AsyncEngine) -> tuple[bool, bool, BudgetRow]:
        async with engine.begin() as connection:
            tenant_id = await new_tenant(connection)
            await budget(connection, tenant_id, 100)

        async with engine.connect() as first:
            transaction = await first.begin()
            first_ok = await reserve_budget(first, Reservation(tenant_id, PERIOD, 70))

            async def second() -> bool:
                async with engine.begin() as connection:
                    return await reserve_budget(connection, Reservation(tenant_id, PERIOD, 70))

            waiting = asyncio.create_task(second())
            try:
                await wait_for_lock_waiters(engine, 1)
            finally:
                await transaction.commit()
            second_ok = await waiting

        async with engine.connect() as connection:
            return first_ok, second_ok, await stored(connection, tenant_id)

    first_ok, second_ok, row = run_fresh(db_settings_for(), body)

    assert (first_ok, second_ok) == (True, False)
    assert amounts(row) == (100, 70, 0)


# --- setting a limit ---------------------------------------------------------------------------


def test_setting_a_limit_keeps_spent_and_release_clears_reserved(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> list[tuple[int, int, int]]:
        tenant_id = await new_tenant(connection)
        steps = [amounts(await upsert_limit(connection, tenant_id, PERIOD, 100, release=False))]
        held = Reservation(tenant_id, PERIOD, 30)
        assert await reserve_budget(connection, held)
        await settle_budget(connection, held, 20)
        assert await reserve_budget(connection, Reservation(tenant_id, PERIOD, 40))
        steps.append(amounts(await upsert_limit(connection, tenant_id, PERIOD, 500, release=False)))
        steps.append(amounts(await upsert_limit(connection, tenant_id, PERIOD, 50, release=True)))
        return steps

    assert run_in_rolled_back_transaction(db_settings_for(), body) == [
        (100, 0, 0),
        (500, 40, 20),  # a new limit; what is reserved and spent stays
        (50, 0, 20),  # released: the leaked reservation is gone, spent is not
    ]
