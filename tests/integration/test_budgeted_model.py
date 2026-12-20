"""The budget around answer calls, end to end against PostgreSQL (PLAN P6 criterion 3, ADR 0005).

Every test starts from an empty, freshly migrated database and commits. The inner models are
fakes: no provider is called.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.budgets import BudgetRow, reserve_budget, settle_budget, upsert_limit
from knowledge_api.domain.cost import TokenPrices, worst_case_micro_usd
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)
from knowledge_api.providers.retrying import RetryingAnswerModel
from knowledge_api.services import budget as budget_module
from knowledge_api.services.budget import BudgetedAnswerModel, BudgetExceededError
from tests.integration.test_budgets import PERIOD, amounts, new_tenant, run_fresh, stored

PRICES = TokenPrices(input_micro_usd=4, output_micro_usd=20)
MAX_TOKENS = 2000
NOW = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)
CANARY = "CANARY-budgeted-question-91c2"
REQUEST = AnswerRequest(
    question=CANARY, sources=(SourceChunk(id="S1", text="Backups run nightly at two."),)
)
WORST_CASE = worst_case_micro_usd(
    PRICES, REQUEST.question, [(s.id, s.text) for s in REQUEST.sources], MAX_TOKENS
)
USAGE = Usage(input_tokens=1000, output_tokens=100)
USAGE_COST = 1000 * 4 + 100 * 20
PRINCIPAL_ID = UUID("00000000-0000-4000-8000-00000000a11c")


def reply(usage: Usage = USAGE) -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=usage,
        output=ModelOutput(status="insufficient_evidence", answer="", citations=()),
    )


def budgeted(inner: Any, engine: AsyncEngine, tenant_id: UUID) -> BudgetedAnswerModel:
    return BudgetedAnswerModel(
        inner,
        engine,
        tenant_id=tenant_id,
        principal_id=PRINCIPAL_ID,
        prices=PRICES,
        max_tokens=MAX_TOKENS,
        clock=lambda: NOW,
    )


async def tenant_with_budget(engine: AsyncEngine, limit: int | None) -> UUID:
    """A tenant, with this month's row at `limit`, or no row at all for None."""
    async with engine.begin() as connection:
        tenant_id = await new_tenant(connection)
        if limit is not None:
            await upsert_limit(connection, tenant_id, PERIOD, limit, release=False)
    return tenant_id


async def row_of(engine: AsyncEngine, tenant_id: UUID) -> BudgetRow:
    async with engine.connect() as connection:
        return await stored(connection, tenant_id)


async def ledger(engine: AsyncEngine) -> list[tuple[Any, ...]]:
    async with engine.connect() as connection:
        result = await connection.execute(
            text(
                "SELECT tenant_id, period_start, kind, model_id, input_tokens, output_tokens, "
                "cost_micro_usd FROM usage_ledger ORDER BY created_at, id"
            )
        )
        return [tuple(row) for row in result]


async def settled(engine: AsyncEngine, tenant_id: UUID, timeout_s: float = 5.0) -> BudgetRow:
    """The row once every settlement still running has finished and nothing is reserved.

    Waiting for the tasks too keeps a settlement from outliving the engine, which the test's
    runner disposes of right after the body returns.
    """
    pending = set(budget_module._SETTLING)
    if pending:
        await asyncio.wait(pending, timeout=timeout_s)
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while True:
        row = await row_of(engine, tenant_id)
        if row.reserved_micro_usd == 0:
            return row
        if loop.time() > deadline:
            raise AssertionError(f"still reserved after {timeout_s} s: {amounts(row)}")
        await asyncio.sleep(0.02)


def run(
    db_settings_for: Callable[..., Settings], body: Callable[[AsyncEngine], Awaitable[Any]]
) -> Any:
    return run_fresh(db_settings_for(), body)


# --- before the call ----------------------------------------------------------------------------


@pytest.mark.parametrize("limit", [None, 0, WORST_CASE - 1], ids=["no-row", "zero", "too-small"])
def test_without_room_for_the_worst_case_the_model_is_never_called(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture, limit: int | None
) -> None:
    async def body(engine: AsyncEngine) -> tuple[int, list[Any], UUID]:
        tenant_id = await tenant_with_budget(engine, limit)
        inner = FakeAnswerModel([])
        with pytest.raises(BudgetExceededError):
            await budgeted(inner, engine, tenant_id).answer(REQUEST)
        return inner.calls, await ledger(engine), tenant_id

    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        calls, rows, tenant_id = run(db_settings_for, body)

    assert (calls, rows) == (0, [])
    assert f"does not allow it (tenant={tenant_id} period=" in caplog.text
    assert CANARY not in caplog.text


def test_an_exhausted_budget_refuses_the_next_call(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[int, tuple[int, int, int]]:
        # Room for one worst case; after it, what was spent leaves no room for another.
        tenant_id = await tenant_with_budget(engine, WORST_CASE + USAGE_COST - 1)
        inner = FakeAnswerModel([reply()])
        model = budgeted(inner, engine, tenant_id)
        await model.answer(REQUEST)
        with pytest.raises(BudgetExceededError):
            await model.answer(REQUEST)
        return inner.calls, amounts(await row_of(engine, tenant_id))

    calls, row = run(db_settings_for, body)

    assert calls == 1
    assert row == (WORST_CASE + USAGE_COST - 1, 0, USAGE_COST)


# --- after the call -----------------------------------------------------------------------------


def test_a_reply_is_charged_its_usage_exactly_and_releases_its_reservation(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any], UUID, Any]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        await budgeted(FakeAnswerModel([reply()]), engine, tenant_id).answer(REQUEST)
        async with engine.connect() as connection:
            principals = (
                (await connection.execute(text("SELECT principal_id FROM usage_ledger")))
                .scalars()
                .all()
            )
        return amounts(await row_of(engine, tenant_id)), await ledger(engine), tenant_id, principals

    row, rows, tenant_id, principals = run(db_settings_for, body)

    assert row == (1_000_000, 0, USAGE_COST)
    assert rows == [(tenant_id, PERIOD, "answer", "fake-answer-model-v1", 1000, 100, USAGE_COST)]
    # The ledger names who asked; with no foreign keys, nothing else would catch a wrong id.
    assert principals == [PRINCIPAL_ID]


@pytest.mark.parametrize(
    ("fault", "charged", "tokens"),
    [
        (ProviderTimeoutError(), "worst", None),
        (ProviderReplyError(), "worst", None),
        (ProviderRejectedError(), "nothing", None),
        (ProviderUnavailableError(), "nothing", None),
        (ProviderUnavailableError(maybe_billed=True), "worst", None),
        (ModelOutputError(usage=USAGE), "usage", (1000, 100)),
    ],
    ids=["timeout", "unreadable", "rejected", "status-503", "lost-connection", "bad-output"],
)
def test_a_failed_attempt_is_charged_by_what_may_have_been_billed(
    db_settings_for: Callable[..., Settings],
    fault: ProviderError,
    charged: str,
    tokens: tuple[int, int] | None,
) -> None:
    expected = {"worst": WORST_CASE, "nothing": 0, "usage": USAGE_COST}[charged]

    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        with pytest.raises(type(fault)):
            await budgeted(FakeAnswerModel([fault]), engine, tenant_id).answer(REQUEST)
        return amounts(await row_of(engine, tenant_id)), await ledger(engine)

    row, rows = run(db_settings_for, body)

    assert row == (1_000_000, 0, expected)
    assert len(rows) == 1
    assert rows[0][4:] == (*(tokens or (None, None)), expected)


def test_an_unexpected_exception_from_the_model_is_charged_its_worst_case(
    db_settings_for: Callable[..., Settings],
) -> None:
    # A bug in an adapter: nothing says what the attempt cost, so it may have been billed.
    class Broken:
        model_id = "fake-broken-model-v1"

        async def answer(self, request: AnswerRequest) -> ModelReply:
            raise RuntimeError("bug")

    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        with pytest.raises(RuntimeError):
            await budgeted(Broken(), engine, tenant_id).answer(REQUEST)
        return amounts(await row_of(engine, tenant_id)), await ledger(engine)

    row, rows = run(db_settings_for, body)

    assert row == (1_000_000, 0, WORST_CASE)
    assert [(r[4], r[5], r[6]) for r in rows] == [(None, None, WORST_CASE)]


def test_each_retried_attempt_reserves_and_is_charged_on_its_own(
    db_settings_for: Callable[..., Settings],
) -> None:
    # retry ∘ budget ∘ model (ADR 0005): a 503 status (nothing billed), a lost connection (its
    # worst case), then a reply.
    async def body(engine: AsyncEngine) -> tuple[int, tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        inner = FakeAnswerModel(
            [ProviderUnavailableError(), ProviderUnavailableError(maybe_billed=True), reply()]
        )

        async def no_wait(seconds: float) -> None:
            return None

        model = RetryingAnswerModel(
            budgeted(inner, engine, tenant_id),
            max_attempts=3,
            deadline_s=10.0,
            attempt_timeout_s=1.0,
            sleep=no_wait,
        )
        await model.answer(REQUEST)
        return inner.calls, amounts(await row_of(engine, tenant_id)), await ledger(engine)

    calls, row, rows = run(db_settings_for, body)

    assert calls == 3
    assert row == (1_000_000, 0, WORST_CASE + USAGE_COST)
    assert [r[6] for r in rows] == [0, WORST_CASE, USAGE_COST]


def test_a_retry_the_budget_refuses_ends_the_call_as_refused_not_unavailable(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Decided 2026-12-20 (a): what stopped the call is the budget, so the caller gets 429, not
    # the first attempt's 503; retrying will not help until the budget changes.
    async def body(engine: AsyncEngine) -> tuple[int, tuple[int, int, int], list[Any]]:
        # Room for one worst case: the lost connection is charged it, the retry finds no room.
        tenant_id = await tenant_with_budget(engine, 2 * WORST_CASE - 1)
        inner = FakeAnswerModel([ProviderUnavailableError(maybe_billed=True), reply()])

        async def no_wait(seconds: float) -> None:
            return None

        model = RetryingAnswerModel(
            budgeted(inner, engine, tenant_id),
            max_attempts=3,
            deadline_s=10.0,
            attempt_timeout_s=1.0,
            sleep=no_wait,
        )
        with pytest.raises(BudgetExceededError):
            await model.answer(REQUEST)
        return inner.calls, amounts(await row_of(engine, tenant_id)), await ledger(engine)

    calls, row, rows = run(db_settings_for, body)

    assert calls == 1
    assert row == (2 * WORST_CASE - 1, 0, WORST_CASE)
    assert [r[6] for r in rows] == [WORST_CASE]


def test_the_deadline_cutting_an_attempt_charges_its_worst_case(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The deadline also covers the reserve: 1 s leaves a slow CI room to reserve, and the test
    # checks that the attempt had started, so a deadline that cut the reserve fails it.
    async def body(engine: AsyncEngine) -> tuple[bool, tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        entered = asyncio.Event()

        class Slow:
            model_id = "fake-slow-model-v1"

            async def answer(self, request: AnswerRequest) -> ModelReply:
                entered.set()
                await asyncio.sleep(30)
                raise AssertionError("not reached")

        model = RetryingAnswerModel(
            budgeted(Slow(), engine, tenant_id),
            max_attempts=3,
            deadline_s=1.0,
            attempt_timeout_s=1.0,
        )
        with pytest.raises(ProviderTimeoutError):
            await model.answer(REQUEST)
        return (
            entered.is_set(),
            amounts(await settled(engine, tenant_id)),
            await ledger(engine),
        )

    started, row, rows = run(db_settings_for, body)

    assert started

    assert row == (1_000_000, 0, WORST_CASE)
    assert [(r[4], r[5], r[6]) for r in rows] == [(None, None, WORST_CASE)]


def test_a_call_cancelled_mid_attempt_is_still_settled(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The client went away: the request's task is cancelled while the model works.
    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        entered = asyncio.Event()

        class Hanging:
            model_id = "fake-hanging-model-v1"

            async def answer(self, request: AnswerRequest) -> ModelReply:
                entered.set()
                await asyncio.Event().wait()
                raise AssertionError("not reached")

        task = asyncio.create_task(budgeted(Hanging(), engine, tenant_id).answer(REQUEST))
        await asyncio.wait_for(entered.wait(), 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        return amounts(await settled(engine, tenant_id)), await ledger(engine)

    row, rows = run(db_settings_for, body)

    assert row == (1_000_000, 0, WORST_CASE)
    assert [(r[4], r[5], r[6]) for r in rows] == [(None, None, WORST_CASE)]


def test_a_second_cancellation_while_settling_does_not_stop_the_settlement(
    db_settings_for: Callable[..., Settings],
) -> None:
    # One cancellation is spent at the model's await, so the settlement then runs uncancelled.
    # A second one (the deadline, then the client going away; or anyio re-cancelling every
    # await in a cancelled scope) lands on the settlement itself: only the shield keeps it.
    real_settle = settle_budget

    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        entered, settling, gate = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def held_settle(*args: Any) -> bool:
            settling.set()
            await gate.wait()
            return await real_settle(*args)

        class Hanging:
            model_id = "fake-hanging-model-v1"

            async def answer(self, request: AnswerRequest) -> ModelReply:
                entered.set()
                await asyncio.Event().wait()
                raise AssertionError("not reached")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(budget_module, "settle_budget", held_settle)
            task = asyncio.create_task(budgeted(Hanging(), engine, tenant_id).answer(REQUEST))
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.wait_for(settling.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            gate.set()
            row = await settled(engine, tenant_id)
        return amounts(row), await ledger(engine)

    row, rows = run(db_settings_for, body)

    assert row == (1_000_000, 0, WORST_CASE)
    assert [(r[4], r[5], r[6]) for r in rows] == [(None, None, WORST_CASE)]


# --- when the budget's own writes fail ----------------------------------------------------------


def test_a_reserve_that_fails_goes_up_is_logged_and_the_model_is_never_called(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # Never fail open: no reservation, no call.
    async def failing(*args: object) -> bool:
        raise OperationalError("UPDATE …", {}, ConnectionResetError(CANARY))

    async def body(engine: AsyncEngine) -> tuple[int, list[Any], UUID]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        inner = FakeAnswerModel([reply()])
        with pytest.raises(OperationalError):
            await budgeted(inner, engine, tenant_id).answer(REQUEST)
        return inner.calls, await ledger(engine), tenant_id

    with (
        pytest.MonkeyPatch.context() as patch,
        caplog.at_level(logging.WARNING, logger=budget_module.logger.name),
    ):
        patch.setattr(budget_module, "reserve_budget", failing)
        calls, rows, tenant_id = run(db_settings_for, body)

    assert (calls, rows) == (0, [])
    assert (
        "reserving for an answer call did not complete (sqlalchemy.exc.OperationalError); "
        f"a reservation may be held (tenant={tenant_id} period={PERIOD.isoformat()} "
        f"amount_micro_usd={WORST_CASE})"
    ) in caplog.text
    assert CANARY not in caplog.text


def test_a_reserve_cut_by_a_cancellation_is_logged_and_the_model_is_never_called(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # The cancellation may land while the commit is on its way: the server may have applied it,
    # so the operator is told a reservation may be held (fail closed).
    real_reserve = reserve_budget

    async def body(engine: AsyncEngine) -> int:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        reserving = asyncio.Event()

        async def hanging_reserve(*args: Any) -> bool:
            allowed = await real_reserve(*args)
            reserving.set()
            await asyncio.Event().wait()
            return allowed

        inner = FakeAnswerModel([reply()])
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(budget_module, "reserve_budget", hanging_reserve)
            task = asyncio.create_task(budgeted(inner, engine, tenant_id).answer(REQUEST))
            await asyncio.wait_for(reserving.wait(), 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        return inner.calls

    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        calls = run(db_settings_for, body)

    assert calls == 0
    assert "reserving for an answer call did not complete (asyncio.exceptions.CancelledError)" in (
        caplog.text
    )


@pytest.mark.parametrize(
    "fault",
    [
        OperationalError("UPDATE …", {}, ConnectionResetError(CANARY)),
        ConnectionResetError(CANARY),
        ValueError(CANARY),
    ],
    ids=["database", "connection", "bug"],
)
def test_a_failed_settlement_keeps_the_answer_and_holds_the_reservation(
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
    fault: Exception,
) -> None:
    # Decided 2026-12-20: the paid answer is returned; the budget over-counts (fail closed).
    async def failing(*args: object) -> bool:
        raise fault

    async def body(
        engine: AsyncEngine,
    ) -> tuple[ModelReply, tuple[int, int, int], list[Any], UUID]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        result = await budgeted(FakeAnswerModel([reply()]), engine, tenant_id).answer(REQUEST)
        return result, amounts(await row_of(engine, tenant_id)), await ledger(engine), tenant_id

    with (
        pytest.MonkeyPatch.context() as patch,
        caplog.at_level(logging.WARNING, logger=budget_module.logger.name),
    ):
        patch.setattr(budget_module, "settle_budget", failing)
        result, row, rows, tenant_id = run(db_settings_for, body)

    assert result == reply()
    assert row == (1_000_000, WORST_CASE, 0)
    assert rows == []
    assert f"its reservation stays held (tenant={tenant_id} period=" in caplog.text
    assert type(fault).__name__ in caplog.text
    assert CANARY not in caplog.text


def test_a_ledger_row_that_cannot_be_written_leaves_spent_unchanged(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # `spent` and the ledger row are one transaction: never one without the other.
    async def failing(*args: object) -> None:
        raise OperationalError("INSERT …", {}, ConnectionResetError(CANARY))

    async def body(engine: AsyncEngine) -> tuple[ModelReply, tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        result = await budgeted(FakeAnswerModel([reply()]), engine, tenant_id).answer(REQUEST)
        return result, amounts(await row_of(engine, tenant_id)), await ledger(engine)

    with (
        pytest.MonkeyPatch.context() as patch,
        caplog.at_level(logging.WARNING, logger=budget_module.logger.name),
    ):
        patch.setattr(budget_module, "insert_usage", failing)
        result, row, rows = run(db_settings_for, body)

    assert result == reply()
    assert row == (1_000_000, WORST_CASE, 0)
    assert rows == []
    assert "settling an answer call failed (sqlalchemy.exc.OperationalError)" in caplog.text


def test_a_budget_row_deleted_while_the_call_ran_keeps_the_answer(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # Settling finds no row (`BudgetRowMissingError`): logged, and the answer still returned.
    async def body(engine: AsyncEngine) -> tuple[ModelReply, list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)

        class Deleting:
            model_id = "fake-answer-model-v1"

            async def answer(self, request: AnswerRequest) -> ModelReply:
                async with engine.begin() as connection:
                    await connection.execute(
                        text("DELETE FROM tenant_budgets WHERE tenant_id = :t"), {"t": tenant_id}
                    )
                return reply()

        result = await budgeted(Deleting(), engine, tenant_id).answer(REQUEST)
        return result, await ledger(engine)

    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        result, rows = run(db_settings_for, body)

    assert result == reply()
    assert rows == []
    assert "settling an answer call failed (knowledge_api.data.budgets.BudgetRowMissingError)" in (
        caplog.text
    )


def test_a_reservation_released_while_the_call_ran_is_clamped_and_the_cost_recorded(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    # `make budget RELEASE=1` while a call runs (decided 2026-12-20: clamp, warn, record).
    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], int, UUID]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)

        class Releasing:
            model_id = "fake-answer-model-v1"

            async def answer(self, request: AnswerRequest) -> ModelReply:
                async with engine.begin() as connection:
                    await upsert_limit(connection, tenant_id, PERIOD, 1_000_000, release=True)
                return reply()

        await budgeted(Releasing(), engine, tenant_id).answer(REQUEST)
        return amounts(await row_of(engine, tenant_id)), len(await ledger(engine)), tenant_id

    with caplog.at_level(logging.WARNING, logger=budget_module.logger.name):
        row, rows, tenant_id = run(db_settings_for, body)

    assert row == (1_000_000, 0, USAGE_COST)
    assert rows == 1
    assert "reservation was already released" in caplog.text
    assert (
        f"(tenant={tenant_id} period={PERIOD.isoformat()} amount_micro_usd={WORST_CASE})"
        in caplog.text
    )


# --- many callers -------------------------------------------------------------------------------


def test_twenty_concurrent_calls_never_hold_more_than_the_limit(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Every call that reserved waits inside the model until all 20 have reserved or been
    # refused, so nothing is settled in between: exactly as many as fit are let through.
    limit = 7 * WORST_CASE + WORST_CASE // 2
    settings = db_settings_for(db_pool_timeout_s=30.0)

    async def body(engine: AsyncEngine) -> tuple[int, int, tuple[int, int, int], int]:
        tenant_id = await tenant_with_budget(engine, limit)
        release = asyncio.Event()

        class Waiting:
            model_id = "fake-answer-model-v1"
            entered = 0

            async def answer(self, request: AnswerRequest) -> ModelReply:
                Waiting.entered += 1
                await release.wait()
                return reply()

        tasks = [
            asyncio.create_task(budgeted(Waiting(), engine, tenant_id).answer(REQUEST))
            for _ in range(20)
        ]
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 10
        while Waiting.entered + sum(task.done() for task in tasks) < 20:
            assert loop.time() < deadline, "the calls did not all reserve or get refused"
            await asyncio.sleep(0.02)
        held = await row_of(engine, tenant_id)
        # Exactly as many worst cases as fit are held, and nothing is spent yet.
        assert amounts(held) == (limit, 7 * WORST_CASE, 0)
        release.set()
        outcomes = await asyncio.gather(*tasks, return_exceptions=True)
        refused = sum(isinstance(outcome, BudgetExceededError) for outcome in outcomes)
        return (
            Waiting.entered,
            refused,
            amounts(await row_of(engine, tenant_id)),
            len(await ledger(engine)),
        )

    entered, refused, row, rows = run_fresh(settings, body)

    assert (entered, refused) == (7, 13)
    assert row == (limit, 0, 7 * USAGE_COST)
    assert rows == 7


def test_one_tenants_calls_never_touch_another_tenants_budget(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
        alpha = await tenant_with_budget(engine, 1_000_000)
        beta = await tenant_with_budget(engine, 0)
        with pytest.raises(BudgetExceededError):
            await budgeted(FakeAnswerModel([]), engine, beta).answer(REQUEST)
        await budgeted(FakeAnswerModel([reply()]), engine, alpha).answer(REQUEST)
        return amounts(await row_of(engine, alpha)), amounts(await row_of(engine, beta))

    alpha, beta = run(db_settings_for, body)

    assert alpha == (1_000_000, 0, USAGE_COST)
    assert beta == (0, 0, 0)


def test_a_call_reserved_in_one_month_is_settled_in_that_month(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The clock passes midnight at the end of the month while the model works.
    times = iter([datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC), NOW])
    november = date(2026, 11, 1)

    async def body(engine: AsyncEngine) -> tuple[tuple[int, int, int], list[Any]]:
        tenant_id = await tenant_with_budget(engine, 1_000_000)
        async with engine.begin() as connection:
            await upsert_limit(connection, tenant_id, november, 1_000_000, release=False)
        model = BudgetedAnswerModel(
            FakeAnswerModel([reply()]),
            engine,
            tenant_id=tenant_id,
            principal_id=uuid4(),
            prices=PRICES,
            max_tokens=MAX_TOKENS,
            clock=lambda: next(times),
        )
        await model.answer(REQUEST)
        async with engine.connect() as connection:
            row = await connection.execute(
                text(
                    "SELECT limit_micro_usd, reserved_micro_usd, spent_micro_usd "
                    "FROM tenant_budgets WHERE period_start = :november"
                ),
                {"november": november},
            )
            return tuple(row.one()), await ledger(engine)

    november_row, rows = run(db_settings_for, body)

    assert november_row == (1_000_000, 0, USAGE_COST)
    assert [r[1] for r in rows] == [november]
