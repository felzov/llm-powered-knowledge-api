"""Shutdown waits for settlements that outlived their call (PLAN P6 S5, decided 2026-12-20)."""

import asyncio
import logging
from collections.abc import Coroutine
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest

from knowledge_api.domain.cost import Reservation, TokenPrices
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.services import budget
from knowledge_api.services.budget import BudgetedAnswerModel


async def track(coroutine: Coroutine[Any, Any, Any]) -> asyncio.Task[Any]:
    task = asyncio.ensure_future(coroutine)
    budget._SETTLING.add(task)
    task.add_done_callback(budget._SETTLING.discard)
    return task


def test_nothing_pending_returns_at_once() -> None:
    assert asyncio.run(budget.drain_settlements(timeout_s=0.01)) == 0


def test_a_settlement_that_finishes_in_time_is_waited_for() -> None:
    finished: list[bool] = []

    async def settle() -> None:
        await asyncio.sleep(0.05)
        finished.append(True)

    async def scenario() -> int:
        await track(settle())
        return await budget.drain_settlements(timeout_s=2)

    assert asyncio.run(scenario()) == 0
    assert finished == [True]


def test_a_settlement_still_running_after_the_wait_is_counted_and_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> int:
        task = await track(asyncio.Event().wait())
        try:
            return await budget.drain_settlements(timeout_s=0.05)
        finally:
            task.cancel()

    with caplog.at_level(logging.ERROR, logger=budget.logger.name):
        unfinished = asyncio.run(scenario())

    assert unfinished == 1
    assert "1 answer call settlement(s) did not finish before shutdown" in caplog.text


class HangingEngine:
    """An engine whose transaction never starts: the settlement waits for ever."""

    def begin(self) -> Any:
        class Transaction:
            async def __aenter__(self) -> None:
                await asyncio.Event().wait()

            async def __aexit__(self, *exc: object) -> None:
                return None

        return Transaction()


def test_a_settlement_cancelled_after_the_drain_names_its_tenant(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The drain gives up and logs a count; the event loop's end then cancels what is left. Only
    # the settlement knows its tenant, period and amount, so it logs them as it is cut.
    tenant_id = UUID("00000000-0000-4000-8000-0000000000aa")
    model = BudgetedAnswerModel(
        FakeAnswerModel([]),
        HangingEngine(),  # type: ignore[arg-type]
        tenant_id=tenant_id,
        principal_id=uuid4(),
        prices=TokenPrices(input_micro_usd=4, output_micro_usd=20),
        max_tokens=2000,
        clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
    )
    reservation = Reservation(tenant_id, date(2026, 12, 1), 777)

    async def scenario() -> int:
        waiting = asyncio.ensure_future(model._settle_shielded(reservation, None, 777))
        await asyncio.sleep(0.01)
        unfinished = await budget.drain_settlements(timeout_s=0.01)
        leftovers = set(budget._SETTLING)
        for task in leftovers:
            task.cancel()
        await asyncio.gather(*leftovers, return_exceptions=True)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return unfinished

    with caplog.at_level(logging.ERROR, logger=budget.logger.name):
        unfinished = asyncio.run(scenario())

    assert unfinished == 1
    assert "make budget TENANT=… RELEASE=1" in caplog.text
    assert (
        "settling an answer call was cancelled; its reservation stays held "
        f"(tenant={tenant_id} period=2026-12-01 amount_micro_usd=777)"
    ) in caplog.text


def test_every_pending_settlement_is_waited_for_not_only_the_first() -> None:
    finished: list[str] = []

    async def settle(name: str, seconds: float) -> None:
        await asyncio.sleep(seconds)
        finished.append(name)

    async def scenario() -> int:
        await track(settle("fast", 0.01))
        await track(settle("slow", 0.1))
        return await budget.drain_settlements(timeout_s=2)

    assert asyncio.run(scenario()) == 0
    assert sorted(finished) == ["fast", "slow"]


def test_only_the_settlements_still_running_are_counted() -> None:
    async def scenario() -> int:
        await track(asyncio.sleep(0.01))
        hanging = await track(asyncio.Event().wait())
        try:
            return await budget.drain_settlements(timeout_s=0.2)
        finally:
            hanging.cancel()

    assert asyncio.run(scenario()) == 1
