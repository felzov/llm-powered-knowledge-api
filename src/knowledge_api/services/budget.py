"""A tenant's budget around every attempt of an answer call (ADR 0005, rules 3 and 4).

`BudgetedAnswerModel` wraps an `AnswerModel` for one principal. Each call:

1. reserves its worst case (`domain/cost.py`) on the tenant's row for the current month, in its
   own transaction; no row, or no room, raises `BudgetExceededError` and the inner model is
   never called (429 `budget_exceeded`);
2. calls the inner model;
3. settles in its own transaction, whatever happened: the reservation is released, what the
   attempt cost is added to `spent`, and one `usage_ledger` row is written.

What an attempt costs:

- a reply, or a reply outside the schema (`ModelOutputError`): its reported usage at list price;
- a refused request (`ProviderRejectedError`): nothing;
- unavailable (`ProviderUnavailableError`): nothing for a status the provider answered with,
  the worst case when the connection failed or was lost (`maybe_billed`: it may have reached
  the provider);
- anything else (a timeout, an unreadable reply, a cancellation, a bug): the worst case, since
  the attempt may have been billed and its usage is unknown.

Settling runs in a task shielded from cancellation, so a client that goes away or a deadline
that cuts the attempt still settles it (decided 2026-12-18, criterion 3). If settling fails,
it is logged (type and SQLSTATE) and the call's result stands: the reservation stays held and
the budget over-counts until the month ends or `make budget RELEASE=1` (fail closed, decided
2026-12-20).

A reserve that does not complete (a database error, or a cancellation while it waits for the
commit) goes up as it is and is logged: the server may have committed it, so a reservation may
be held that nothing will settle (fail closed, recovered the same way).

Compose it inside the retry wrapper (`RetryingAnswerModel(BudgetedAnswerModel(adapter))`), so
each attempt reserves and settles on its own. Reserving and settling then run inside the
wrapper's per-attempt time: give it the adapter's timeout plus `DB_TIME_MARGIN_S`, or a reply
that arrives just before the adapter's limit is lost to the deadline while it is settled. At
shutdown, `drain_settlements` waits for settlements that outlived their cancelled call.

The log lines name the tenant, the period and the amount (ids and numbers only), so an
operator knows where `RELEASE=1` is needed.
"""

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime
from typing import Final
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.budgets import reserve_budget, settle_budget
from knowledge_api.data.errors import describe_error
from knowledge_api.data.usage_ledger import insert_usage
from knowledge_api.domain.cost import (
    ANSWER,
    Reservation,
    TokenPrices,
    UsageEntry,
    period_start,
    worst_case_micro_usd,
)
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderRejectedError,
    ProviderUnavailableError,
)
from knowledge_api.providers.protocols import AnswerModel, AnswerRequest, ModelReply, Usage

logger = logging.getLogger(__name__)

# Added to the adapter's per-attempt timeout for the reserve and the settlement around each
# attempt (decided 2026-12-20). An assumption: both take milliseconds; a database slower than
# this can still turn a reply that came at the adapter's limit into a 504 (it is still charged).
DB_TIME_MARGIN_S: Final = 5.0
# How long shutdown waits for settlements still running (decided 2026-12-20). An assumption.
DRAIN_TIMEOUT_S: Final = 10.0

# Settlements still running after the call that started them was cancelled. The event loop keeps
# only weak references to tasks: without this one a pending settlement could be collected.
_SETTLING: Final[set[asyncio.Task[None]]] = set()


class BudgetExceededError(Exception):
    """The tenant has no budget for this month, or not enough left for this attempt's worst
    case. The model was not called. Carries no amounts."""

    def __init__(self) -> None:
        super().__init__("the tenant's budget does not allow this call")


class BudgetedAnswerModel:
    """`AnswerModel` that reserves before and settles after every call, for one principal."""

    def __init__(
        self,
        inner: AnswerModel,
        engine: AsyncEngine,
        *,
        tenant_id: UUID,
        principal_id: UUID,
        prices: TokenPrices,
        max_tokens: int,
        clock: Callable[[], datetime],
    ) -> None:
        self._inner = inner
        self._engine = engine
        self._tenant_id = tenant_id
        self._principal_id = principal_id
        self._prices = prices
        self._max_tokens = max_tokens
        self._clock = clock

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    async def answer(self, request: AnswerRequest) -> ModelReply:
        estimate = worst_case_micro_usd(
            self._prices,
            request.question,
            [(source.id, source.text) for source in request.sources],
            self._max_tokens,
        )
        reservation = Reservation(self._tenant_id, period_start(self._clock()), estimate)
        try:
            async with self._engine.begin() as connection:
                allowed = await reserve_budget(connection, reservation)
        except (Exception, asyncio.CancelledError) as error:
            logger.error(
                "reserving for an answer call did not complete (%s); a reservation may be held "
                "(%s)",
                describe_error(error),
                _where(reservation),
            )
            raise
        if not allowed:
            logger.warning(
                "answer call refused: the tenant's budget does not allow it (%s)",
                _where(reservation),
            )
            raise BudgetExceededError

        # Until something else is known, the attempt may have been billed in full.
        usage: Usage | None = None
        cost = estimate
        try:
            reply = await self._inner.answer(request)
            usage, cost = reply.usage, self._cost(reply.usage)
            return reply
        except ModelOutputError as error:
            usage, cost = error.usage, self._cost(error.usage)
            raise
        except ProviderRejectedError:
            cost = 0
            raise
        except ProviderUnavailableError as error:
            cost = estimate if error.maybe_billed else 0
            raise
        finally:
            await self._settle_shielded(reservation, usage, cost)

    def _cost(self, usage: Usage) -> int:
        return self._prices.cost(usage.input_tokens, usage.output_tokens)

    async def _settle_shielded(
        self, reservation: Reservation, usage: Usage | None, cost: int
    ) -> None:
        settling = asyncio.ensure_future(self._settle(reservation, usage, cost))
        _SETTLING.add(settling)
        settling.add_done_callback(_SETTLING.discard)
        # A cancellation while waiting cancels this wait, not the settlement, which finishes on
        # its own; the cancellation then goes up as usual.
        await asyncio.shield(settling)

    async def _settle(self, reservation: Reservation, usage: Usage | None, cost: int) -> None:
        try:
            entry = UsageEntry(
                tenant_id=self._tenant_id,
                principal_id=self._principal_id,
                # The reservation's period, not the clock's: a call that crosses midnight at the
                # end of a month is settled where it was reserved.
                period_start=reservation.period_start,
                kind=ANSWER,
                model_id=self._inner.model_id,
                input_tokens=usage.input_tokens if usage else None,
                output_tokens=usage.output_tokens if usage else None,
                cost_micro_usd=cost,
            )
            # One transaction: `spent` and the ledger row are written together or not at all.
            async with self._engine.begin() as connection:
                clamped = await settle_budget(connection, reservation, cost)
                await insert_usage(connection, entry)
        except asyncio.CancelledError:
            # Only the end of the event loop cancels a settlement (its waiters are shielded from
            # it): a shutdown that did not wait long enough, or did not wait at all. Named here,
            # because only the settlement knows its tenant; then cancelled as asked.
            logger.error(
                "settling an answer call was cancelled; its reservation stays held (%s)",
                _where(reservation),
            )
            raise
        except Exception as error:
            # Any failure, a database one or a bug: the call's own result stands (decided
            # 2026-12-20). The reservation stays held, so the budget over-counts until the month
            # ends or `make budget RELEASE=1`. Never the message: asyncpg's names the row's
            # values.
            logger.error(
                "settling an answer call failed (%s); its reservation stays held (%s)",
                describe_error(error),
                _where(reservation),
            )
            return
        if clamped:
            logger.warning(
                "settled an answer call whose reservation was already released (RELEASE=1 while "
                "it ran?); reserved was set to 0, the cost was recorded (%s)",
                _where(reservation),
            )


def _where(reservation: Reservation) -> str:
    """Ids, the period and the amount: what an operator needs, and nothing a request carried."""
    return (
        f"tenant={reservation.tenant_id} period={reservation.period_start.isoformat()} "
        f"amount_micro_usd={reservation.amount_micro_usd}"
    )


async def drain_settlements(timeout_s: float = DRAIN_TIMEOUT_S) -> int:
    """Wait for settlements still running, up to `timeout_s`; return how many did not finish.

    Called at shutdown before the engine is disposed: a settlement cut by the event loop's end
    would leave its reservation held without a log line. Those still running after the wait
    are logged here; their reservations stay held (`make budget … RELEASE=1`).
    """
    pending = set(_SETTLING)
    if not pending:
        return 0
    _done, unfinished = await asyncio.wait(pending, timeout=timeout_s)
    if unfinished:
        logger.error(
            "%d answer call settlement(s) did not finish before shutdown; their reservations "
            "stay held: each is named as it is cancelled; release them with "
            "`make budget TENANT=… RELEASE=1` while the API is stopped",
            len(unfinished),
        )
    return len(unfinished)
