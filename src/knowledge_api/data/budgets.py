"""A tenant's budget for one period: reserve before a paid call, settle after it (ADR 0005).

Each function is one statement on one `tenant_budgets` row. The caller owns the transaction
(services commit, data does not).

Why a reservation cannot pass the limit under concurrency: the reservation is one conditional
`UPDATE`. Two requests that reserve on the same row at once do not both read the old amounts:
the second waits for the first's row lock, and when the first commits, PostgreSQL evaluates the
second's `WHERE` again on the row as the first left it (READ COMMITTED). So the check and the
increment act as one step, without an explicit lock or a read before the write.
"""

from dataclasses import dataclass
from datetime import date
from typing import Any, Final
from uuid import UUID

from sqlalchemy import Row, text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.cost import Reservation

_RESERVE: Final = text(
    "UPDATE tenant_budgets SET reserved_micro_usd = reserved_micro_usd + :amount "
    "WHERE tenant_id = :tenant_id AND period_start = :period_start "
    "AND spent_micro_usd + reserved_micro_usd + :amount <= limit_micro_usd "
    "RETURNING 1"
)
# No condition on the limit: the call has happened, and what it cost is spent even if that
# passes the limit (a reply can cost more than its estimate).
_SETTLE: Final = text(
    "UPDATE tenant_budgets SET reserved_micro_usd = reserved_micro_usd - :reserved, "
    "spent_micro_usd = spent_micro_usd + :spent "
    "WHERE tenant_id = :tenant_id AND period_start = :period_start "
    "RETURNING 1"
)
_COLUMNS: Final = "tenant_id, period_start, limit_micro_usd, reserved_micro_usd, spent_micro_usd"
# Setting a limit keeps what was spent; `release` also drops every reservation (see below).
_UPSERT_LIMIT: Final = text(
    "INSERT INTO tenant_budgets (tenant_id, period_start, limit_micro_usd) "
    "VALUES (:tenant_id, :period_start, :limit) "
    "ON CONFLICT (tenant_id, period_start) DO UPDATE "
    "SET limit_micro_usd = EXCLUDED.limit_micro_usd, "
    "reserved_micro_usd = CASE WHEN :release THEN 0 "
    "ELSE tenant_budgets.reserved_micro_usd END "
    f"RETURNING {_COLUMNS}"
)
_SELECT: Final = text(
    f"SELECT {_COLUMNS} FROM tenant_budgets "
    "WHERE tenant_id = :tenant_id AND period_start = :period_start"
)


class BudgetRowMissingError(LookupError):
    """A reservation was settled against a row that no longer exists. Carries no amounts."""

    def __init__(self) -> None:
        super().__init__("the budget row of a reservation is gone; the settlement was not stored")


@dataclass(frozen=True, slots=True)
class BudgetRow:
    tenant_id: UUID
    period_start: date
    limit_micro_usd: int
    reserved_micro_usd: int
    spent_micro_usd: int


def _row(row: Row[Any]) -> BudgetRow:
    # asyncpg returns its own UUID type; a plain `uuid.UUID` compares like the ids the code holds.
    return BudgetRow(
        tenant_id=UUID(str(row.tenant_id)),
        period_start=row.period_start,
        limit_micro_usd=row.limit_micro_usd,
        reserved_micro_usd=row.reserved_micro_usd,
        spent_micro_usd=row.spent_micro_usd,
    )


async def reserve_budget(connection: AsyncConnection, reservation: Reservation) -> bool:
    """Hold `reservation` against its tenant's row; False if there is no row or no room."""
    result = await connection.execute(
        _RESERVE,
        {
            "tenant_id": reservation.tenant_id,
            "period_start": reservation.period_start,
            "amount": reservation.amount_micro_usd,
        },
    )
    return result.one_or_none() is not None


async def settle_budget(
    connection: AsyncConnection, reservation: Reservation, cost_micro_usd: int
) -> None:
    """Release `reservation` and add `cost_micro_usd` to what its period has spent.

    Raises `BudgetRowMissingError` if the row is gone (deleted with its tenant). A reservation
    larger than what is reserved (released by `make budget RELEASE=1` while the call ran) is
    refused by the table's CHECK: an `IntegrityError`, not a negative amount.
    """
    if cost_micro_usd < 0:
        raise ValueError("a cost cannot be negative")
    result = await connection.execute(
        _SETTLE,
        {
            "tenant_id": reservation.tenant_id,
            "period_start": reservation.period_start,
            "reserved": reservation.amount_micro_usd,
            "spent": cost_micro_usd,
        },
    )
    if result.one_or_none() is None:
        raise BudgetRowMissingError


async def upsert_limit(
    connection: AsyncConnection,
    tenant_id: UUID,
    period_start: date,
    limit_micro_usd: int,
    *,
    release: bool,
) -> BudgetRow:
    """Set the period's limit, creating the row if needed; spent is kept.

    `release` sets reserved to 0: for a reservation left by a process that died between reserving
    and settling. Only safe while no call is in flight, since a call that settles after it would
    release an amount that is no longer reserved.
    """
    result = await connection.execute(
        _UPSERT_LIMIT,
        {
            "tenant_id": tenant_id,
            "period_start": period_start,
            "limit": limit_micro_usd,
            "release": release,
        },
    )
    return _row(result.one())


async def select_budget(
    connection: AsyncConnection, tenant_id: UUID, period_start: date
) -> BudgetRow | None:
    row = (
        await connection.execute(_SELECT, {"tenant_id": tenant_id, "period_start": period_start})
    ).one_or_none()
    return None if row is None else _row(row)
