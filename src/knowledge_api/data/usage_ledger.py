"""`usage_ledger`: one row per attempt of a paid call, and a tenant's total for a period.

The caller owns the transaction."""

from dataclasses import dataclass
from datetime import date
from typing import Final
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.cost import UsageEntry

_INSERT: Final = text(
    "INSERT INTO usage_ledger (tenant_id, principal_id, period_start, kind, model_id, "
    "input_tokens, output_tokens, cost_micro_usd) VALUES (:tenant_id, :principal_id, "
    ":period_start, :kind, :model_id, :input_tokens, :output_tokens, :cost_micro_usd)"
)
_SELECT_TOTAL: Final = text(
    "SELECT count(*) AS attempts, coalesce(sum(cost_micro_usd), 0) AS cost_micro_usd "
    "FROM usage_ledger WHERE tenant_id = :tenant_id AND period_start = :period_start"
)


@dataclass(frozen=True, slots=True)
class UsageTotal:
    attempts: int
    cost_micro_usd: int


async def insert_usage(connection: AsyncConnection, entry: UsageEntry) -> None:
    await connection.execute(
        _INSERT,
        {
            "tenant_id": entry.tenant_id,
            "principal_id": entry.principal_id,
            "period_start": entry.period_start,
            "kind": entry.kind,
            "model_id": entry.model_id,
            "input_tokens": entry.input_tokens,
            "output_tokens": entry.output_tokens,
            "cost_micro_usd": entry.cost_micro_usd,
        },
    )


async def select_usage_total(
    connection: AsyncConnection, tenant_id: UUID, period_start: date
) -> UsageTotal:
    row = (
        await connection.execute(
            _SELECT_TOTAL, {"tenant_id": tenant_id, "period_start": period_start}
        )
    ).one()
    return UsageTotal(attempts=row.attempts, cost_micro_usd=int(row.cost_micro_usd))
