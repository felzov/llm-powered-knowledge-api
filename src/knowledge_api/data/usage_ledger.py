"""Writing one `usage_ledger` row per attempt of a paid call. The caller owns the transaction."""

from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.cost import UsageEntry

_INSERT: Final = text(
    "INSERT INTO usage_ledger (tenant_id, principal_id, period_start, kind, model_id, "
    "input_tokens, output_tokens, cost_micro_usd) VALUES (:tenant_id, :principal_id, "
    ":period_start, :kind, :model_id, :input_tokens, :output_tokens, :cost_micro_usd)"
)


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
