"""Writing one `query_log` row, and reading a principal's newest one (for the eval harness).

The caller owns the transaction (services commit, data does not).
"""

from dataclasses import dataclass
from typing import Final
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.query_log import QueryLogEntry

_COLUMNS: Final = (
    "tenant_id, principal_id, outcome, retrieved_chunk_ids, cited_chunk_ids, rejected_citations, "
    "prompt_version, model_id, latency_ms, input_tokens, output_tokens"
)

_INSERT: Final = text(
    "INSERT INTO query_log (tenant_id, principal_id, outcome, retrieved_chunk_ids, "
    "cited_chunk_ids, rejected_citations, prompt_version, model_id, latency_ms, input_tokens, "
    "output_tokens) VALUES (:tenant_id, :principal_id, :outcome, "
    "CAST(:retrieved_chunk_ids AS uuid[]), CAST(:cited_chunk_ids AS uuid[]), "
    ":rejected_citations, :prompt_version, :model_id, :latency_ms, :input_tokens, :output_tokens)"
)


async def insert_query_log(connection: AsyncConnection, entry: QueryLogEntry) -> None:
    await connection.execute(
        _INSERT,
        {
            "tenant_id": entry.tenant_id,
            "principal_id": entry.principal_id,
            "outcome": entry.outcome,
            "retrieved_chunk_ids": list(entry.retrieved_chunk_ids),
            "cited_chunk_ids": list(entry.cited_chunk_ids),
            "rejected_citations": entry.rejected_citations,
            "prompt_version": entry.prompt_version,
            "model_id": entry.model_id,
            "latency_ms": entry.latency_ms,
            "input_tokens": entry.input_tokens,
            "output_tokens": entry.output_tokens,
        },
    )


# Newest first; the id breaks a tie between rows written in the same instant.
_SELECT_NEWEST: Final = text(
    f"SELECT id, {_COLUMNS} FROM query_log WHERE principal_id = :principal_id "
    "ORDER BY created_at DESC, id DESC LIMIT 1"
)


@dataclass(frozen=True, slots=True)
class LoggedAsk:
    id: UUID
    entry: QueryLogEntry


async def select_newest_query_log(
    connection: AsyncConnection, principal_id: UUID
) -> LoggedAsk | None:
    """The principal's newest row, or None if it has none. Ids, counts and codes only."""
    row = (
        (await connection.execute(_SELECT_NEWEST, {"principal_id": principal_id}))
        .mappings()
        .one_or_none()
    )
    if row is None:
        return None
    values = dict(row)
    row_id = values.pop("id")
    # asyncpg returns its own UUID type; plain `uuid.UUID`s compare and hash like the ids the
    # rest of the code holds.
    for key in ("tenant_id", "principal_id"):
        values[key] = UUID(str(values[key]))
    for key in ("retrieved_chunk_ids", "cited_chunk_ids"):
        values[key] = tuple(UUID(str(value)) for value in values[key])
    return LoggedAsk(id=UUID(str(row_id)), entry=QueryLogEntry(**values))
