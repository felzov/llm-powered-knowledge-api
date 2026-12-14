"""Writing one `query_log` row. The caller owns the transaction (services commit, data does not)."""

from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.query_log import QueryLogEntry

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
