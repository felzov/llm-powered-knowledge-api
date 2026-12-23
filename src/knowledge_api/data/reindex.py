"""The re-index's statements: chunks without a vector for a model, their new vectors, and how
many are still without one.

These read every tenant's chunks, which nothing the app serves may do (PLAN P7-D5). They read a
chunk's id and text and nothing else, and are reachable only from `scripts/reindex.py`, through
`services/reindex.py`: `tests/unit/test_vector_access.py` pins both.
"""

from collections.abc import Sequence
from typing import Final
from uuid import UUID

from sqlalchemy import bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncConnection

# Sorts before every id `uuid4` makes, so a first batch starts after it.
START: Final = UUID(int=0)

_MISSING: Final = (
    "NOT EXISTS (SELECT 1 FROM chunk_embeddings e "
    "WHERE e.chunk_id = c.id AND e.embedding_model_id = :model_id)"
)

# Keyset paging by chunk id: each batch starts after the last id of the one before, so a run
# reads each chunk at most once and ends, even while chunks it skipped are still there. A chunk
# uploaded during a run with an id below the cursor waits for the next run.
_SELECT_MISSING: Final = text(
    f"SELECT c.id, c.text FROM chunks c WHERE c.id > :after AND {_MISSING} "
    "ORDER BY c.id LIMIT :limit"
)

# Only chunks that still exist get a vector, and the re-index never waits for the app: a chunk a
# delete or an update is removing at this moment is locked by it, so `SKIP LOCKED` leaves it out
# (if that delete rolls back, the next run embeds it). Waiting instead could deadlock with the
# delete, which removes a document's chunks in another order, and end the user's request.
# `ON CONFLICT` leaves a vector another run stored meanwhile; `ORDER BY` has two runs store in
# the same order: one may wait for the other, but never each for the other (a deadlock).
_INSERT_MISSING: Final = text(
    "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
    "SELECT c.id, :model_id, CAST(v.embedding AS vector) "
    "FROM unnest(:chunk_ids, CAST(:embeddings AS text[])) AS v(chunk_id, embedding) "
    "JOIN chunks c ON c.id = v.chunk_id "
    "ORDER BY c.id "
    "FOR KEY SHARE OF c SKIP LOCKED "
    "ON CONFLICT (chunk_id, embedding_model_id) DO NOTHING"
).bindparams(bindparam("chunk_ids", type_=ARRAY(PG_UUID(as_uuid=True))))

_COUNT_MISSING: Final = text(f"SELECT count(*) FROM chunks c WHERE {_MISSING}")


async def select_chunks_missing_model(
    connection: AsyncConnection, *, model_id: str, after: UUID, limit: int
) -> list[tuple[UUID, str]]:
    """Up to `limit` chunks of any tenant without a vector for `model_id`, by id after `after`."""
    rows = await connection.execute(
        _SELECT_MISSING, {"model_id": model_id, "after": after, "limit": limit}
    )
    return [(row[0], row[1]) for row in rows]


async def insert_missing_vectors(
    connection: AsyncConnection,
    *,
    model_id: str,
    chunk_ids: Sequence[UUID],
    vectors: Sequence[str],
) -> int:
    """Store one vector (`vector_literal` text) per chunk id; returns how many were stored."""
    if len(vectors) != len(chunk_ids):
        raise ValueError("one vector per chunk")
    if not chunk_ids:
        return 0
    result = await connection.execute(
        _INSERT_MISSING,
        {"model_id": model_id, "chunk_ids": list(chunk_ids), "embeddings": list(vectors)},
    )
    return int(result.rowcount)


async def count_chunks_missing_model(connection: AsyncConnection, *, model_id: str) -> int:
    """How many chunks, of every tenant, have no vector for `model_id`."""
    return int((await connection.execute(_COUNT_MISSING, {"model_id": model_id})).scalar_one())
