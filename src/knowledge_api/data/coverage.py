"""How many chunks have no vector for an embedding model: a count over every tenant, no text.

Apart from `data/reindex.py`, which reads chunk text, because the app counts too, at startup
(PLAN P7-D6): `tests/unit/test_vector_access.py` pins this module to counting.
"""

from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

# For a statement that calls chunks `c` and has a `model_id` parameter.
MISSING_MODEL: Final = (
    "NOT EXISTS (SELECT 1 FROM chunk_embeddings e "
    "WHERE e.chunk_id = c.id AND e.embedding_model_id = :model_id)"
)

_COUNT_MISSING: Final = text(f"SELECT count(*) FROM chunks c WHERE {MISSING_MODEL}")


async def count_chunks_missing_model(connection: AsyncConnection, *, model_id: str) -> int:
    """How many chunks, of every tenant, have no vector for `model_id`."""
    return int((await connection.execute(_COUNT_MISSING, {"model_id": model_id})).scalar_one())
