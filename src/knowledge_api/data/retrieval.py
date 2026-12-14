"""The only query that searches chunks and the only reader of their vectors.

Who may read what is decided inside the statement: the rows are filtered before they are ordered
and limited, so a forbidden chunk is neither returned nor takes the place of a readable one.

There is one statement and two ways to read its result: `retrieve_visible_chunks` (references,
for `/search`, which never returns text) and `retrieve_visible_passages` (the same chunks with
their text, for building an answer's prompt). Both go through `_nearest`, so they cannot apply
different rules.
"""

from collections.abc import Sequence
from typing import Final
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.data.vectors import vector_literal, vector_parameter
from knowledge_api.data.visibility import GROUP_IDS, READABLE, caller_parameters
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.retrieval import RetrievedChunk, RetrievedPassage

_DISTANCE: Final = f"e.embedding <=> {vector_parameter('query')}"
# `<=>` is cosine distance: 0 for the same direction, 2 for opposite. It is an error between
# vectors of different sizes, and one such row would fail every search that reaches it, so rows of
# another size than the query's are filtered out with the rest. The distance is computed only for
# the rows that are left. The chunk's id breaks ties, so equal scores come in the same order on
# every call.
_SELECT_NEAREST: Final = text(
    "SELECT c.id, c.document_id, c.document_version, d.title, c.heading_path, c.char_start, "
    f"c.char_end, c.text, 1 - ({_DISTANCE}) AS score "
    "FROM chunk_embeddings e "
    "JOIN chunks c ON c.id = e.chunk_id "
    "JOIN documents d ON d.tenant_id = c.tenant_id AND d.id = c.document_id "
    "WHERE e.embedding_model_id = :model_id AND vector_dims(e.embedding) = :dimension "
    f"AND {READABLE} "
    f"ORDER BY {_DISTANCE}, c.id LIMIT :k"
).bindparams(GROUP_IDS)


async def retrieve_visible_chunks(
    connection: AsyncConnection,
    principal: Principal,
    query_vector: Sequence[float],
    model_id: str,
    k: int,
) -> list[RetrievedChunk]:
    """The `k` chunks nearest to `query_vector` among those the caller may read, nearest first.

    Fewer if the caller may read fewer. Only vectors of `model_id` with as many dimensions as
    `query_vector` are compared: a query of the wrong size finds nothing, so the caller of this
    function checks its size against the embedder's.
    """
    passages = await _nearest(connection, principal, query_vector, model_id, k)
    return [passage.chunk for passage in passages]


async def retrieve_visible_passages(
    connection: AsyncConnection,
    principal: Principal,
    query_vector: Sequence[float],
    model_id: str,
    k: int,
) -> list[RetrievedPassage]:
    """The same chunks as `retrieve_visible_chunks`, each with its text."""
    return await _nearest(connection, principal, query_vector, model_id, k)


async def _nearest(
    connection: AsyncConnection,
    principal: Principal,
    query_vector: Sequence[float],
    model_id: str,
    k: int,
) -> list[RetrievedPassage]:
    if k < 1:
        raise ValueError("k must be at least 1")
    query = vector_literal(query_vector)
    if not principal.group_ids:
        # In no group, so nothing is readable: answered without a query.
        return []
    result = await connection.execute(
        _SELECT_NEAREST,
        {
            **caller_parameters(principal),
            "query": query,
            "dimension": len(query_vector),
            "model_id": model_id,
            "k": k,
        },
    )
    return [
        RetrievedPassage(
            chunk=RetrievedChunk(
                chunk_id=UUID(str(row.id)),
                document_id=UUID(str(row.document_id)),
                document_version=row.document_version,
                title=row.title,
                heading_path=tuple(row.heading_path),
                char_start=row.char_start,
                char_end=row.char_end,
                score=row.score,
            ),
            text=row.text,
        )
        for row in result
    ]
