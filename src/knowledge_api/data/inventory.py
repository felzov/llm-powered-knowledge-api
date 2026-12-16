"""What the database holds, across every tenant: for the eval loader only (ADR 0004).

The eval corpus is loaded into its own database (`knowledge_api_eval`), and the loader must know
whether what is there is what the manifest lists, chunked and embedded as the current settings
would. That needs every document of every tenant, which no request may ever see, so these reads
are not used by the API: only `services/eval_load.py` imports this module, and nothing the app
serves imports that (`tests/unit/test_vector_access.py` pins both, and the columns read). They
return shapes, ids and slugs, never document or chunk text and never a vector: chunk boundaries
are compared by offset.
"""

from collections import defaultdict
from typing import Final
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.eval.loading import ChunkShape, StoredDocumentShape

_SELECT_DOCUMENTS: Final = text(
    """
    SELECT d.id,
           t.slug AS tenant,
           d.title,
           d.checksum_sha256,
           COALESCE(
               array_agg(g.slug ORDER BY g.slug) FILTER (WHERE g.slug IS NOT NULL),
               CAST(ARRAY[] AS text[])
           ) AS groups
    FROM documents AS d
    JOIN tenants AS t ON t.id = d.tenant_id
    LEFT JOIN document_groups AS dg ON dg.document_id = d.id
    LEFT JOIN groups AS g ON g.id = dg.group_id
    GROUP BY d.id, t.slug
    ORDER BY t.slug, d.title, d.id
    """
)
# One row per chunk, with the models it has a vector from.
_SELECT_CHUNKS: Final = text(
    """
    SELECT c.document_id,
           c.ordinal,
           c.char_start,
           c.char_end,
           c.heading_path,
           COALESCE(
               array_agg(e.embedding_model_id) FILTER (WHERE e.embedding_model_id IS NOT NULL),
               CAST(ARRAY[] AS text[])
           ) AS model_ids
    FROM chunks AS c
    LEFT JOIN chunk_embeddings AS e ON e.chunk_id = c.id
    GROUP BY c.id
    ORDER BY c.document_id, c.ordinal
    """
)


async def select_document_inventory(connection: AsyncConnection) -> list[StoredDocumentShape]:
    """Every stored document with its groups and chunk boundaries, ordered by tenant and title."""
    chunks: defaultdict[UUID, list[ChunkShape]] = defaultdict(list)
    for row in await connection.execute(_SELECT_CHUNKS):
        chunks[row.document_id].append(
            ChunkShape(
                ordinal=row.ordinal,
                char_start=row.char_start,
                char_end=row.char_end,
                heading_path=tuple(row.heading_path),
                model_ids=frozenset(row.model_ids),
            )
        )
    return [
        StoredDocumentShape(
            id=row.id,
            tenant=row.tenant,
            title=row.title,
            checksum_sha256=row.checksum_sha256,
            groups=tuple(row.groups),
            chunks=tuple(chunks[row.id]),
        )
        for row in await connection.execute(_SELECT_DOCUMENTS)
    ]
