"""Writing chunks and their vectors. Reading vectors is `data/retrieval.py`'s alone."""

from collections.abc import Sequence
from typing import Final
from uuid import UUID, uuid4

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.data.vectors import vector_parameter
from knowledge_api.domain.chunking import Chunk

_INSERT_CHUNK: Final = text(
    "INSERT INTO chunks (id, tenant_id, document_id, document_version, ordinal, heading_path, "
    "char_start, char_end, text) VALUES (:id, :tenant_id, :document_id, :document_version, "
    ":ordinal, :heading_path, :char_start, :char_end, :text)"
)
_INSERT_EMBEDDING: Final = text(
    "INSERT INTO chunk_embeddings (chunk_id, embedding_model_id, embedding) "
    f"VALUES (:chunk_id, :model_id, {vector_parameter('embedding')})"
)


async def insert_chunks(
    connection: AsyncConnection,
    *,
    tenant_id: UUID,
    document_id: UUID,
    document_version: int,
    chunks: Sequence[Chunk],
    model_id: str,
    vectors: Sequence[str],
) -> None:
    """Store `chunks` and one vector each (`vector_literal` text, in the same order).

    The ids are made here, so the vectors can name their chunk without reading anything back.
    One step in the caller's transaction, with the document.
    """
    if len(vectors) != len(chunks):
        raise ValueError("one vector per chunk")
    if not chunks:
        return
    ids = [uuid4() for _ in chunks]
    await connection.execute(
        _INSERT_CHUNK,
        [
            {
                "id": chunk_id,
                "tenant_id": tenant_id,
                "document_id": document_id,
                "document_version": document_version,
                "ordinal": chunk.ordinal,
                "heading_path": list(chunk.heading_path),
                "char_start": chunk.char_start,
                "char_end": chunk.char_end,
                "text": chunk.text,
            }
            for chunk_id, chunk in zip(ids, chunks, strict=True)
        ],
    )
    await connection.execute(
        _INSERT_EMBEDDING,
        [
            {"chunk_id": chunk_id, "model_id": model_id, "embedding": vector}
            for chunk_id, vector in zip(ids, vectors, strict=True)
        ],
    )
