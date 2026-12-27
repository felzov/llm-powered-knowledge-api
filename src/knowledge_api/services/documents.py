"""Document use cases. Each takes the caller, and opens and commits its own transaction."""

import asyncio
import logging
from collections.abc import Sequence
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.data.chunks import delete_document_chunks, insert_chunks
from knowledge_api.data.documents import (
    delete_readable_document,
    insert_document,
    select_own_group_ids,
    select_readable_document,
    select_readable_documents,
    select_shared_duplicate,
    update_readable_document,
)
from knowledge_api.data.vectors import vector_literal
from knowledge_api.domain.chunking import Chunk, chunk_document
from knowledge_api.domain.documents import (
    DocumentReplacement,
    DocumentSummary,
    NewDocument,
    StoredDocument,
    UpdatedDocument,
)
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers.errors import ProviderError, ProviderTimeoutError
from knowledge_api.providers.protocols import Embedder

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(
        self,
        engine: AsyncEngine,
        embedder: Embedder,
        *,
        chunk_max_chars: int,
        max_chunks_per_document: int,
    ) -> None:
        self._engine = engine
        self._embedder = embedder
        self._chunk_max_chars = chunk_max_chars
        self._max_chunks = max_chunks_per_document

    async def create(self, principal: Principal, document: NewDocument) -> StoredDocument:
        """Store `document` with its chunks and their vectors, unless it is already stored.

        Every named group must be one the caller is in: a caller can only share a document with
        their own groups, so they can always read what they uploaded.

        If a document with the same bytes is already readable by every named group, nothing
        is stored and that document is returned unchanged, with the title it has. So a 200
        never means less sharing than was asked for. The same bytes in a document that lacks
        one of the named groups do not count, whether the caller may read it or not: they are
        stored as a new document, so an upload never reveals that a hidden document exists.
        Two identical uploads at the same moment can both be stored: nothing here locks, and
        no constraint makes the bytes unique.

        The steps: the groups and the duplicate are checked first, so a request that cannot
        store anything costs no embedding; then the text is chunked and embedded, outside any
        transaction, so no connection is held while the embedder works; then one transaction
        checks both again (either may have changed meanwhile) and stores the document, its
        group links, its chunks and their vectors. A failure at any step stores nothing.
        """
        if not principal.group_ids or not document.group_slugs:
            # No group to share with, or none named: no query can make that valid. Without the
            # second check an empty list would pass the count comparison below (0 = 0).
            raise DomainError(ErrorCode.UNKNOWN_GROUP)
        async with self._engine.connect() as connection:
            # Read only; the transaction it opens is rolled back when the block ends.
            _, existing = await self._groups_and_duplicate(connection, principal, document)
        if existing is not None:
            return StoredDocument(id=existing, created=False)

        chunks = await self._chunk(document.content, document.media_type)
        vectors = await self._embed(chunks)

        async with self._engine.begin() as connection:
            group_ids, existing = await self._groups_and_duplicate(connection, principal, document)
            if existing is not None:
                return StoredDocument(id=existing, created=False)
            document_id, version = await insert_document(connection, principal, document, group_ids)
            await insert_chunks(
                connection,
                tenant_id=principal.tenant_id,
                document_id=document_id,
                document_version=version,
                chunks=chunks,
                model_id=self._embedder.model_id,
                vectors=vectors,
            )
            return StoredDocument(id=document_id, created=True)

    async def update(
        self, principal: Principal, document_id: UUID, replacement: DocumentReplacement
    ) -> UpdatedDocument:
        """Replace the document's text and title, if the caller may read it; else `not_found`.

        Whoever may read a document may update it, as with delete. The groups do not change.
        Every update is a new version, also with the same bytes: it is chunked and embedded with
        today's settings and the embedder in use, which is how a document is re-chunked.

        The steps are those of an upload: a read-only check first, so a request that cannot
        succeed costs no embedding; chunking and embedding outside any transaction; then one
        transaction updates the document (checked again, and locked), deletes its old chunks
        with their vectors of every model, and stores the new ones under the new version. A
        failure at any step changes nothing: the old version stays whole. Old chunk ids stop
        resolving, so a citation made before the update names a chunk that is gone.
        """
        if not principal.group_ids:
            raise DomainError(ErrorCode.NOT_FOUND)
        async with self._engine.connect() as connection:
            readable = await select_readable_document(connection, principal, document_id)
        if readable is None:
            raise DomainError(ErrorCode.NOT_FOUND)

        chunks = await self._chunk(replacement.content, replacement.media_type)
        vectors = await self._embed(chunks)

        async with self._engine.begin() as connection:
            version = await update_readable_document(
                connection, principal, document_id, replacement
            )
            if version is None:
                # Deleted, or no longer shared with the caller, while it was being embedded.
                # Raised inside the block, so the transaction is rolled back.
                raise DomainError(ErrorCode.NOT_FOUND)
            await delete_document_chunks(
                connection, tenant_id=principal.tenant_id, document_id=document_id
            )
            await insert_chunks(
                connection,
                tenant_id=principal.tenant_id,
                document_id=document_id,
                document_version=version,
                chunks=chunks,
                model_id=self._embedder.model_id,
                vectors=vectors,
            )
        return UpdatedDocument(
            id=document_id,
            version=version,
            checksum_sha256=replacement.checksum_sha256,
            byte_size=replacement.byte_size,
        )

    async def _chunk(self, content: str, media_type: str) -> list[Chunk]:
        """The text's chunks, within the cap; refused if there are none or too many."""
        # In a thread: a megabyte of headings takes a noticeable fraction of a second to split,
        # and on the event loop that would stall every other request meanwhile.
        chunks = await asyncio.to_thread(
            chunk_document, content, media_type, max_chars=self._chunk_max_chars
        )
        if not chunks:
            # Cannot happen for text the body rules accepted (it is not blank); kept so that a
            # document is never stored without anything to find it by.
            raise DomainError(ErrorCode.EMPTY_DOCUMENT)
        if len(chunks) > self._max_chunks:
            raise DomainError(ErrorCode.TOO_MANY_CHUNKS)
        return chunks

    async def _groups_and_duplicate(
        self, connection: AsyncConnection, principal: Principal, document: NewDocument
    ) -> tuple[list[UUID], UUID | None]:
        """The named groups as ids, and a document that already holds these bytes for them."""
        # Checked first: the same bytes sent with a bad group list are still a bad request.
        group_ids = await select_own_group_ids(connection, principal, document.group_slugs)
        if len(group_ids) != len(document.group_slugs):
            raise DomainError(ErrorCode.UNKNOWN_GROUP)
        existing = await select_shared_duplicate(
            connection, principal, document.checksum_sha256, group_ids
        )
        return group_ids, existing

    async def _embed(self, chunks: Sequence[Chunk]) -> list[str]:
        """One vector per chunk, as `vector_literal` text, or a provider error code.

        Only the error's type is logged: the embedder's input is document text.
        """
        try:
            vectors = await self._embedder.embed_documents([chunk.text for chunk in chunks])
        except ProviderTimeoutError:
            logger.warning("embedding timed out; nothing stored or changed")
            raise DomainError(ErrorCode.PROVIDER_TIMEOUT) from None
        except ProviderError as error:
            logger.warning("embedding failed (%s); nothing stored or changed", type(error).__name__)
            raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE) from None
        dimension = self._embedder.dimension
        # One `try` for every check of the output: an answer that is not a list of number lists
        # fails at `len` or in `vector_literal`, and gets the same answer as a wrong size.
        try:
            if len(vectors) == len(chunks) and all(len(vector) == dimension for vector in vectors):
                return [vector_literal(vector) for vector in vectors]
        except (TypeError, ValueError):
            logger.error("the embedder returned a vector that cannot be stored")
            raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE) from None
        # Stored anyway, a chunk with a vector of the wrong size could never be found by search,
        # and nothing would report it.
        logger.error("the embedder returned vectors of the wrong number or size")
        raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE)

    async def list_readable(self, principal: Principal, limit: int) -> list[DocumentSummary]:
        """The newest `limit` documents the caller may read."""
        if not principal.group_ids:
            # In no group, so nothing is readable: answered without a query.
            return []
        async with self._engine.connect() as connection:
            return await select_readable_documents(connection, principal, limit)

    async def get(self, principal: Principal, document_id: UUID) -> DocumentSummary:
        """The document, if the caller may read it; otherwise `not_found`.

        A document of another tenant, one in groups the caller is not in, and an id nothing
        has are the same answer by construction: the query returns no row in each case.
        """
        if not principal.group_ids:
            raise DomainError(ErrorCode.NOT_FOUND)
        async with self._engine.connect() as connection:
            document = await select_readable_document(connection, principal, document_id)
        if document is None:
            raise DomainError(ErrorCode.NOT_FOUND)
        return document

    async def delete(self, principal: Principal, document_id: UUID) -> None:
        """Delete the document, if the caller may read it; otherwise `not_found`.

        Whoever may read a document may delete it: there are no roles. The document and its
        group links go in one transaction, so from the commit on no read finds it.
        """
        if not principal.group_ids:
            raise DomainError(ErrorCode.NOT_FOUND)
        async with self._engine.begin() as connection:
            deleted = await delete_readable_document(connection, principal, document_id)
        if not deleted:
            raise DomainError(ErrorCode.NOT_FOUND)
