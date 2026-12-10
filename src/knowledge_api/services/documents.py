"""Document use cases. Each takes the caller, and opens and commits its own transaction."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.documents import (
    delete_readable_document,
    insert_document,
    select_own_group_ids,
    select_readable_document,
    select_readable_documents,
    select_shared_duplicate,
)
from knowledge_api.domain.documents import DocumentSummary, NewDocument, StoredDocument
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal


class DocumentService:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def create(self, principal: Principal, document: NewDocument) -> StoredDocument:
        """Store `document`, readable by the named groups, unless it already is.

        Every named group must be one the caller is in: a caller can only share a document with
        their own groups, so they can always read what they uploaded. The document and its
        group links are written in one transaction: either both exist or neither does.

        If a document with the same bytes is already readable by every named group, nothing
        is stored and that document is returned unchanged, with the title it has. So a 200
        never means less sharing than was asked for. The same bytes in a document that lacks
        one of the named groups do not count, whether the caller may read it or not: they are
        stored as a new document, so an upload never reveals that a hidden document exists.
        Two identical uploads at the same moment can both be stored: nothing here locks, and
        no constraint makes the bytes unique.
        """
        if not principal.group_ids or not document.group_slugs:
            # No group to share with, or none named: no query can make that valid. Without the
            # second check an empty list would pass the count comparison below (0 = 0).
            raise DomainError(ErrorCode.UNKNOWN_GROUP)
        async with self._engine.begin() as connection:
            # Checked first: the same bytes sent with a bad group list are still a bad request.
            group_ids = await select_own_group_ids(connection, principal, document.group_slugs)
            if len(group_ids) != len(document.group_slugs):
                raise DomainError(ErrorCode.UNKNOWN_GROUP)
            existing = await select_shared_duplicate(
                connection, principal, document.checksum_sha256, group_ids
            )
            if existing is not None:
                return StoredDocument(id=existing, created=False)
            created = await insert_document(connection, principal, document, group_ids)
            return StoredDocument(id=created, created=True)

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
