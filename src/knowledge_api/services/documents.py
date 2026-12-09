"""Document use cases. Each takes the caller, and opens and commits its own transaction."""

from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.documents import insert_document, select_own_group_ids
from knowledge_api.domain.documents import NewDocument
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal


class DocumentService:
    def __init__(self, engine: AsyncEngine) -> None:
        self._engine = engine

    async def create(self, principal: Principal, document: NewDocument) -> UUID:
        """Store `document`, readable by the named groups, and return its id.

        Every named group must be one the caller is in: a caller can only share a document with
        their own groups, so they can always read what they uploaded. The document and its
        group links are written in one transaction: either both exist or neither does.
        """
        if not principal.group_ids or not document.group_slugs:
            # No group to share with, or none named: no query can make that valid. Without the
            # second check an empty list would pass the count comparison below (0 = 0).
            raise DomainError(ErrorCode.UNKNOWN_GROUP)
        async with self._engine.begin() as connection:
            group_ids = await select_own_group_ids(connection, principal, document.group_slugs)
            if len(group_ids) != len(document.group_slugs):
                raise DomainError(ErrorCode.UNKNOWN_GROUP)
            return await insert_document(connection, principal, document, group_ids)
