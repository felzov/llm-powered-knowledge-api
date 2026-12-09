"""Queries for documents. Every one takes the caller as a parameter."""

from collections.abc import Collection
from typing import Final
from uuid import UUID

from sqlalchemy import Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.documents import NewDocument
from knowledge_api.domain.principal import Principal

# Only groups of the caller's tenant that the caller is a member of. A slug that names another
# tenant's group, a group the caller is not in, or nothing at all simply returns no row.
_SELECT_OWN_GROUPS: Final = text(
    "SELECT id FROM groups "
    "WHERE tenant_id = :tenant_id AND id = ANY(:group_ids) AND slug = ANY(:slugs)"
).bindparams(
    bindparam("group_ids", type_=ARRAY(PG_UUID(as_uuid=True))),
    bindparam("slugs", type_=ARRAY(Text)),
)
_INSERT_DOCUMENT: Final = text(
    "INSERT INTO documents "
    "(tenant_id, title, media_type, content, checksum_sha256, byte_size, created_by) "
    "VALUES (:tenant_id, :title, :media_type, :content, :checksum_sha256, :byte_size, "
    ":created_by) RETURNING id"
)
_INSERT_DOCUMENT_GROUP: Final = text(
    "INSERT INTO document_groups (tenant_id, document_id, group_id) "
    "VALUES (:tenant_id, :document_id, :group_id)"
)


async def select_own_group_ids(
    connection: AsyncConnection, principal: Principal, slugs: Collection[str]
) -> list[UUID]:
    result = await connection.execute(
        _SELECT_OWN_GROUPS,
        {
            "tenant_id": principal.tenant_id,
            "group_ids": sorted(principal.group_ids),
            "slugs": sorted(slugs),
        },
    )
    return [UUID(str(group_id)) for group_id in result.scalars()]


async def insert_document(
    connection: AsyncConnection,
    principal: Principal,
    document: NewDocument,
    group_ids: Collection[UUID],
) -> UUID:
    """Store the document and its group links. The caller's transaction makes it one step."""
    result = await connection.execute(
        _INSERT_DOCUMENT,
        {
            "tenant_id": principal.tenant_id,
            "title": document.title,
            "media_type": document.media_type,
            "content": document.content,
            "checksum_sha256": document.checksum_sha256,
            "byte_size": document.byte_size,
            "created_by": principal.id,
        },
    )
    document_id = UUID(str(result.scalar_one()))
    await connection.execute(
        _INSERT_DOCUMENT_GROUP,
        [
            {"tenant_id": principal.tenant_id, "document_id": document_id, "group_id": group_id}
            for group_id in group_ids
        ],
    )
    return document_id
