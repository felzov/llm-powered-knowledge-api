"""Queries for documents. Every one takes the caller as a parameter."""

from collections.abc import Collection
from typing import Any, Final
from uuid import UUID

from sqlalchemy import RowMapping, Text, bindparam, text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.documents import DocumentSummary, NewDocument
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
# The oldest document with these bytes that is already linked to every one of the given
# groups. The groups are the caller's own (`select_own_group_ids`), so such a document is one
# the caller may read; a document with the same bytes that the caller may not read is not
# found, exactly as if it did not exist. The link's key is (document, group), so counting the
# matching links counts the matching groups.
_SELECT_SHARED_DUPLICATE: Final = text(
    "SELECT d.id FROM documents d "
    "WHERE d.tenant_id = :tenant_id AND d.checksum_sha256 = :checksum_sha256 "
    "AND (SELECT count(*) FROM document_groups dg "
    "WHERE dg.tenant_id = d.tenant_id AND dg.document_id = d.id "
    "AND dg.group_id = ANY(:group_ids)) = cardinality(:group_ids) "
    "ORDER BY d.created_at, d.id LIMIT 1"
).bindparams(bindparam("group_ids", type_=ARRAY(PG_UUID(as_uuid=True))))
_GROUP_IDS: Final = bindparam("group_ids", type_=ARRAY(PG_UUID(as_uuid=True)))
# The one rule for what a caller may read, used by every read and by the delete: the document
# is in the caller's tenant and linked to at least one of the caller's groups. A document that
# fails it is not a row of the result, exactly like a document that does not exist.
_READABLE: Final = (
    "d.tenant_id = :tenant_id AND EXISTS (SELECT 1 FROM document_groups dg "
    "WHERE dg.tenant_id = d.tenant_id AND dg.document_id = d.id "
    "AND dg.group_id = ANY(:group_ids))"
)
# Never `content`. Of the document's groups, only those the caller is in.
_SUMMARY: Final = (
    "d.id, d.title, d.media_type, d.checksum_sha256, d.byte_size, d.version, d.created_at, "
    "(SELECT array_agg(g.slug ORDER BY g.slug) FROM document_groups dg "
    "JOIN groups g ON g.tenant_id = dg.tenant_id AND g.id = dg.group_id "
    "WHERE dg.tenant_id = d.tenant_id AND dg.document_id = d.id "
    "AND dg.group_id = ANY(:group_ids)) AS group_slugs"
)
# Newest first. The id breaks ties, so the order is the same on every call.
_SELECT_READABLE: Final = text(
    f"SELECT {_SUMMARY} FROM documents d WHERE {_READABLE} "
    "ORDER BY d.created_at DESC, d.id DESC LIMIT :limit"
).bindparams(_GROUP_IDS)
_SELECT_ONE_READABLE: Final = text(
    f"SELECT {_SUMMARY} FROM documents d WHERE d.id = :document_id AND {_READABLE}"
).bindparams(_GROUP_IDS)
# The check and the delete are one statement: there is no moment between "may the caller?"
# and "delete it". The document's group links go with it (ON DELETE CASCADE).
_DELETE_READABLE: Final = text(
    f"DELETE FROM documents d WHERE d.id = :document_id AND {_READABLE} RETURNING d.id"
).bindparams(_GROUP_IDS)
_INSERT_DOCUMENT: Final = text(
    "INSERT INTO documents "
    "(tenant_id, title, media_type, content, checksum_sha256, byte_size, created_by) "
    "VALUES (:tenant_id, :title, :media_type, :content, :checksum_sha256, :byte_size, "
    ":created_by) RETURNING id, version"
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


async def select_shared_duplicate(
    connection: AsyncConnection,
    principal: Principal,
    checksum_sha256: str,
    group_ids: Collection[UUID],
) -> UUID | None:
    """The oldest document of the caller's tenant with this checksum in all of `group_ids`.

    `group_ids` must be groups the caller is in, and not empty: no groups would match every
    document of the tenant.
    """
    if not group_ids:
        raise ValueError("a duplicate is looked up among at least one group")
    result = await connection.execute(
        _SELECT_SHARED_DUPLICATE,
        {
            "tenant_id": principal.tenant_id,
            "checksum_sha256": checksum_sha256,
            "group_ids": sorted(group_ids),
        },
    )
    document_id = result.scalar_one_or_none()
    return UUID(str(document_id)) if document_id is not None else None


def _caller(principal: Principal) -> dict[str, Any]:
    return {"tenant_id": principal.tenant_id, "group_ids": sorted(principal.group_ids)}


def _summary(row: RowMapping) -> DocumentSummary:
    return DocumentSummary(
        id=UUID(str(row["id"])),
        title=row["title"],
        media_type=row["media_type"],
        checksum_sha256=row["checksum_sha256"],
        byte_size=row["byte_size"],
        version=row["version"],
        group_slugs=tuple(row["group_slugs"]),
        created_at=row["created_at"],
    )


async def select_readable_documents(
    connection: AsyncConnection, principal: Principal, limit: int
) -> list[DocumentSummary]:
    result = await connection.execute(_SELECT_READABLE, {**_caller(principal), "limit": limit})
    return [_summary(row) for row in result.mappings()]


async def select_readable_document(
    connection: AsyncConnection, principal: Principal, document_id: UUID
) -> DocumentSummary | None:
    result = await connection.execute(
        _SELECT_ONE_READABLE, {**_caller(principal), "document_id": document_id}
    )
    row = result.mappings().one_or_none()
    return _summary(row) if row is not None else None


async def delete_readable_document(
    connection: AsyncConnection, principal: Principal, document_id: UUID
) -> bool:
    """Delete the document if the caller may read it. False if there was nothing to delete."""
    result = await connection.execute(
        _DELETE_READABLE, {**_caller(principal), "document_id": document_id}
    )
    return result.scalar_one_or_none() is not None


async def insert_document(
    connection: AsyncConnection,
    principal: Principal,
    document: NewDocument,
    group_ids: Collection[UUID],
) -> tuple[UUID, int]:
    """Store the document and its group links; its id and version. One step in the caller's
    transaction."""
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
    row = result.one()
    document_id, version = UUID(str(row.id)), int(row.version)
    await connection.execute(
        _INSERT_DOCUMENT_GROUP,
        [
            {"tenant_id": principal.tenant_id, "document_id": document_id, "group_id": group_id}
            for group_id in group_ids
        ],
    )
    return document_id, version
