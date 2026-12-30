"""Queries for API keys and the principals behind them."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Final
from uuid import UUID

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from knowledge_api.domain.principal import Principal

# One statement: the key, its principal and that principal's groups. A principal without groups
# gets an empty array, not a missing row.
_SELECT_KEY: Final = text(
    """
    SELECT k.key_hash,
           k.revoked_at,
           p.id AS principal_id,
           p.tenant_id,
           COALESCE(
               array_agg(pg.group_id) FILTER (WHERE pg.group_id IS NOT NULL),
               CAST(ARRAY[] AS uuid[])
           ) AS group_ids
    FROM api_keys AS k
    JOIN principals AS p ON p.id = k.principal_id
    LEFT JOIN principal_groups AS pg ON pg.principal_id = p.id
    WHERE k.public_id = :public_id
    GROUP BY k.id, p.id
    """
)

_UPSERT_TENANT: Final = text(
    # The no-op update makes RETURNING answer for an existing row too.
    "INSERT INTO tenants (slug) VALUES (:slug) "
    "ON CONFLICT (slug) DO UPDATE SET slug = EXCLUDED.slug RETURNING id"
)
_SELECT_TENANT_ID: Final = text("SELECT id FROM tenants WHERE slug = :slug")
_UPSERT_GROUP: Final = text(
    "INSERT INTO groups (tenant_id, slug) VALUES (:tenant_id, :slug) "
    "ON CONFLICT (tenant_id, slug) DO UPDATE SET slug = EXCLUDED.slug RETURNING id"
)
_UPSERT_PRINCIPAL: Final = text(
    "INSERT INTO principals (tenant_id, name) VALUES (:tenant_id, :name) "
    "ON CONFLICT (tenant_id, name) DO UPDATE SET name = EXCLUDED.name RETURNING id"
)
_INSERT_MEMBERSHIP: Final = text(
    "INSERT INTO principal_groups (tenant_id, principal_id, group_id) "
    "VALUES (:tenant_id, :principal_id, :group_id) ON CONFLICT DO NOTHING"
)
_SELECT_MEMBERSHIPS: Final = text(
    "SELECT group_id FROM principal_groups WHERE principal_id = :principal_id"
)
# A principal by tenant and name, with its groups by id and by slug.
_SELECT_NAMED_PRINCIPAL: Final = text(
    """
    SELECT p.id,
           p.tenant_id,
           COALESCE(
               array_agg(g.id) FILTER (WHERE g.id IS NOT NULL), CAST(ARRAY[] AS uuid[])
           ) AS group_ids,
           COALESCE(
               array_agg(g.slug ORDER BY g.slug) FILTER (WHERE g.slug IS NOT NULL),
               CAST(ARRAY[] AS text[])
           ) AS group_slugs
    FROM principals AS p
    JOIN tenants AS t ON t.id = p.tenant_id
    LEFT JOIN principal_groups AS pg ON pg.principal_id = p.id
    LEFT JOIN groups AS g ON g.id = pg.group_id
    WHERE t.slug = :tenant AND p.name = :name
    GROUP BY p.id
    """
)
_INSERT_KEY: Final = text(
    "INSERT INTO api_keys (principal_id, public_id, key_hash) "
    "VALUES (:principal_id, :public_id, :key_hash)"
)
_DELETE_KEY: Final = text("DELETE FROM api_keys WHERE public_id = :public_id")


@dataclass(frozen=True)
class StoredKey:
    key_hash: str = field(repr=False)
    revoked_at: datetime | None
    principal_id: UUID
    tenant_id: UUID
    group_ids: frozenset[UUID]


async def select_key(connection: AsyncConnection, public_id: str) -> StoredKey | None:
    row = (await connection.execute(_SELECT_KEY, {"public_id": public_id})).one_or_none()
    if row is None:
        return None
    return StoredKey(
        key_hash=row.key_hash,
        revoked_at=row.revoked_at,
        principal_id=row.principal_id,
        tenant_id=row.tenant_id,
        group_ids=frozenset(row.group_ids),
    )


async def upsert_tenant(connection: AsyncConnection, slug: str) -> UUID:
    return UUID(str((await connection.execute(_UPSERT_TENANT, {"slug": slug})).scalar_one()))


async def select_tenant_id(connection: AsyncConnection, slug: str) -> UUID | None:
    tenant_id = (await connection.execute(_SELECT_TENANT_ID, {"slug": slug})).scalar_one_or_none()
    return None if tenant_id is None else UUID(str(tenant_id))


async def upsert_group(connection: AsyncConnection, tenant_id: UUID, slug: str) -> UUID:
    result = await connection.execute(_UPSERT_GROUP, {"tenant_id": tenant_id, "slug": slug})
    return UUID(str(result.scalar_one()))


async def upsert_principal(connection: AsyncConnection, tenant_id: UUID, name: str) -> UUID:
    result = await connection.execute(_UPSERT_PRINCIPAL, {"tenant_id": tenant_id, "name": name})
    return UUID(str(result.scalar_one()))


async def insert_membership(
    connection: AsyncConnection, tenant_id: UUID, principal_id: UUID, group_id: UUID
) -> None:
    await connection.execute(
        _INSERT_MEMBERSHIP,
        {"tenant_id": tenant_id, "principal_id": principal_id, "group_id": group_id},
    )


async def select_membership_group_ids(
    connection: AsyncConnection, principal_id: UUID
) -> frozenset[UUID]:
    result = await connection.execute(_SELECT_MEMBERSHIPS, {"principal_id": principal_id})
    return frozenset(UUID(str(group_id)) for group_id in result.scalars())


@dataclass(frozen=True)
class NamedPrincipal:
    principal: Principal
    group_slugs: tuple[str, ...]  # sorted


async def select_named_principal(
    connection: AsyncConnection, tenant: str, name: str
) -> NamedPrincipal | None:
    """The principal `name` of tenant `tenant` with its groups, or None if there is none."""
    params = {"tenant": tenant, "name": name}
    row = (await connection.execute(_SELECT_NAMED_PRINCIPAL, params)).one_or_none()
    if row is None:
        return None
    principal = Principal(
        id=row.id,
        tenant_id=row.tenant_id,
        group_ids=frozenset(UUID(str(group_id)) for group_id in row.group_ids),
    )
    return NamedPrincipal(principal=principal, group_slugs=tuple(row.group_slugs))


async def insert_key(
    connection: AsyncConnection, principal_id: UUID, public_id: str, key_hash: str
) -> None:
    await connection.execute(
        _INSERT_KEY, {"principal_id": principal_id, "public_id": public_id, "key_hash": key_hash}
    )


async def delete_key(connection: AsyncConnection, public_id: str) -> None:
    await connection.execute(_DELETE_KEY, {"public_id": public_id})
