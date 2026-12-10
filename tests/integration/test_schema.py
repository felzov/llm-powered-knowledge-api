"""The first migration against a real PostgreSQL: what the tables accept and what they refuse.

Every test migrates down to base and up to head first, so it does not depend on what an earlier
test left behind. Rows are written inside a transaction that is rolled back.
"""

import uuid
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

TABLES = (
    "tenants",
    "groups",
    "principals",
    "principal_groups",
    "api_keys",
    "documents",
    "document_groups",
)
# SQLSTATE classes PostgreSQL reports for a refused row.
CHECK_VIOLATION = "23514"
FOREIGN_KEY_VIOLATION = "23503"
UNIQUE_VIOLATION = "23505"
NOT_NULL_VIOLATION = "23502"

CHECKSUM = "a" * 64
KEY_HASH = "b" * 64
VALID_DOCUMENT: dict[str, Any] = {
    "title": "Runbook",
    "media_type": "text/markdown",
    "content": "# Runbook\n",
    "checksum_sha256": CHECKSUM,
    "byte_size": 10,
}


async def existing_tables(engine: AsyncEngine) -> set[str]:
    async with engine.connect() as connection:
        result = await connection.execute(
            text("SELECT tablename FROM pg_tables WHERE schemaname = current_schema()")
        )
        return {str(name) for name in result.scalars()} & set(TABLES)


async def insert(connection: AsyncConnection, table: str, **values: Any) -> Any:
    """Insert one row and return its `id` (None for a link table, which has none)."""
    columns = ", ".join(values)
    placeholders = ", ".join(f":{name}" for name in values)
    returning = "" if table.endswith("_groups") else " RETURNING id"
    result = await connection.execute(
        text(f"INSERT INTO {table} ({columns}) VALUES ({placeholders}){returning}"), values
    )
    return result.scalar_one() if returning else None


class Tenant:
    """A tenant with one group and one principal who is a member of it."""

    def __init__(self, tenant_id: Any, group_id: Any, principal_id: Any) -> None:
        self.id = tenant_id
        self.group_id = group_id
        self.principal_id = principal_id


async def make_tenant(connection: AsyncConnection, slug: str) -> Tenant:
    tenant_id = await insert(connection, "tenants", slug=slug)
    group_id = await insert(connection, "groups", tenant_id=tenant_id, slug="staff")
    principal_id = await insert(connection, "principals", tenant_id=tenant_id, name="alice")
    await insert(
        connection,
        "principal_groups",
        tenant_id=tenant_id,
        principal_id=principal_id,
        group_id=group_id,
    )
    return Tenant(tenant_id, group_id, principal_id)


async def make_document(connection: AsyncConnection, tenant: Tenant, **overrides: Any) -> Any:
    values = {
        "tenant_id": tenant.id,
        "created_by": tenant.principal_id,
        **VALID_DOCUMENT,
        **overrides,
    }
    return await insert(connection, "documents", **values)


def run_in_rolled_back_transaction[T](
    settings: Settings, body: Callable[[AsyncConnection], Awaitable[T]]
) -> T:
    """Migrate to head, run `body` in one transaction, and roll it back whatever happens."""

    async def scenario(engine: AsyncEngine) -> T:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.connect() as connection:
            transaction = await connection.begin()
            try:
                return await body(connection)
            finally:
                await transaction.rollback()

    return run_with_engine(settings, scenario)


def server_field(error: IntegrityError, name: str) -> object:
    """A structured field of the server's error report (`constraint_name`, `column_name`, ...).

    SQLAlchemy raises its wrapper from the driver's own error, which carries these fields. The
    message text is not used: it depends on the server's language settings.
    """
    return getattr(getattr(error.orig, "__cause__", None), name, None)


def assert_refused(error: IntegrityError, sqlstate: str, constraint: str) -> None:
    """The row was refused by `constraint`, not by something else on the way to it."""
    assert getattr(error.orig, "sqlstate", None) == sqlstate
    assert server_field(error, "constraint_name") == constraint


def test_the_migration_creates_the_tables_and_removes_them_again(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[set[str], set[str], set[str]]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        up = await existing_tables(engine)
        await migrate(engine, "down", "base")
        down = await existing_tables(engine)
        await migrate(engine, "up", "head")
        return up, down, await existing_tables(engine)

    up, down, up_again = run_with_engine(db_settings_for(), body)

    assert up == set(TABLES)
    assert down == set()
    assert up_again == set(TABLES)


@pytest.mark.parametrize("media_type", ["text/markdown", "text/plain"])
def test_a_valid_document_is_stored_with_its_defaults(
    media_type: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> tuple[Any, ...]:
        tenant = await make_tenant(connection, "acme")
        await insert(
            connection,
            "api_keys",
            principal_id=tenant.principal_id,
            public_id="pub1",
            key_hash=KEY_HASH,
        )
        document_id = await make_document(connection, tenant, media_type=media_type)
        await insert(
            connection,
            "document_groups",
            tenant_id=tenant.id,
            document_id=document_id,
            group_id=tenant.group_id,
        )
        row = await connection.execute(
            text(
                "SELECT id IS NOT NULL, media_type, version, source_name, content, "
                "created_at IS NOT NULL, updated_at = created_at "
                "FROM documents WHERE id = :id"
            ),
            {"id": document_id},
        )
        revoked = await connection.execute(text("SELECT revoked_at FROM api_keys"))
        return (*row.one(), revoked.scalar_one())

    stored = run_in_rolled_back_transaction(db_settings_for(), body)

    assert stored == (True, media_type, 1, None, "# Runbook\n", True, True, None)


@pytest.mark.parametrize(
    ("overrides", "constraint"),
    [
        ({"checksum_sha256": "a" * 63}, "ck_documents_checksum_sha256_hex"),
        ({"checksum_sha256": "a" * 65}, "ck_documents_checksum_sha256_hex"),
        ({"checksum_sha256": "A" * 64}, "ck_documents_checksum_sha256_hex"),
        ({"checksum_sha256": "g" * 64}, "ck_documents_checksum_sha256_hex"),
        ({"byte_size": 0}, "ck_documents_byte_size_positive"),
        ({"byte_size": -1}, "ck_documents_byte_size_positive"),
        ({"version": 0}, "ck_documents_version_positive"),
        ({"media_type": "application/pdf"}, "ck_documents_media_type"),
        ({"media_type": "TEXT/MARKDOWN"}, "ck_documents_media_type"),
        ({"media_type": ""}, "ck_documents_media_type"),
    ],
    ids=[
        "checksum too short",
        "checksum too long",
        "checksum upper case",
        "checksum not hex",
        "size zero",
        "size negative",
        "version zero",
        "media type not allowed",
        "media type upper case",
        "media type empty",
    ],
)
def test_a_document_that_breaks_a_check_is_refused(
    overrides: dict[str, Any], constraint: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        await make_document(connection, tenant, **overrides)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, CHECK_VIOLATION, constraint)


@pytest.mark.parametrize(
    ("table", "column"),
    [
        # A NULL in any column of a composite foreign key switches the whole check off, so
        # these four are what keeps a link or a document inside one tenant.
        ("document_groups", "tenant_id"),
        ("principal_groups", "tenant_id"),
        ("documents", "tenant_id"),
        ("documents", "created_by"),
        # A CHECK passes on NULL, so these need NOT NULL as well as their CHECK.
        ("api_keys", "key_hash"),
        ("documents", "checksum_sha256"),
        ("documents", "byte_size"),
        ("documents", "version"),
        ("documents", "media_type"),
        ("documents", "title"),
        ("documents", "content"),
    ],
)
def test_a_row_without_a_required_value_is_refused(
    table: str, column: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        if table == "documents":
            await make_document(connection, tenant, **{column: None})
            return
        document_id = await make_document(connection, tenant)
        other_group = await insert(connection, "groups", tenant_id=tenant.id, slug="board")
        valid: dict[str, dict[str, Any]] = {
            "document_groups": {
                "tenant_id": tenant.id,
                "document_id": document_id,
                "group_id": tenant.group_id,
            },
            "principal_groups": {
                "tenant_id": tenant.id,
                "principal_id": tenant.principal_id,
                "group_id": other_group,
            },
            "api_keys": {
                "principal_id": tenant.principal_id,
                "public_id": "pub1",
                "key_hash": KEY_HASH,
            },
        }
        await insert(connection, table, **{**valid[table], column: None})

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert getattr(caught.value.orig, "sqlstate", None) == NOT_NULL_VIOLATION
    assert server_field(caught.value, "table_name") == table
    assert server_field(caught.value, "column_name") == column


@pytest.mark.parametrize(
    "key_hash",
    ["kapi_pub1_" + "s" * 54, "b" * 63, "B" * 64, ""],
    ids=["a key as issued", "too short", "upper case", "empty"],
)
def test_an_api_key_hash_that_is_not_a_sha256_digest_is_refused(
    key_hash: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        await insert(
            connection,
            "api_keys",
            principal_id=tenant.principal_id,
            public_id="pub1",
            key_hash=key_hash,
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, CHECK_VIOLATION, "ck_api_keys_key_hash_sha256_hex")


@pytest.mark.parametrize(
    ("link_tenant", "constraint"),
    [
        # Linked under the document's tenant: the group is not that tenant's.
        ("document", "fk_document_groups_group"),
        # Linked under the group's tenant: the document is not that tenant's.
        ("group", "fk_document_groups_document"),
    ],
)
def test_a_document_cannot_be_shared_with_another_tenants_group(
    link_tenant: str, constraint: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        document_id = await make_document(connection, acme)
        await insert(
            connection,
            "document_groups",
            tenant_id=acme.id if link_tenant == "document" else other.id,
            document_id=document_id,
            group_id=other.group_id,
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, constraint)


@pytest.mark.parametrize(
    ("link_tenant", "constraint"),
    [
        ("principal", "fk_principal_groups_group"),
        ("group", "fk_principal_groups_principal"),
    ],
)
def test_a_principal_cannot_join_another_tenants_group(
    link_tenant: str, constraint: str, db_settings_for: Callable[..., Settings]
) -> None:
    async def body(connection: AsyncConnection) -> None:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        await insert(
            connection,
            "principal_groups",
            tenant_id=acme.id if link_tenant == "principal" else other.id,
            principal_id=acme.principal_id,
            group_id=other.group_id,
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, constraint)


def test_a_document_cannot_be_created_by_another_tenants_principal(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        acme = await make_tenant(connection, "acme")
        other = await make_tenant(connection, "other")
        await make_document(connection, acme, created_by=other.principal_id)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, "fk_documents_created_by")


def test_the_same_content_can_be_stored_twice_in_one_tenant(
    db_settings_for: Callable[..., Settings],
) -> None:
    # No unique checksum: whether an upload is a duplicate depends on what the caller can see,
    # which the database cannot know.
    async def body(connection: AsyncConnection) -> int:
        tenant = await make_tenant(connection, "acme")
        first = await make_document(connection, tenant)
        second = await make_document(connection, tenant)
        assert first != second
        count = await connection.execute(
            text("SELECT count(*) FROM documents WHERE checksum_sha256 = :checksum"),
            {"checksum": CHECKSUM},
        )
        return int(count.scalar_one())

    assert run_in_rolled_back_transaction(db_settings_for(), body) == 2


def test_names_are_unique_within_a_tenant_and_free_across_tenants(
    db_settings_for: Callable[..., Settings],
) -> None:
    # `make_tenant` gives both tenants a group "staff" and a principal "alice".
    async def body(connection: AsyncConnection) -> None:
        await make_tenant(connection, "acme")
        await make_tenant(connection, "other")

    run_in_rolled_back_transaction(db_settings_for(), body)


@pytest.mark.parametrize(
    ("table", "values", "constraint"),
    [
        ("tenants", {"slug": "acme"}, "uq_tenants_slug"),
        ("groups", {"slug": "staff"}, "uq_groups_tenant_slug"),
        ("principals", {"name": "alice"}, "uq_principals_tenant_name"),
        ("api_keys", {"public_id": "pub1", "key_hash": KEY_HASH}, "uq_api_keys_public_id"),
    ],
    ids=["tenant slug", "group slug", "principal name", "key public id"],
)
def test_a_second_row_with_a_taken_name_is_refused(
    table: str,
    values: dict[str, Any],
    constraint: str,
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        owner: dict[str, Any] = {}
        if table in ("groups", "principals"):
            owner = {"tenant_id": tenant.id}
        if table == "api_keys":
            owner = {"principal_id": tenant.principal_id}
            await insert(connection, table, **owner, **values)
        await insert(connection, table, **owner, **values)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, UNIQUE_VIOLATION, constraint)


def test_an_api_key_needs_an_existing_principal(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> None:
        await make_tenant(connection, "acme")
        await insert(
            connection, "api_keys", principal_id=uuid.uuid4(), public_id="pub1", key_hash=KEY_HASH
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, "fk_api_keys_principal")


@pytest.mark.parametrize(
    ("table", "constraint"),
    [("document_groups", "pk_document_groups"), ("principal_groups", "pk_principal_groups")],
)
def test_the_same_link_cannot_be_stored_twice(
    table: str, constraint: str, db_settings_for: Callable[..., Settings]
) -> None:
    # A duplicate link would make every join through it return the row twice.
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        if table == "principal_groups":
            # `make_tenant` stored this membership already.
            link = {"principal_id": tenant.principal_id, "group_id": tenant.group_id}
        else:
            link = {
                "document_id": await make_document(connection, tenant),
                "group_id": tenant.group_id,
            }
            await insert(connection, table, tenant_id=tenant.id, **link)
        await insert(connection, table, tenant_id=tenant.id, **link)

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, UNIQUE_VIOLATION, constraint)


def test_a_principal_who_created_a_document_cannot_be_deleted(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Removing a principal must not take their documents with it.
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        await make_document(connection, tenant)
        await connection.execute(
            text("DELETE FROM principal_groups WHERE principal_id = :id"),
            {"id": tenant.principal_id},
        )
        await connection.execute(
            text("DELETE FROM principals WHERE id = :id"), {"id": tenant.principal_id}
        )

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, "fk_documents_created_by")


def test_deleting_a_document_removes_its_group_links_and_nothing_else(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(connection: AsyncConnection) -> tuple[int, int, int]:
        tenant = await make_tenant(connection, "acme")
        deleted = await make_document(connection, tenant)
        kept = await make_document(connection, tenant)
        for document_id in (deleted, kept):
            await insert(
                connection,
                "document_groups",
                tenant_id=tenant.id,
                document_id=document_id,
                group_id=tenant.group_id,
            )
        await connection.execute(text("DELETE FROM documents WHERE id = :id"), {"id": deleted})
        counts = await connection.execute(
            text(
                "SELECT (SELECT count(*) FROM documents), "
                "(SELECT count(*) FROM document_groups), "
                "(SELECT count(*) FROM groups)"
            )
        )
        documents, links, groups = counts.one()
        return int(documents), int(links), int(groups)

    assert run_in_rolled_back_transaction(db_settings_for(), body) == (1, 1, 1)


def test_a_group_that_still_has_documents_cannot_be_deleted(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Only a document's own deletion cascades; removing a group must not silently change who
    # can read what.
    async def body(connection: AsyncConnection) -> None:
        tenant = await make_tenant(connection, "acme")
        document_id = await make_document(connection, tenant)
        await insert(
            connection,
            "document_groups",
            tenant_id=tenant.id,
            document_id=document_id,
            group_id=tenant.group_id,
        )
        await connection.execute(
            text("DELETE FROM principal_groups WHERE group_id = :id"), {"id": tenant.group_id}
        )
        await connection.execute(text("DELETE FROM groups WHERE id = :id"), {"id": tenant.group_id})

    with pytest.raises(IntegrityError) as caught:
        run_in_rolled_back_transaction(db_settings_for(), body)

    assert_refused(caught.value, FOREIGN_KEY_VIOLATION, "fk_document_groups_group")
