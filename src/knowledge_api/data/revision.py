"""Which migration revision the database is at, and which one this code expects."""

from typing import Final

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

# The Alembic revision this code is written against (None would mean no migration exists). A unit
# test checks that it is the Alembic head, so adding a migration without updating it fails the
# tests; `/ready` reports not ready while the database is at any other revision.
EXPECTED_REVISION: Final[str | None] = "0002"

_VERSION_TABLE_EXISTS: Final = text("SELECT to_regclass('alembic_version') IS NOT NULL")
_SELECT_REVISIONS: Final = text("SELECT version_num FROM alembic_version ORDER BY version_num")


async def select_migration_revisions(connection: AsyncConnection) -> list[str]:
    """The revisions recorded by Alembic: one when migrated, none for a database never migrated.

    Asks whether the version table exists first, instead of selecting and catching the error: a
    failed statement would abort the caller's transaction.
    """
    if not (await connection.execute(_VERSION_TABLE_EXISTS)).scalar_one():
        return []
    result = await connection.execute(_SELECT_REVISIONS)
    return [str(revision) for revision in result.scalars()]
