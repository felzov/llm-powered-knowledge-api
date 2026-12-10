"""Whether the database is ready for the API: reachable, and migrated to the expected revision.

The answer is a cause, safe to log and never returned to the client, or None when ready. A
database at another revision than the code expects would be queried with the wrong schema, so it
counts as not ready as much as an unreachable one.
"""

import asyncio
from typing import Final

from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.errors import sqlstate_of
from knowledge_api.data.revision import EXPECTED_REVISION, select_migration_revisions

CAUSE_DB_TIMEOUT: Final = "db_timeout"
CAUSE_DB_UNAVAILABLE: Final = "db_unavailable"
CAUSE_DB_ERROR: Final = "db_error"
CAUSE_MIGRATION_MISSING: Final = "migration_missing"
CAUSE_MIGRATION_MISMATCH: Final = "migration_mismatch"


class DatabaseReadiness:
    def __init__(
        self,
        engine: AsyncEngine,
        *,
        timeout_s: float,
        expected_revision: str | None = EXPECTED_REVISION,
    ) -> None:
        self._engine = engine
        self._timeout_s = timeout_s
        self._expected_revisions = [expected_revision] if expected_revision is not None else []

    async def unready_cause(self) -> str | None:
        """None if ready; otherwise `db_timeout`, `db_unavailable`, `migration_missing`,
        `migration_mismatch` or `db_error`; the last two database causes end in `:<SQLSTATE>`
        when the server gave one (`db_unavailable:28P01` is a wrong password).

        The whole check (waiting for a pooled connection, connecting, both statements) is
        abandoned after `timeout_s`, whatever the engine's own limits are.
        """
        try:
            async with asyncio.timeout(self._timeout_s), self._engine.connect() as connection:
                revisions = await select_migration_revisions(connection)
        except TimeoutError:
            # Before OSError: TimeoutError is one. This check's own deadline, or the engine's
            # connect timeout if that is shorter.
            return CAUSE_DB_TIMEOUT
        except (OSError, PoolTimeoutError):
            # Refused or unreachable (asyncpg raises the OS error as it is), or no free pooled
            # connection.
            return CAUSE_DB_UNAVAILABLE
        except OperationalError as exc:
            # A connection the server closed or refused (wrong password, too many connections),
            # or a statement timeout.
            return _with_sqlstate(CAUSE_DB_UNAVAILABLE, exc)
        except DBAPIError as exc:
            # For example a database that does not exist.
            return _with_sqlstate(CAUSE_DB_ERROR, exc)
        if revisions == self._expected_revisions:
            return None
        return CAUSE_MIGRATION_MISSING if not revisions else CAUSE_MIGRATION_MISMATCH


def _with_sqlstate(cause: str, exc: DBAPIError) -> str:
    # PostgreSQL's five-character error class and code, which tells an outage from a
    # misconfiguration. Never the driver's message: that could carry stored values.
    sqlstate = sqlstate_of(exc)
    return f"{cause}:{sqlstate}" if sqlstate is not None else cause
