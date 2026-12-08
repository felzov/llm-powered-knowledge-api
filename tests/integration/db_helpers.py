"""Guards for tests that use a real PostgreSQL database."""

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError, DBAPIError
from sqlalchemy.ext.asyncio import create_async_engine

from knowledge_api.config import DATABASE_DRIVER

TEST_DATABASE_SUFFIX = "_test"
DB_CHECK_CONNECT_TIMEOUT_S = 5.0


class NotATestDatabaseError(Exception):
    """The URL names a database tests must not touch; the message never contains the URL."""


def require_test_database(url: str) -> str:
    """Return `url` if its database name ends in `_test`, so tests can never write elsewhere.

    Tests create, change and migrate up and down whatever database they get; a
    `TEST_DATABASE_URL` pointing at a development database by mistake must stop the run.
    """
    try:
        parsed = make_url(url)
    except (ArgumentError, ValueError):
        # A ValueError's text can quote the password (a bad port); the message never does.
        raise NotATestDatabaseError("TEST_DATABASE_URL is not a valid database URL") from None
    if parsed.drivername != DATABASE_DRIVER:
        raise NotATestDatabaseError(f"TEST_DATABASE_URL must use the {DATABASE_DRIVER} driver")
    # Any query string, not a list of known keys: one can pick another database (`database`),
    # carry a password that URL masking does not hide (`password`), or name an option the driver
    # rejects with an error whose traceback shows every connection argument.
    if parsed.query:
        raise NotATestDatabaseError("TEST_DATABASE_URL must not have a query string")
    # An unencoded `@` in the password moves its tail into the host, which is shown in messages.
    if parsed.host is None or "@" in parsed.host:
        raise NotATestDatabaseError(
            "TEST_DATABASE_URL needs a plain host (percent-encode an @ in the password)"
        )
    database = parsed.database
    if not database or not database.endswith(TEST_DATABASE_SUFFIX):
        raise NotATestDatabaseError(
            f"TEST_DATABASE_URL must name a database ending in {TEST_DATABASE_SUFFIX!r}"
        )
    return url


async def find_test_database_problem(url: str) -> str | None:
    """Why `url` cannot be used for tests, or None if it is a reachable `_test` database.

    The answer never contains the URL's user or password: it names host, port and database only.
    """
    try:
        require_test_database(url)
    except NotATestDatabaseError as exc:
        return str(exc)
    parsed = make_url(url)
    shown = f"{parsed.host}:{parsed.port}/{parsed.database}"
    hint = (
        "Not running: `make up`. Database missing: the postgres-data volume predates "
        "docker/postgres-init."
    )
    try:
        engine = create_async_engine(url, connect_args={"timeout": DB_CHECK_CONNECT_TIMEOUT_S})
        try:
            async with engine.connect() as connection:
                # The server's answer, not the URL's path: catches a database chosen any other
                # way.
                result = await connection.execute(text("SELECT current_database()"))
                database = str(result.scalar_one())
        finally:
            await engine.dispose()
    except (DBAPIError, OSError) as exc:
        # A server error (wrong password, missing database) or a network one (refused, timed
        # out). asyncpg's and the OS's messages name host, port, user and database, never the
        # password.
        reason = exc.orig if isinstance(exc, DBAPIError) else exc
        return (
            f"could not connect to or query PostgreSQL at {shown}: "
            f"{type(reason).__name__}: {reason}. {hint}"
        )
    except Exception as exc:
        # Anything else is unexpected, and its text or traceback may quote the connection
        # arguments, so only its type is reported.
        return f"could not connect to or query PostgreSQL at {shown}: {type(exc).__name__}"
    if not database.endswith(TEST_DATABASE_SUFFIX):
        return f"TEST_DATABASE_URL connected to a database not ending in {TEST_DATABASE_SUFFIX!r}"
    return None
