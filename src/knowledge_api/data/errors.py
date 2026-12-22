"""Naming a failure for a log line or an operator, without its message.

An exception's message can quote request values, stored rows or connection details, so the logs
never carry it. What they carry instead has to be enough to tell an outage from a bug: the
exception's type, and for a database error PostgreSQL's five-character SQLSTATE.
"""

from typing import Final

from sqlalchemy.exc import DBAPIError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

# SQLSTATEs that say the database cannot be reached or is not taking work, not that a query is
# wrong (decided 2026-12-21, P6-C6): class 08 (connection exception: refused, lost, failed), an
# administrator or crash shutdown, a server still starting, too many connections.
_UNREACHABLE_CLASSES: Final = ("08",)
_UNREACHABLE_CODES: Final = frozenset({"57P01", "57P02", "57P03", "53300"})


def sqlstate_of(error: BaseException) -> str | None:
    """PostgreSQL's error code (`57014` is a statement timeout), if the server gave one."""
    if not isinstance(error, DBAPIError):
        return None
    sqlstate = getattr(error.orig, "sqlstate", None)
    return sqlstate if isinstance(sqlstate, str) else None


def describe_error(error: BaseException) -> str:
    """`ConnectionRefusedError`, `sqlalchemy.exc.TimeoutError`, `sqlalchemy.exc.DBAPIError:57014`.

    The module is named for everything but builtins: SQLAlchemy's pool timeout and the builtin
    `TimeoutError` share a class name and mean different things.
    """
    kind = type(error)
    name = (
        kind.__qualname__
        if kind.__module__ == "builtins"
        else f"{kind.__module__}.{kind.__qualname__}"
    )
    sqlstate = sqlstate_of(error)
    return f"{name}:{sqlstate}" if sqlstate is not None else name


def is_database_unreachable(error: BaseException) -> bool:
    """Whether `error` says the database is out of reach, rather than that a query failed.

    True for an OS-level failure to connect (asyncpg raises a refused or timed-out connection as
    the OS error it is), for no free pooled connection, for a connection SQLAlchemy found dead,
    and for the SQLSTATEs above. False for everything else, a statement timeout (57014)
    included: that points at a query, and a retry later would meet the same query.
    """
    if isinstance(error, (OSError, PoolTimeoutError)):
        return True
    if not isinstance(error, DBAPIError):
        return False
    if error.connection_invalidated:
        return True
    sqlstate = sqlstate_of(error)
    return sqlstate is not None and (
        sqlstate.startswith(_UNREACHABLE_CLASSES) or sqlstate in _UNREACHABLE_CODES
    )
