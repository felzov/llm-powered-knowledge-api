"""Naming a failure for a log line or an operator, without its message.

An exception's message can quote request values, stored rows or connection details, so the logs
never carry it. What they carry instead has to be enough to tell an outage from a bug: the
exception's type, and for a database error PostgreSQL's five-character SQLSTATE.
"""

from sqlalchemy.exc import DBAPIError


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
