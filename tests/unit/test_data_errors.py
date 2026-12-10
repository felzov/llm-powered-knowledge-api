"""How a failure is named in a log line: its type and SQLSTATE, never its message."""

from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from knowledge_api.data.errors import describe_error, sqlstate_of

CANARY = "CANARY-message-2a6f"


class DriverError(Exception):
    def __init__(self, sqlstate: object) -> None:
        super().__init__(CANARY)
        self.sqlstate = sqlstate


def database_error(kind: type[DBAPIError], sqlstate: object) -> DBAPIError:
    return kind(f"SELECT '{CANARY}'", {"value": CANARY}, DriverError(sqlstate))


def test_a_builtin_exception_is_named_by_its_class() -> None:
    assert describe_error(ConnectionRefusedError(CANARY)) == "ConnectionRefusedError"
    assert describe_error(TimeoutError(CANARY)) == "TimeoutError"


def test_another_exception_is_named_with_its_module() -> None:
    # The pool's timeout and the builtin one share a class name.
    assert describe_error(PoolTimeoutError(CANARY)) == "sqlalchemy.exc.TimeoutError"


def test_a_database_error_carries_the_servers_error_code() -> None:
    error = database_error(OperationalError, "57014")

    assert sqlstate_of(error) == "57014"
    assert describe_error(error) == "sqlalchemy.exc.OperationalError:57014"


def test_a_database_error_without_a_usable_code_is_named_by_its_type_only() -> None:
    assert describe_error(database_error(DBAPIError, None)) == "sqlalchemy.exc.DBAPIError"
    assert sqlstate_of(database_error(DBAPIError, 57014)) is None
    assert sqlstate_of(ValueError("57014")) is None


def test_the_message_is_never_part_of_the_description() -> None:
    for error in (RuntimeError(CANARY), database_error(OperationalError, "08006")):
        assert CANARY not in describe_error(error)
