"""How a failure is named in a log line (its type and SQLSTATE, never its message), and which
failures mean the database is out of reach."""

import pytest
from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from knowledge_api.data.errors import describe_error, is_database_unreachable, sqlstate_of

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


@pytest.mark.parametrize(
    ("error", "unreachable"),
    [
        (ConnectionRefusedError(CANARY), True),
        (TimeoutError(), True),
        (OSError(CANARY), True),
        (PoolTimeoutError(), True),
        (database_error(OperationalError, "08006"), True),
        (database_error(OperationalError, "08001"), True),
        (database_error(DBAPIError, "57P01"), True),
        (database_error(DBAPIError, "57P02"), True),
        (database_error(DBAPIError, "57P03"), True),
        (database_error(OperationalError, "53300"), True),
        # What SQLAlchemy raises when its dialect says the connection is dead.
        (
            OperationalError("SELECT 1", {}, DriverError(None), connection_invalidated=True),
            True,
        ),
        (database_error(OperationalError, "57014"), False),
        (database_error(DBAPIError, "23505"), False),
        (database_error(DBAPIError, "42P01"), False),
        (database_error(DBAPIError, None), False),
        (RuntimeError(CANARY), False),
        (ValueError(CANARY), False),
    ],
    ids=[
        "refused",
        "connect-timeout",
        "os-error",
        "pool-timeout",
        "connection-failure-08006",
        "cannot-connect-08001",
        "admin-shutdown-57P01",
        "crash-shutdown-57P02",
        "starting-up-57P03",
        "too-many-connections-53300",
        "connection-invalidated",
        "statement-timeout-57014",
        "unique-violation-23505",
        "undefined-table-42P01",
        "no-sqlstate",
        "bug",
        "value-error",
    ],
)
def test_only_an_outage_counts_as_an_unreachable_database(
    error: BaseException, unreachable: bool
) -> None:
    # Decided 2026-12-21 (P6-C6): the connection class only; a slow or wrong query stays a 500.
    assert is_database_unreachable(error) is unreachable
