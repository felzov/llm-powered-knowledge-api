"""The guard that keeps integration tests on a `_test` database. No database needed."""

import asyncio

import pytest

from tests.integration import db_helpers
from tests.integration.db_helpers import (
    NotATestDatabaseError,
    find_test_database_problem,
    require_test_database,
)

PASSWORD = "canary-password-64aa"  # gitleaks:allow
USER = "canary-user-2c90"


def test_a_database_ending_in_test_is_accepted() -> None:
    url = f"postgresql+asyncpg://app:{PASSWORD}@127.0.0.1:5435/knowledge_api_test"

    assert require_test_database(url) == url


@pytest.mark.parametrize(
    "database", ["knowledge_api", "knowledge_api_test_backup", "test", "postgres", ""]
)
def test_any_other_database_is_refused(database: str) -> None:
    with pytest.raises(NotATestDatabaseError) as caught:
        require_test_database(f"postgresql+asyncpg://app:{PASSWORD}@127.0.0.1:5435/{database}")

    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize(
    "parameter", ["database", "dbname", "service", "password", "sslmode", "unknown_option"]
)
def test_any_query_string_is_refused_without_quoting_it(parameter: str) -> None:
    # `database` would pick another database, `password` is not masked when a URL is shown, and
    # an option asyncpg does not know raises with every connection argument in the traceback.
    url = f"postgresql+asyncpg://app:x@127.0.0.1:5435/knowledge_api_test?{parameter}={PASSWORD}"

    with pytest.raises(NotATestDatabaseError) as caught:
        require_test_database(url)

    assert "query string" in str(caught.value)
    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize("driver", ["postgresql", "postgresql+psycopg", "postgresql+psycopg2"])
def test_another_driver_is_refused_without_quoting_the_url(driver: str) -> None:
    with pytest.raises(NotATestDatabaseError) as caught:
        require_test_database(f"{driver}://app:{PASSWORD}@127.0.0.1:5435/knowledge_api_test")

    assert "postgresql+asyncpg" in str(caught.value)
    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize(
    "url", ["", "not a url", f"postgresql+asyncpg://app:x@127.0.0.1:{PASSWORD}/knowledge_api_test"]
)
def test_a_malformed_url_is_refused_without_quoting_it(url: str) -> None:
    with pytest.raises(NotATestDatabaseError) as caught:
        require_test_database(url)

    assert PASSWORD not in str(caught.value)


@pytest.mark.parametrize(
    "url",
    [
        # An unencoded @ in the password: its tail becomes part of the host.
        f"postgresql+asyncpg://app:x@{PASSWORD}@127.0.0.1:5435/knowledge_api_test",
        "postgresql+asyncpg:///knowledge_api_test",
    ],
)
def test_a_url_without_a_plain_host_is_refused_without_quoting_it(url: str) -> None:
    with pytest.raises(NotATestDatabaseError) as caught:
        require_test_database(url)

    assert "host" in str(caught.value)
    assert PASSWORD not in str(caught.value)
    problem = asyncio.run(find_test_database_problem(url))
    assert problem is not None
    assert PASSWORD not in problem


def test_a_url_that_is_not_a_test_database_is_reported_without_connecting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def must_not_connect(*args: object, **kwargs: object) -> None:
        raise AssertionError("connected to a database that is not a test database")

    monkeypatch.setattr(db_helpers, "create_async_engine", must_not_connect)
    url = f"postgresql+asyncpg://app:{PASSWORD}@127.0.0.1:5435/knowledge_api"

    problem = asyncio.run(find_test_database_problem(url))

    assert problem is not None
    assert "_test" in problem
    assert PASSWORD not in problem


def test_an_unreachable_database_is_reported_by_host_port_and_database_only() -> None:
    # Nothing listens on port 1, so the connection fails at once.
    url = f"postgresql+asyncpg://{USER}:{PASSWORD}@127.0.0.1:1/knowledge_api_test"

    problem = asyncio.run(find_test_database_problem(url))

    assert problem is not None
    assert "127.0.0.1:1/knowledge_api_test" in problem
    assert "make up" in problem
    assert PASSWORD not in problem
    assert USER not in problem


def test_an_unexpected_error_is_reported_by_type_only(monkeypatch: pytest.MonkeyPatch) -> None:
    # As asyncpg does for a connection option it does not know: the text of such an error, and
    # the traceback pytest would print for it, can quote the connection arguments.
    def raises_with_arguments(*args: object, **kwargs: object) -> None:
        raise TypeError(f"connect() got an unexpected argument, password={PASSWORD}")

    monkeypatch.setattr(db_helpers, "create_async_engine", raises_with_arguments)
    url = f"postgresql+asyncpg://app:{PASSWORD}@127.0.0.1:5435/knowledge_api_test"

    problem = asyncio.run(find_test_database_problem(url))

    assert problem is not None
    assert problem.endswith("TypeError")
    assert PASSWORD not in problem
