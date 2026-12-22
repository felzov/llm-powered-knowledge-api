"""Fixtures for tests against a real PostgreSQL (`make up`).

Database tests use only the database named by `TEST_DATABASE_URL`, which must end in `_test`.

The tests are plain functions that run one coroutine with `asyncio.run`: an async engine belongs
to the event loop that created it, so each test makes its own engine and disposes of it
(`run_with_engine`).
"""

import asyncio
import logging
import os
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from tests.integration.db_helpers import find_test_database_problem

_HERE = Path(__file__).parent


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    # A module-level `pytestmark` in a conftest is not applied to test modules, so the marker is
    # added here: every test in this directory is an integration test, and `make test` skips it.
    for item in items:
        if _HERE in item.path.parents:
            item.add_marker(pytest.mark.integration)


@pytest.fixture(scope="session")
def test_database_url() -> SecretStr:
    """`TEST_DATABASE_URL`, checked to be a reachable database whose name ends in `_test`.

    Fails, not skips: a CI job that silently skips its database tests would look green. Returned
    as a SecretStr: pytest prints a failing test's arguments, and the URL holds the password.
    Every failure is raised with `pytrace=False`, so pytest prints only the message, which
    names host, port and database but never the user or password.
    """
    url = os.environ.get("TEST_DATABASE_URL")
    if not url:
        pytest.fail(
            "TEST_DATABASE_URL is not set; run `make up` and `make test-integration`", pytrace=False
        )
    problem = asyncio.run(find_test_database_problem(url))
    if problem is not None:
        pytest.fail(problem, pytrace=False)
    return SecretStr(url)


@pytest.fixture
def db_settings_for(test_database_url: SecretStr) -> Callable[..., Settings]:
    def make(**overrides: Any) -> Settings:
        values: dict[str, Any] = {"database_url": test_database_url, **overrides}
        return Settings(_env_file=None, **values)

    return make


def run_with_engine[T](settings: Settings, body: Callable[[AsyncEngine], Awaitable[T]]) -> T:
    """Run `body` with the application's engine (`make_engine`) in a fresh event loop."""

    async def scenario() -> T:
        engine = make_engine(settings)
        try:
            return await body(engine)
        finally:
            await engine.dispose()

    return asyncio.run(scenario())


@pytest.fixture
def app_logger_restored() -> Iterator[None]:
    """For a test that builds the served app: it sets its logger's level and adds a handler."""
    app_logger = logging.getLogger("knowledge_api")
    level, handlers = app_logger.level, list(app_logger.handlers)
    try:
        yield
    finally:
        app_logger.setLevel(level)
        app_logger.handlers[:] = handlers
