"""The real application against the real database, for tests that go through HTTP.

Every scenario starts from freshly migrated, empty tables. The application commits through its
own connections, so there is no transaction to roll back: the next scenario's down and up is the
clean-up.
"""

import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from typing import Final

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.main import Limits, create_app
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.protocols import AnswerModel, Embedder
from knowledge_api.services.readiness import DatabaseReadiness
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

READY_TIMEOUT_S = 5.0


def run_api[T](
    settings: Settings,
    scenario: Callable[[httpx.AsyncClient, AsyncEngine, FastAPI], Awaitable[T]],
    *,
    fresh: bool = True,
    embedder: Embedder | None = None,
    answer_model: AnswerModel | None = None,
) -> T:
    """Run `scenario` with a client for the real app on `engine`.

    Migrates down and up first, unless `fresh` is false: then the rows of an earlier step of
    the same test are kept. The app embeds with `embedder`, a new `FakeEmbedder` by default, and
    answers with `answer_model`, the app's own abstaining fake by default.
    """

    async def body(engine: AsyncEngine) -> T:
        if fresh:
            await migrate(engine, "down", "base")
            await migrate(engine, "up", "head")
        app = create_app(
            readiness=DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S),
            engine=engine,
            embedder=embedder if embedder is not None else FakeEmbedder(),
            limits=Limits.of(settings),
            answer_model=answer_model,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await scenario(client, engine, app)

    return run_with_engine(settings, body)


_CAPTURE_PROBE = "capture-probe-debug-line"


class _SeenResultRows(logging.Filter):
    """Notes what SQLAlchemy logs at DEBUG, before the engine's own filter drops it."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[str] = []

    def filter(self, record: logging.LogRecord) -> bool:
        if record.levelno <= logging.DEBUG:
            self.rows.append(record.getMessage())
        return True


@contextmanager
def capturing_all_logs(caplog: pytest.LogCaptureFixture) -> Iterator[list[str]]:
    """Capture every logger at DEBUG, SQLAlchemy's included.

    Enter it before the engine exists: an engine decides when it is created what it logs.
    SQLAlchemy pins its own logger to WARNING on import, so it is named separately. At DEBUG
    it prints every result row; the engine's filter is what keeps them out of the log.

    Yields the result rows SQLAlchemy tried to log, seen by a filter placed before the
    engine's. A test that asserts a value is absent from the log should first find it there:
    otherwise the log could not have held it, and its absence proves nothing.

    The order matters. Each `at_level` also sets the level of the capturing handler, so the
    root one must come last or DEBUG records of other loggers are dropped.
    """
    engine_logger = logging.getLogger("sqlalchemy.engine.Engine")
    seen = _SeenResultRows()
    engine_logger.filters.insert(0, seen)
    try:
        with (
            caplog.at_level(logging.DEBUG, logger="sqlalchemy.engine"),
            caplog.at_level(logging.DEBUG),
        ):
            logging.getLogger("knowledge_api.capture_probe").debug(_CAPTURE_PROBE)
            yield seen.rows
    finally:
        engine_logger.removeFilter(seen)


# The test's own HTTP client (`httpx` and its transport `httpcore`), by top-level logger name.
TEST_CLIENT_LOGGERS: Final = frozenset({"httpx", "httpcore"})


def is_test_client_record(record: logging.LogRecord) -> bool:
    return record.name.split(".", 1)[0] in TEST_CLIENT_LOGGERS


def captured_log_text(caplog: pytest.LogCaptureFixture) -> str:
    """Everything captured, except the test's own HTTP client, which logs the URLs it requests.

    The client is left out by its exact top-level logger names (`TEST_CLIENT_LOGGERS`): the
    provider SDK's client logs as `httpx2` and `httpcore2.*`, and those lines stay in.

    Fails unless a DEBUG line of the application's logger tree was captured: an assertion that
    a secret is absent means nothing if the log could not have held it.
    """
    text = "\n".join(
        logging.Formatter().format(record)
        for record in caplog.records
        if not is_test_client_record(record)
    )
    assert _CAPTURE_PROBE in text, "DEBUG records were not captured"
    return text


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}
