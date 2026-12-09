"""The real application against the real database, for tests that go through HTTP.

Every scenario starts from freshly migrated, empty tables. The application commits through its
own connections, so there is no transaction to roll back: the next scenario's down and up is the
clean-up.
"""

import logging
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.main import create_app
from knowledge_api.services.readiness import DatabaseReadiness
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

READY_TIMEOUT_S = 5.0


def run_api[T](
    settings: Settings,
    scenario: Callable[[httpx.AsyncClient, AsyncEngine, FastAPI], Awaitable[T]],
    *,
    fresh: bool = True,
) -> T:
    """Run `scenario` with a client for the real app on `engine`.

    Migrates down and up first, unless `fresh` is false: then the rows of an earlier step of
    the same test are kept.
    """

    async def body(engine: AsyncEngine) -> T:
        if fresh:
            await migrate(engine, "down", "base")
            await migrate(engine, "up", "head")
        app = create_app(
            readiness=DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S),
            engine=engine,
            max_document_bytes=settings.max_document_bytes,
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await scenario(client, engine, app)

    return run_with_engine(settings, body)


_CAPTURE_PROBE = "capture-probe-debug-line"


@contextmanager
def capturing_all_logs(caplog: pytest.LogCaptureFixture) -> Iterator[None]:
    """Capture every logger at DEBUG, and SQLAlchemy's statements with their parameters.

    Enter it before the engine exists: an engine decides when it is created what it logs.
    SQLAlchemy pins its own logger to WARNING on import, so it is named separately, at INFO:
    at DEBUG it prints every result row, which nothing in the application can hide.

    The order matters. Each `at_level` also sets the level of the capturing handler, so the
    DEBUG one must come last or every DEBUG record is dropped.
    """
    with (
        caplog.at_level(logging.INFO, logger="sqlalchemy.engine"),
        caplog.at_level(logging.DEBUG),
    ):
        logging.getLogger("knowledge_api.capture_probe").debug(_CAPTURE_PROBE)
        yield


def captured_log_text(caplog: pytest.LogCaptureFixture) -> str:
    """Everything captured, except the test's own HTTP client, which logs the URLs it requests.

    Fails unless a DEBUG line of the application's logger tree was captured: an assertion that
    a secret is absent means nothing if the log could not have held it.
    """
    text = "\n".join(
        logging.Formatter().format(record)
        for record in caplog.records
        if not record.name.startswith(("httpx", "httpcore"))
    )
    assert _CAPTURE_PROBE in text, "DEBUG records were not captured"
    return text


def bearer(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}
