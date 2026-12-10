"""`/health`, `/ready` and the lifespan of the app that `make run` serves."""

import asyncio
import logging

import httpx
import pytest

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.domain.errors import ErrorCode
from knowledge_api.main import create_app_from_settings
from tests.api.helpers import (
    NO_DATABASE,
    FakeReadiness,
    app_log_text,
    assert_is_envelope,
    make_app,
    send,
)

CAUSE = "migration_mismatch"
# Appears only in an exception message: never in a response or a log line.
MARKER = "zz-MARKER-41d7"


def test_health_answers_200() -> None:
    response = send(make_app(), "GET", "/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_health_answers_200_while_not_ready_and_does_not_run_the_check() -> None:
    # Liveness must not depend on the database, or an outage would get a healthy process
    # restarted.
    readiness = FakeReadiness(cause=CAUSE)

    response = send(make_app(readiness), "GET", "/health")

    assert response.status_code == 200
    assert readiness.calls == 0


def test_ready_answers_200_when_the_check_passes() -> None:
    response = send(make_app(FakeReadiness()), "GET", "/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready"}


def test_not_ready_answers_503_and_logs_the_cause_without_returning_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="knowledge_api.api.health"):
        response = send(make_app(FakeReadiness(cause=CAUSE)), "GET", "/ready")

    assert response.status_code == 503
    assert_is_envelope(response, ErrorCode.NOT_READY)
    assert CAUSE not in response.text
    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert CAUSE in record.getMessage()


def test_a_failing_check_answers_503_and_logs_its_type_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    readiness = FakeReadiness(raises=RuntimeError(f"driver said {MARKER}"))

    with caplog.at_level(logging.DEBUG):
        response = send(make_app(readiness), "GET", "/ready")

    assert response.status_code == 503
    assert_is_envelope(response, ErrorCode.NOT_READY)
    (record,) = [r for r in caplog.records if r.name == "knowledge_api.api.health"]
    assert record.levelno == logging.ERROR
    # Enough to find the bug: the exception type and where it was raised.
    assert "unexpected:RuntimeError" in record.getMessage()
    assert "in unready_cause" in record.getMessage()
    assert MARKER not in app_log_text(caplog)
    assert MARKER not in response.text


def test_the_served_app_takes_its_document_size_cap_from_settings() -> None:
    app = create_app_from_settings(
        Settings(_env_file=None, database_url=NO_DATABASE, max_document_bytes=7)
    )

    async def scenario() -> int:
        async with app.router.lifespan_context(app):
            return int(app.state.max_document_bytes)

    assert asyncio.run(scenario()) == 7


def test_the_served_app_starts_without_a_database_and_reports_not_ready(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Nothing listens on port 1: the lifespan must not connect, liveness must not care, and
    # readiness must say 503 instead of failing.
    app = create_app_from_settings(Settings(_env_file=None, database_url=NO_DATABASE))

    async def scenario() -> tuple[httpx.Response, httpx.Response]:
        async with app.router.lifespan_context(app):
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.get("/health"), await client.get("/ready")

    with caplog.at_level(logging.WARNING, logger="knowledge_api.api.health"):
        health, ready = asyncio.run(scenario())

    assert health.status_code == 200
    assert ready.status_code == 503
    assert_is_envelope(ready, ErrorCode.NOT_READY)
    assert "not ready: db_unavailable" in caplog.text


class RecordingEngine:
    """Stands in for the engine: the lifespan only creates it and disposes of it."""

    def __init__(self) -> None:
        self.disposed = 0

    async def dispose(self) -> None:
        self.disposed += 1


@pytest.mark.parametrize("body_fails", [False, True])
def test_the_lifespan_disposes_of_the_engine_even_when_the_app_fails(
    body_fails: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = RecordingEngine()
    monkeypatch.setattr(main, "make_engine", lambda settings: engine)
    app = create_app_from_settings(Settings(_env_file=None, database_url=NO_DATABASE))

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            assert engine.disposed == 0
            if body_fails:
                raise RuntimeError("the server failed while running")

    if body_fails:
        with pytest.raises(RuntimeError):
            asyncio.run(scenario())
    else:
        asyncio.run(scenario())

    assert engine.disposed == 1


def test_the_served_app_logs_at_the_configured_level_through_one_handler() -> None:
    # Uvicorn sets up only its own loggers: without a handler here the access line is dropped.
    logger = logging.getLogger("knowledge_api")
    logger.handlers.clear()
    settings = Settings(_env_file=None, database_url=NO_DATABASE, log_level="WARNING")

    create_app_from_settings(settings)
    create_app_from_settings(settings)

    assert logger.level == logging.WARNING
    assert len(logger.handlers) == 1
    assert isinstance(logger.handlers[0], logging.StreamHandler)
