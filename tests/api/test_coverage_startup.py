"""The startup count of chunks without a vector never holds up or breaks the app."""

import asyncio
import logging

import pytest
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.main import create_app_from_settings
from knowledge_api.services import coverage
from knowledge_api.services.coverage import warn_of_missing_vectors
from tests.api.helpers import NO_DATABASE

SETTINGS = Settings(_env_file=None, database_url=NO_DATABASE)


def test_a_count_that_never_ends_holds_up_neither_the_start_nor_the_shutdown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    async def hang(engine: AsyncEngine, model_id: str) -> None:
        events.append("counting")
        try:
            await asyncio.Event().wait()
        finally:
            events.append("stopped")

    class Engine:
        async def dispose(self) -> None:
            events.append("disposed")

    monkeypatch.setattr(main, "warn_of_missing_vectors", hang)
    monkeypatch.setattr(main, "make_engine", lambda settings: Engine())
    app = create_app_from_settings(SETTINGS)

    async def scenario() -> None:
        async with asyncio.timeout(5), app.router.lifespan_context(app):
            events.append("started")
            await asyncio.sleep(0)

    asyncio.run(scenario())

    # Stopped before the engine it uses is disposed of.
    assert events == ["started", "counting", "stopped", "disposed"]


def test_a_count_that_fails_is_logged_by_type_and_not_raised(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        engine = make_engine(SETTINGS)
        try:
            await warn_of_missing_vectors(engine, "some-model")
        finally:
            await engine.dispose()

    with caplog.at_level(logging.WARNING, logger=coverage.logger.name):
        asyncio.run(scenario())

    [record] = [r for r in caplog.records if r.name == coverage.logger.name]
    assert record.levelno == logging.WARNING
    assert "could not count which chunk(s) have no vector for some-model (" in record.getMessage()
    assert "run `make reindex` with the same EMBEDDER" in record.getMessage()
    assert "127.0.0.1" not in record.getMessage()
    assert record.exc_info is None
