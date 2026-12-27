"""The served app says at startup how many chunks its embedding model cannot find."""

import asyncio
import logging
from collections.abc import Callable

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services import coverage
from knowledge_api.services.coverage import warn_of_missing_vectors
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import run_api
from tests.integration.conftest import run_with_engine
from tests.integration.test_reindex import FIRST, B, count, model_b, store
from tests.integration.test_update import WAIT_S


def store_with_b(settings: Settings) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)

    run_api(settings, scenario, embedder=model_b())


def test_the_served_app_warns_of_chunks_without_a_vector_for_its_model(
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
    app_logger_restored: None,
) -> None:
    settings = db_settings_for()
    store_with_b(settings)
    app = main.create_app_from_settings(settings)

    async def scenario() -> None:
        async with app.router.lifespan_context(app), asyncio.timeout(WAIT_S):
            while "have no vector for" not in caplog.text:
                await asyncio.sleep(0.02)

    with caplog.at_level(logging.WARNING, logger=coverage.logger.name):
        asyncio.run(scenario())

    [record] = [r for r in caplog.records if r.name == coverage.logger.name]
    assert record.levelno == logging.WARNING
    model_id = FakeEmbedder().model_id
    assert f"{count(FIRST)} chunk(s) have no vector for {model_id}" in record.getMessage()
    assert "make reindex" in record.getMessage()


def test_nothing_is_said_when_no_chunk_is_missing(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    settings = db_settings_for()
    store_with_b(settings)

    with caplog.at_level(logging.DEBUG, logger=coverage.logger.name):
        run_with_engine(settings, lambda engine: warn_of_missing_vectors(engine, B))

    assert [r for r in caplog.records if r.name == coverage.logger.name] == []
