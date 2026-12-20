"""Which embedder and answer model the served app starts with, and that a missing local model
stops the start."""

import asyncio
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.domain.principal import Principal
from knowledge_api.main import create_app_from_settings
from knowledge_api.providers.errors import ProviderUnavailableError
from knowledge_api.providers.fakes import AbstainingAnswerModel, FakeEmbedder
from knowledge_api.providers.local_embedder import LocalEmbedder, ModelNotAvailableError
from tests.api.helpers import NO_DATABASE
from tests.unit.test_local_embedder import StubModel


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, database_url=NO_DATABASE, **values)


def embedder_of(app: Any) -> Any:
    # Every service holds the one embedder the lifespan chose.
    assert app.state.documents._embedder is app.state.search._embedder
    assert app.state.ask._embedder is app.state.search._embedder
    return app.state.search._embedder


def test_by_default_the_app_embeds_with_the_fake_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = create_app_from_settings(settings())

    async def scenario() -> Any:
        async with app.router.lifespan_context(app):
            return embedder_of(app)

    with caplog.at_level(logging.INFO, logger="knowledge_api"):
        embedder = asyncio.run(scenario())

    assert isinstance(embedder, FakeEmbedder)
    assert "fake embedder: search results are not ranked by meaning" in caplog.text


def test_a_missing_local_model_stops_the_start_before_the_engine_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engines: list[Settings] = []
    monkeypatch.setattr(main, "make_engine", lambda s: engines.append(s))
    app = create_app_from_settings(settings(embedder="local", model_cache_dir=tmp_path))

    async def scenario() -> None:
        async with app.router.lifespan_context(app):
            pytest.fail("the app started without its model")

    with pytest.raises(ModelNotAvailableError, match="make model"):
        asyncio.run(scenario())
    assert engines == []


def test_the_local_embedder_is_used_and_closed_with_the_app(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    loaded: list[tuple[Path, float]] = []

    def load(cache_dir: Path, *, timeout_s: float) -> LocalEmbedder:
        loaded.append((cache_dir, timeout_s))
        return LocalEmbedder(StubModel(), timeout_s=timeout_s)

    monkeypatch.setattr(main, "load_local_embedder", load)
    app = create_app_from_settings(
        settings(embedder="local", model_cache_dir=tmp_path, embed_timeout_s=12)
    )

    async def scenario() -> tuple[Any, int]:
        async with app.router.lifespan_context(app):
            embedder = embedder_of(app)
            vector = await embedder.embed_query("q")
        return embedder, len(vector)

    with caplog.at_level(logging.INFO, logger="knowledge_api"):
        embedder, size = asyncio.run(scenario())

    assert loaded == [(tmp_path, 12)]
    assert size == 384
    assert "embedding with BAAI/bge-small-en-v1.5 (384 dimensions)" in caplog.text
    # Closed on shutdown: its thread takes no more work.
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(embedder.embed_query("q"))


def test_the_served_app_answers_with_the_abstaining_model_and_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # P4-D5: until budgets exist (phase 6), nothing the served app does can make a paid call.
    app = create_app_from_settings(settings(ask_min_score=0.7, ask_top_k=3))

    async def scenario() -> Any:
        async with app.router.lifespan_context(app):
            return app.state.ask, app.state.ask_top_k

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        service, top_k = asyncio.run(scenario())

    # Whatever caller asks, the model built for the request is the abstaining fake.
    caller = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))
    assert type(service._model_for(caller)) is AbstainingAnswerModel
    assert (service._min_score, top_k) == (0.7, 3)
    assert "answering with the abstaining fake model: /ask never answers yet" in caplog.text
