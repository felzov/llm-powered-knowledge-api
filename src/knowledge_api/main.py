"""Application factories.

`create_app(readiness=..., engine=..., embedder=..., limits=..., answer_model=...)`: the caller
owns what it passes and disposes of the engine. The tests use it, with fakes where they need them.

The answer model is always the abstaining fake in the served app (PLAN P4-D5): a real model is
wired in only with budgets (phase 6), so `/ask` never makes a paid call yet.

`create_app_from_settings()`: what `make run` serves (`uvicorn --factory`). It embeds with the
embedder `EMBEDDER` names: `fake` by default, whose vectors mean nothing, so `/search` over them
ranks by nothing meaningful; or `local`, the model from `make model`. Its lifespan loads that
embedder and creates the engine from settings on startup, and disposes of both on shutdown, after
the server has stopped taking requests. A local model that is not there stops the startup.
Creating the engine does not connect: the app starts while PostgreSQL is down, and `/ready`
answers 503 until it is reachable. A failure during startup is logged by the
server with its message; the lifespan handles settings only, never request data.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Self

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.api import ask, documents, health, search
from knowledge_api.api.dependencies import ReadinessProbe
from knowledge_api.api.errors import register_error_handlers
from knowledge_api.api.request_log import RequestLogMiddleware
from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.providers.fakes import AbstainingAnswerModel, FakeEmbedder
from knowledge_api.providers.local_embedder import LocalEmbedder, load_local_embedder
from knowledge_api.providers.protocols import AnswerModel, Embedder
from knowledge_api.services.ask import AskService
from knowledge_api.services.auth import Authenticator
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.readiness import DatabaseReadiness
from knowledge_api.services.search import SearchService

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]


@dataclass(frozen=True, slots=True)
class Limits:
    """The request caps from settings that the app's services need."""

    max_document_bytes: int
    chunk_max_chars: int
    max_chunks_per_document: int
    ask_min_score: float
    ask_top_k: int

    @classmethod
    def of(cls, settings: Settings) -> Self:
        return cls(
            max_document_bytes=settings.max_document_bytes,
            chunk_max_chars=settings.chunk_max_chars,
            max_chunks_per_document=settings.max_chunks_per_document,
            ask_min_score=settings.ask_min_score,
            ask_top_k=settings.ask_top_k,
        )


_APP_LOGGER = "knowledge_api"
logger = logging.getLogger(__name__)
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def create_app(
    *,
    readiness: ReadinessProbe,
    engine: AsyncEngine,
    embedder: Embedder,
    limits: Limits,
    answer_model: AnswerModel | None = None,
) -> FastAPI:
    app = _new_app(lifespan=None)
    model = AbstainingAnswerModel() if answer_model is None else answer_model
    _set_state(app, readiness, engine, embedder, limits, model)
    return app


def create_app_from_settings(settings: Settings | None = None) -> FastAPI:
    # Read when uvicorn calls the factory, not at import, so a bad setting fails the start.
    resolved = settings if settings is not None else Settings()
    _configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Loaded first: a missing model fails the start before anything else exists.
        embedder = _make_embedder(resolved)
        engine = make_engine(resolved)
        _set_state(
            app,
            DatabaseReadiness(engine, timeout_s=resolved.ready_timeout_s),
            engine,
            embedder,
            Limits.of(resolved),
            AbstainingAnswerModel(),
        )
        logger.warning("answering with the abstaining fake model: /ask never answers yet")
        try:
            yield
        finally:
            # Closes the pooled connections; the requests in flight have finished by now.
            await engine.dispose()
            if isinstance(embedder, LocalEmbedder):
                embedder.close()

    return _new_app(lifespan)


def _make_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "local":
        local = load_local_embedder(settings.model_cache_dir, timeout_s=settings.embed_timeout_s)
        logger.info("embedding with %s (%d dimensions)", local.model_id, local.dimension)
        return local
    logger.warning("embedding with the fake embedder: search results are not ranked by meaning")
    return FakeEmbedder()


def _set_state(
    app: FastAPI,
    readiness: ReadinessProbe,
    engine: AsyncEngine,
    embedder: Embedder,
    limits: Limits,
    answer_model: AnswerModel,
) -> None:
    # What the dependencies in `api/dependencies.py` read. The services share the one engine.
    app.state.readiness = readiness
    app.state.max_document_bytes = limits.max_document_bytes
    app.state.authenticator = Authenticator(engine)
    app.state.documents = DocumentService(
        engine,
        embedder,
        chunk_max_chars=limits.chunk_max_chars,
        max_chunks_per_document=limits.max_chunks_per_document,
    )
    app.state.search = SearchService(engine, embedder)
    # The same model for every caller, without a budget: the served model never makes a paid
    # call (`AbstainingAnswerModel`) until S5 composes retry and budget around the real one.
    app.state.ask = AskService(
        engine, embedder, lambda principal: answer_model, min_score=limits.ask_min_score
    )
    app.state.ask_top_k = limits.ask_top_k


def _new_app(lifespan: Lifespan | None) -> FastAPI:
    # No redirect from `/health/` to `/health`: its `Location` header would repeat the query
    # string as sent. A path with a stray slash is an unknown route like any other.
    app = FastAPI(title="llm-powered-knowledge-api", lifespan=lifespan, redirect_slashes=False)
    register_error_handlers(app)
    app.add_middleware(RequestLogMiddleware)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
    app.include_router(ask.router)
    return app


def _configure_logging(level: str) -> None:
    """Send this application's log lines to stderr.

    Uvicorn configures only its own loggers, so without a handler here INFO lines (the access
    line) would be dropped. Only the `knowledge_api` logger is touched, never the root logger.
    """
    logger = logging.getLogger(_APP_LOGGER)
    logger.setLevel(level)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
