"""Application factories.

`create_app(readiness=..., engine=..., embedder=..., limits=...)`: the caller owns what it passes
and disposes of the engine. The tests use it, with fakes where they need them.

`create_app_from_settings()`: what `make run` serves (`uvicorn --factory`). It embeds with the
fake embedder until a real one is configured: uploads are chunked and embedded, but vectors of
the fake mean nothing, so `/search` over them ranks by nothing meaningful. Its lifespan creates
the engine from settings on startup and disposes of it on shutdown, after the server has stopped
taking requests. Creating the engine does not connect: the app starts while PostgreSQL is down,
and `/ready` answers 503 until it is reachable. A failure during startup is logged by the
server with its message; the lifespan handles settings only, never request data.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import Self

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.api import documents, health, search
from knowledge_api.api.dependencies import ReadinessProbe
from knowledge_api.api.errors import register_error_handlers
from knowledge_api.api.request_log import RequestLogMiddleware
from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.protocols import Embedder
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

    @classmethod
    def of(cls, settings: Settings) -> Self:
        return cls(
            max_document_bytes=settings.max_document_bytes,
            chunk_max_chars=settings.chunk_max_chars,
            max_chunks_per_document=settings.max_chunks_per_document,
        )


_APP_LOGGER = "knowledge_api"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def create_app(
    *, readiness: ReadinessProbe, engine: AsyncEngine, embedder: Embedder, limits: Limits
) -> FastAPI:
    app = _new_app(lifespan=None)
    _set_state(app, readiness, engine, embedder, limits)
    return app


def create_app_from_settings(settings: Settings | None = None) -> FastAPI:
    # Read when uvicorn calls the factory, not at import, so a bad setting fails the start.
    resolved = settings if settings is not None else Settings()
    _configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(resolved)
        _set_state(
            app,
            DatabaseReadiness(engine, timeout_s=resolved.ready_timeout_s),
            engine,
            FakeEmbedder(),
            Limits.of(resolved),
        )
        try:
            yield
        finally:
            # Closes the pooled connections; the requests in flight have finished by now.
            await engine.dispose()

    return _new_app(lifespan)


def _set_state(
    app: FastAPI,
    readiness: ReadinessProbe,
    engine: AsyncEngine,
    embedder: Embedder,
    limits: Limits,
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


def _new_app(lifespan: Lifespan | None) -> FastAPI:
    # No redirect from `/health/` to `/health`: its `Location` header would repeat the query
    # string as sent. A path with a stray slash is an unknown route like any other.
    app = FastAPI(title="llm-powered-knowledge-api", lifespan=lifespan, redirect_slashes=False)
    register_error_handlers(app)
    app.add_middleware(RequestLogMiddleware)
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(search.router)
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
