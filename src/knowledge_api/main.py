"""Application factories.

`create_app(readiness=...)`: the caller owns what it passes. The tests use it with fakes.

`create_app_from_settings()`: what `make run` serves (`uvicorn --factory`). Its lifespan creates
the engine from settings on startup and disposes of it on shutdown, after the server has stopped
taking requests. Creating the engine does not connect: the app starts while PostgreSQL is down,
and `/ready` answers 503 until it is reachable. A failure during startup is logged by the
server with its message; the lifespan handles settings only, never request data.
"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager

from fastapi import FastAPI

from knowledge_api.api import health
from knowledge_api.api.dependencies import ReadinessProbe
from knowledge_api.api.errors import register_error_handlers
from knowledge_api.api.request_log import RequestLogMiddleware
from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.services.readiness import DatabaseReadiness

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]

_APP_LOGGER = "knowledge_api"
_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s %(message)s"


def create_app(*, readiness: ReadinessProbe) -> FastAPI:
    app = _new_app(lifespan=None)
    app.state.readiness = readiness
    return app


def create_app_from_settings(settings: Settings | None = None) -> FastAPI:
    # Read when uvicorn calls the factory, not at import, so a bad setting fails the start.
    resolved = settings if settings is not None else Settings()
    _configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = make_engine(resolved)
        app.state.readiness = DatabaseReadiness(engine, timeout_s=resolved.ready_timeout_s)
        try:
            yield
        finally:
            # Closes the pooled connections; the requests in flight have finished by now.
            await engine.dispose()

    return _new_app(lifespan)


def _new_app(lifespan: Lifespan | None) -> FastAPI:
    # No redirect from `/health/` to `/health`: its `Location` header would repeat the query
    # string as sent. A path with a stray slash is an unknown route like any other.
    app = FastAPI(title="llm-powered-knowledge-api", lifespan=lifespan, redirect_slashes=False)
    register_error_handlers(app)
    app.add_middleware(RequestLogMiddleware)
    app.include_router(health.router)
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
