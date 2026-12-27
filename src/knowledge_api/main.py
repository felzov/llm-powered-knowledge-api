"""Application factories.

`create_app(readiness=..., engine=..., embedder=..., limits=..., answer_model=...)`: the caller
owns what it passes and disposes of the engine. The tests use it, with fakes where they need them.

`create_app` answers with the model it is given (the abstaining fake by default), the same for
every caller and without a budget: the tests pass the fakes they need.

`create_app_from_settings()`: what `make run` serves (`uvicorn --factory`). It embeds with the
embedder `EMBEDDER` names: `fake` by default, whose vectors mean nothing, so `/search` over them
ranks by nothing meaningful; or `local`, the model from `make model`. Its lifespan loads that
embedder and creates the engine from settings on startup, and disposes of both on shutdown, after
the server has stopped taking requests. A local model that is not there stops the startup.

It answers with the model `ANSWER_MODEL` names: `fake` by default, which always abstains and
costs nothing; or `anthropic`, built once at startup and composed per caller as
`RetryingAnswerModel(BudgetedAnswerModel(adapter))` (ADR 0005): every attempt reserves against
the caller's tenant budget and settles after. Missing credentials, or retry limits the adapter's
timeout does not fit, stop the startup with a fixed message. On shutdown, settlements still
running are waited for (`drain_settlements`) before the engine is disposed.
The start does not wait for the database: the app starts while PostgreSQL is down, and `/ready`
answers 503 until it is reachable. Beside the running app, one count of the chunks without a
vector for the embedding model in use is made and logged as a warning if there are any. A
failure during startup is logged by the server with its message; the lifespan handles settings
only, never request data.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Self

from fastapi import FastAPI
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.api import ask, documents, health, search
from knowledge_api.api.dependencies import ReadinessProbe
from knowledge_api.api.errors import register_error_handlers
from knowledge_api.api.request_log import RequestLogMiddleware
from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.domain.cost import TokenPrices
from knowledge_api.domain.principal import Principal
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.errors import ProviderUnavailableError
from knowledge_api.providers.fakes import AbstainingAnswerModel, FakeEmbedder
from knowledge_api.providers.local_embedder import LocalEmbedder, load_local_embedder
from knowledge_api.providers.protocols import AnswerModel, Embedder
from knowledge_api.providers.retrying import RetryingAnswerModel, check_limits
from knowledge_api.services.ask import AskService
from knowledge_api.services.auth import Authenticator
from knowledge_api.services.budget import (
    DB_TIME_MARGIN_S,
    BudgetedAnswerModel,
    drain_settlements,
)
from knowledge_api.services.coverage import warn_of_missing_vectors
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.readiness import DatabaseReadiness
from knowledge_api.services.search import SearchService

type Lifespan = Callable[[FastAPI], AbstractAsyncContextManager[None]]
type ModelFor = Callable[[Principal], AnswerModel]


class AnswerModelNotAvailableError(RuntimeError):
    """`ANSWER_MODEL=anthropic` but no usable credentials: the app does not start."""

    def __init__(self) -> None:
        super().__init__(
            "ANSWER_MODEL=anthropic needs credentials: ant auth login, or ANTHROPIC_API_KEY"
        )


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
    _set_state(app, readiness, engine, embedder, limits, lambda principal: model)
    return app


def create_app_from_settings(settings: Settings | None = None) -> FastAPI:
    # Read when uvicorn calls the factory, not at import, so a bad setting fails the start.
    resolved = settings if settings is not None else Settings()
    _configure_logging(resolved.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Closed in reverse order on the way out, also when a later step fails the start.
        async with AsyncExitStack() as stack:
            # First: missing credentials or limits that do not fit fail the start at once.
            adapter = _make_adapter(resolved)
            if adapter is not None:
                stack.push_async_callback(adapter.aclose)
            # A missing local model fails the start before the engine exists.
            embedder = _make_embedder(resolved)
            if isinstance(embedder, LocalEmbedder):
                stack.callback(embedder.close)
            engine = make_engine(resolved)
            # Closes the pooled connections; the requests in flight have finished by now.
            stack.push_async_callback(engine.dispose)
            if adapter is not None:
                # Settlements of cancelled calls may still be running: before the engine goes.
                stack.push_async_callback(drain_settlements)
            _set_state(
                app,
                DatabaseReadiness(engine, timeout_s=resolved.ready_timeout_s),
                engine,
                embedder,
                Limits.of(resolved),
                _model_for(resolved, engine, adapter),
            )
            # Not waited for: a slow or unreachable database must not hold up the start.
            counting = asyncio.create_task(warn_of_missing_vectors(engine, embedder.model_id))
            stack.push_async_callback(_cancel, counting)
            yield

    return _new_app(lifespan)


async def _cancel(task: asyncio.Task[None]) -> None:
    """Stop `task` if it still runs, and wait until it has let go of its connection."""
    task.cancel()
    await asyncio.wait([task])


def _make_adapter(settings: Settings) -> anthropic_model.AnthropicAnswerModel | None:
    if settings.answer_model == "fake":
        logger.warning("answering with the abstaining fake model: /ask never answers")
        return None
    check_limits(
        max_attempts=settings.ask_max_attempts,
        deadline_s=settings.ask_deadline_s,
        attempt_timeout_s=_ATTEMPT_TIMEOUT_S,
    )
    try:
        adapter = anthropic_model.AnthropicAnswerModel()
    except ProviderUnavailableError:
        # The adapter has logged which kind of credentials problem it was.
        raise AnswerModelNotAvailableError() from None
    logger.info(
        "answering with %s: up to %d attempts within %.0f s, each reserved against the "
        "caller's tenant budget",
        adapter.model_id,
        settings.ask_max_attempts,
        settings.ask_deadline_s,
    )
    return adapter


# One attempt as the retry wrapper sees it: the adapter's own limit, and the reserve and the
# settlement around it (decided 2026-12-20).
_ATTEMPT_TIMEOUT_S = anthropic_model.TIMEOUT_S + DB_TIME_MARGIN_S
_PRICES = TokenPrices.from_usd_per_mtok(
    anthropic_model.PRICE_IN_PER_MTOK, anthropic_model.PRICE_OUT_PER_MTOK
)


def _model_for(
    settings: Settings,
    engine: AsyncEngine,
    adapter: anthropic_model.AnthropicAnswerModel | None,
) -> ModelFor:
    """The model each request answers with: retry around budget around the adapter."""
    if adapter is None:
        fake = AbstainingAnswerModel()
        return lambda principal: fake

    def model_for(principal: Principal) -> AnswerModel:
        return RetryingAnswerModel(
            BudgetedAnswerModel(
                adapter,
                engine,
                tenant_id=principal.tenant_id,
                principal_id=principal.id,
                prices=_PRICES,
                max_tokens=anthropic_model.MAX_TOKENS,
                clock=lambda: datetime.now(UTC),
            ),
            max_attempts=settings.ask_max_attempts,
            deadline_s=settings.ask_deadline_s,
            attempt_timeout_s=_ATTEMPT_TIMEOUT_S,
        )

    return model_for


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
    model_for: ModelFor,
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
    app.state.ask = AskService(engine, embedder, model_for, min_score=limits.ask_min_score)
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
