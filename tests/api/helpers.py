"""A fake readiness check and an in-process client for the API tests.

Requests go through httpx's `ASGITransport`, which does not run the app's lifespan: the app from
`make_app` needs none.
"""

import asyncio
import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.main import Limits, create_app
from knowledge_api.providers.fakes import FakeEmbedder

# Nothing listens on port 1, so a connection is refused at once. Creating an engine does not
# connect: the tests in this directory never reach a database.
NO_DATABASE = SecretStr("postgresql+asyncpg://nobody:unused@127.0.0.1:1/no_database_test")


class FakeReadiness:
    """A readiness check that answers `cause`, or raises `raises`."""

    def __init__(self, cause: str | None = None, raises: Exception | None = None) -> None:
        self.cause = cause
        self.raises = raises
        self.calls = 0

    async def unready_cause(self) -> str | None:
        self.calls += 1
        if self.raises is not None:
            raise self.raises
        return self.cause


def make_app(readiness: FakeReadiness | None = None) -> FastAPI:
    settings = Settings(_env_file=None, database_url=NO_DATABASE)
    engine = make_engine(settings)
    return create_app(
        readiness=readiness if readiness is not None else FakeReadiness(),
        engine=engine,
        embedder=FakeEmbedder(),
        limits=Limits.of(settings),
    )


def send(app: FastAPI, method: str, path: str, **kwargs: Any) -> httpx.Response:
    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(request())


def app_log_text(caplog: pytest.LogCaptureFixture) -> str:
    """Everything the application logged, as a handler would write it.

    Records are formatted in full, so a traceback attached to one (`logger.exception`,
    `exc_info=True`) is part of the text: it ends with the exception's message. The application
    never attaches one, which is asserted here. The test's own HTTP client is left out: it logs
    each URL it requests.
    """
    formatter = logging.Formatter()
    # By exact top-level name: `httpx2` (the provider SDK's client) is not the test's client.
    records = [r for r in caplog.records if r.name.split(".", 1)[0] not in ("httpx", "httpcore")]
    for record in records:
        assert record.exc_info is None, f"{record.name} logged a traceback with its message"
    return "\n".join(formatter.format(record) for record in records)


def assert_is_envelope(response: httpx.Response, code: ErrorCode) -> None:
    """The body is exactly the fixed envelope for `code`: no other field, no other text."""
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"error": {"code": code.value, "message": MESSAGES[code]}}
