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

from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.main import create_app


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
    return create_app(readiness=readiness if readiness is not None else FakeReadiness())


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
    records = [r for r in caplog.records if not r.name.startswith(("httpx", "httpcore"))]
    for record in records:
        assert record.exc_info is None, f"{record.name} logged a traceback with its message"
    return "\n".join(formatter.format(record) for record in records)


def assert_is_envelope(response: httpx.Response, code: ErrorCode) -> None:
    """The body is exactly the fixed envelope for `code`: no other field, no other text."""
    assert response.headers["content-type"] == "application/json"
    assert response.json() == {"error": {"code": code.value, "message": MESSAGES[code]}}
