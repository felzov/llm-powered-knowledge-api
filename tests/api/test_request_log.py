"""The access line: method, route template, status, duration, and nothing the caller typed."""

import asyncio
import logging
import re

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import OperationalError
from starlette.requests import Request
from starlette.types import Message, Receive, Scope, Send

from knowledge_api.api.request_log import RequestLogMiddleware, ResponseIncompleteError
from knowledge_api.domain.api_keys import generate_key
from knowledge_api.domain.errors import ErrorCode
from tests.api.helpers import app_log_text, assert_is_envelope, make_app, send

SENTINEL = "SENTINEL-input-90ae"  # gitleaks:allow
ACCESS_LOGGER = "knowledge_api.access"
DURATION = r"\d+\.\dms"


def access_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.name == ACCESS_LOGGER]


def app_with_item_route() -> FastAPI:
    app = make_app()

    async def item(item_id: str) -> dict[str, str]:
        return {"item_id": item_id}

    app.add_api_route("/probe/items/{item_id}", item, methods=["GET"])
    return app


def test_a_request_logs_one_line_with_method_route_status_and_duration(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=ACCESS_LOGGER):
        send(make_app(), "GET", "/health")

    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET /health 200 {DURATION}", line)


def test_the_line_has_the_route_template_not_the_path_query_or_headers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        response = send(
            app_with_item_route(),
            "GET",
            f"/probe/items/{SENTINEL}",
            params={"q": SENTINEL},
            headers={"Authorization": f"Bearer {SENTINEL}"},
        )

    assert response.status_code == 200
    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET /probe/items/{{item_id}} 200 {DURATION}", line)
    assert SENTINEL not in app_log_text(caplog)


def test_an_unknown_path_is_logged_as_unmatched(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        send(make_app(), "GET", f"/{SENTINEL}")

    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET unmatched 404 {DURATION}", line)
    assert SENTINEL not in app_log_text(caplog)


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"])
def test_the_generated_documentation_is_served_and_logged_as_unmatched(
    path: str, caplog: pytest.LogCaptureFixture
) -> None:
    # FastAPI adds these pages itself. They are kept on purpose; this pins what is served beyond
    # the application's own routes, and that they repeat nothing the caller sent.
    with caplog.at_level(logging.DEBUG):
        response = send(make_app(), "GET", path, params={"q": SENTINEL})

    assert response.status_code == 200
    assert SENTINEL not in response.text
    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET unmatched 200 {DURATION}", line)
    assert SENTINEL not in app_log_text(caplog)


def test_an_unusual_method_is_not_logged_as_sent(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG):
        send(make_app(), "SENTINELMETHOD", "/health")

    (line,) = access_lines(caplog)
    assert line.startswith("OTHER /health 405 ")
    assert "SENTINELMETHOD" not in app_log_text(caplog)


def test_an_error_response_is_logged_with_its_status(caplog: pytest.LogCaptureFixture) -> None:
    app = make_app()

    async def crashes() -> None:
        raise RuntimeError(SENTINEL)

    app.add_api_route("/probe/crash", crashes, methods=["GET"])

    with caplog.at_level(logging.INFO, logger=ACCESS_LOGGER):
        send(app, "GET", "/probe/crash")

    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET /probe/crash 500 {DURATION}", line)


def test_a_failure_after_the_response_started_is_raised_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The status line is already sent, so no envelope can follow; the server must still learn
    # that the response is broken, from an exception that carries nothing of the original.
    app = make_app()

    async def body() -> object:
        yield b"first chunk"
        raise RuntimeError(SENTINEL)

    async def streams() -> StreamingResponse:
        return StreamingResponse(body())  # type: ignore[arg-type]

    app.add_api_route("/probe/stream", streams, methods=["GET"])

    with caplog.at_level(logging.DEBUG), pytest.raises(ResponseIncompleteError) as caught:
        send(app, "GET", "/probe/stream")

    assert SENTINEL not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    assert SENTINEL not in app_log_text(caplog)
    (line,) = access_lines(caplog)
    assert line.startswith("GET /probe/stream 200 ")


def test_a_client_that_disconnects_mid_request_is_not_a_server_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The route reads the body; the client is gone before it arrives.
    async def reading_app(scope: Scope, receive: Receive, send: Send) -> None:
        await Request(scope, receive).body()

    async def disconnected() -> Message:
        return {"type": "http.disconnect"}

    async def no_send(message: Message) -> None:
        raise AssertionError("nothing is sent to a client that has gone")

    with caplog.at_level(logging.DEBUG):
        asyncio.run(RequestLogMiddleware(reading_app)(HTTP_SCOPE, disconnected, no_send))

    (record,) = [r for r in caplog.records if r.name == "knowledge_api.api.request_log"]
    assert record.levelno == logging.INFO
    assert record.getMessage() == "client disconnected before the request was read"
    (line,) = access_lines(caplog)
    assert re.fullmatch(rf"GET unmatched - {DURATION}", line)


def test_a_database_error_is_logged_with_its_error_code_and_without_its_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class DriverError(Exception):
        sqlstate = "57014"

    app = make_app()

    async def times_out() -> None:
        raise OperationalError(f"SELECT '{SENTINEL}'", {"value": SENTINEL}, DriverError(SENTINEL))

    app.add_api_route("/probe/timeout", times_out, methods=["GET"])

    with caplog.at_level(logging.DEBUG):
        response = send(app, "GET", "/probe/timeout")

    assert response.status_code == 500
    logged = app_log_text(caplog)
    # Enough to tell a statement timeout from a bug or an outage.
    assert "unhandled sqlalchemy.exc.OperationalError:57014" in logged
    assert SENTINEL not in logged
    assert SENTINEL not in response.text


@pytest.mark.parametrize(
    ("method", "path", "body"),
    [
        ("GET", "/documents", None),
        ("POST", "/search", {"query": SENTINEL}),
        ("POST", "/ask", {"question": SENTINEL}),
    ],
)
def test_a_database_that_refuses_connections_answers_503_not_ready(
    caplog: pytest.LogCaptureFixture, method: str, path: str, body: dict[str, str] | None
) -> None:
    # A real refused connection: `make_app` points the engine at a port nothing listens on, and
    # the key lookup is the first statement of every one of these routes (ADR 0005, rule 7).
    key = generate_key().plaintext

    with caplog.at_level(logging.DEBUG):
        response = send(
            make_app(), method, path, json=body, headers={"Authorization": f"Bearer {key}"}
        )

    assert response.status_code == 503
    assert_is_envelope(response, ErrorCode.NOT_READY)
    logged = app_log_text(caplog)
    (line,) = [r for r in caplog.records if r.name == "knowledge_api.api.request_log"]
    assert line.levelno == logging.ERROR
    # A first line naming the cause, then the frames: a misclassified bug, an exhausted pool
    # or the statement a connection was lost in can still be found (decided 2026-12-22).
    first, frames = line.getMessage().split("\n", 1)
    assert re.fullmatch(r"database unreachable \((\w+\.)*\w+(:\w{5})?\)", first)
    assert 'File "' in frames
    assert re.fullmatch(rf"{method} {path} 503 {DURATION}", access_lines(caplog)[-1])
    for secret in (key, SENTINEL):
        assert secret not in logged
        assert secret not in response.text


def test_a_lost_connection_answers_503_and_a_statement_timeout_stays_500(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class DriverError(Exception):
        def __init__(self, sqlstate: str) -> None:
            super().__init__(SENTINEL)
            self.sqlstate = sqlstate

    app = make_app()

    async def lost() -> None:
        raise OperationalError(f"SELECT '{SENTINEL}'", {}, DriverError("08006"))

    async def slow() -> None:
        raise OperationalError(f"SELECT '{SENTINEL}'", {}, DriverError("57014"))

    app.add_api_route("/probe/lost", lost, methods=["GET"])
    app.add_api_route("/probe/slow", slow, methods=["GET"])

    with caplog.at_level(logging.DEBUG):
        lost_response = send(app, "GET", "/probe/lost")
        slow_response = send(app, "GET", "/probe/slow")

    assert_is_envelope(lost_response, ErrorCode.NOT_READY)
    assert lost_response.status_code == 503
    assert_is_envelope(slow_response, ErrorCode.INTERNAL_ERROR)
    assert slow_response.status_code == 500
    logged = app_log_text(caplog)
    # Its frames name the code that was running when the connection went.
    assert "database unreachable (sqlalchemy.exc.OperationalError:08006)\n" in logged
    assert ", in lost\n" in logged
    # A slow query is a bug to find: logged with its frames, as before.
    assert "unhandled sqlalchemy.exc.OperationalError:57014\n" in logged
    assert SENTINEL not in logged


HTTP_SCOPE: Scope = {"type": "http", "method": "GET", "path": "/", "headers": []}


async def no_messages() -> Message:
    raise AssertionError("the middleware does not read the request")


def test_a_failure_to_send_the_error_response_is_raised_without_either_message(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The client has gone: the app fails, and then sending the 500 fails too. Neither exception's
    # message may reach the server's log through the one that is raised.
    async def failing_app(scope: Scope, receive: Receive, send: Send) -> None:
        raise RuntimeError(f"app failed on {SENTINEL}")

    async def broken_send(message: Message) -> None:
        raise OSError(f"cannot send to {SENTINEL}")

    with caplog.at_level(logging.DEBUG), pytest.raises(ResponseIncompleteError) as caught:
        asyncio.run(RequestLogMiddleware(failing_app)(HTTP_SCOPE, no_messages, broken_send))

    assert SENTINEL not in str(caught.value)
    assert caught.value.__cause__ is None
    assert caught.value.__context__ is None
    logged = app_log_text(caplog)
    assert "unhandled RuntimeError" in logged
    assert "could not send the error response: OSError" in logged
    assert SENTINEL not in logged


def test_a_scope_that_is_not_http_passes_through_without_an_access_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The server sends the lifespan through the same middleware; it has no method or route.
    seen: list[str] = []

    async def recording_app(scope: Scope, receive: Receive, send: Send) -> None:
        seen.append(scope["type"])

    async def no_send(message: Message) -> None:
        raise AssertionError("nothing is sent for a lifespan scope here")

    with caplog.at_level(logging.DEBUG):
        asyncio.run(RequestLogMiddleware(recording_app)({"type": "lifespan"}, no_messages, no_send))

    assert seen == ["lifespan"]
    assert access_lines(caplog) == []
