"""Every error is the fixed envelope, and nothing the caller sent comes back in it."""

import logging

import pytest
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from knowledge_api.api.errors import STATUS_OF
from knowledge_api.domain.errors import DomainError, ErrorCode
from tests.api.helpers import app_log_text, assert_is_envelope, make_app, send

# Stands in for request input: document text, a title, an API key.
SENTINEL = "SENTINEL-input-52c8"  # gitleaks:allow


class ProbeBody(BaseModel):
    count: int


def app_with_probe_routes() -> FastAPI:
    """The real app (handlers, middleware) plus routes that validate input or fail."""
    app = make_app()

    async def validated(item_id: int, body: ProbeBody, limit: int = 10) -> dict[str, int]:
        return {"item_id": item_id, "count": body.count, "limit": limit}

    async def fails_with(code: ErrorCode) -> None:
        raise DomainError(code)

    async def crashes() -> None:
        raise RuntimeError(f"unexpected failure while handling {SENTINEL}")

    app.add_api_route("/probe/items/{item_id}", validated, methods=["POST"])
    app.add_api_route("/probe/domain-error/{code}", fails_with, methods=["GET"])

    async def raises_http_exception(status_code: int) -> None:
        raise HTTPException(status_code, detail=SENTINEL, headers={"X-Echo": SENTINEL})

    app.add_api_route("/probe/crash", crashes, methods=["GET"])
    app.add_api_route("/probe/http-exception/{status_code}", raises_http_exception)
    return app


def test_every_code_has_a_status() -> None:
    assert set(STATUS_OF) == set(ErrorCode)


def test_the_probe_route_accepts_valid_input() -> None:
    # Proves the invalid cases below fail validation, not routing.
    response = send(app_with_probe_routes(), "POST", "/probe/items/7", json={"count": 2})

    assert response.status_code == 200
    assert response.json() == {"item_id": 7, "count": 2, "limit": 10}


@pytest.mark.parametrize(
    ("path", "kwargs"),
    [
        (f"/probe/items/{SENTINEL}", {"json": {"count": 2}}),
        ("/probe/items/7", {"json": {"count": 2}, "params": {"limit": SENTINEL}}),
        ("/probe/items/7", {"json": {"count": SENTINEL}}),
        ("/probe/items/7", {"json": {SENTINEL: 1}}),
        (
            "/probe/items/7",
            {
                "content": f'{{"count": {SENTINEL}'.encode(),
                "headers": {"Content-Type": "application/json"},
            },
        ),
        ("/probe/items/7", {"content": SENTINEL.encode()}),
        ("/probe/items/7", {}),
    ],
    ids=[
        "path parameter",
        "query parameter",
        "body field",
        "body key",
        "malformed JSON",
        "not JSON",
        "no body",
    ],
)
def test_invalid_input_gets_the_envelope_without_the_input(
    path: str, kwargs: dict[str, object]
) -> None:
    response = send(app_with_probe_routes(), "POST", path, **kwargs)

    assert response.status_code == 422
    assert_is_envelope(response, ErrorCode.INVALID_REQUEST)
    assert SENTINEL not in response.text


def test_input_the_route_ignores_is_not_returned() -> None:
    body = {"count": 2, "extra": SENTINEL, "more": [SENTINEL]}

    response = send(app_with_probe_routes(), "POST", "/probe/items/7", json=body)

    assert response.status_code == 200
    assert SENTINEL not in response.text


@pytest.mark.parametrize(
    "path", ["/nothing-here", f"/documents/x/{SENTINEL}", f"/nothing-here?q={SENTINEL}"]
)
def test_an_unknown_route_gets_the_not_found_envelope(path: str) -> None:
    response = send(make_app(), "GET", path)

    assert response.status_code == 404
    assert_is_envelope(response, ErrorCode.NOT_FOUND)


def test_a_wrong_method_gets_the_envelope_and_keeps_allow() -> None:
    response = send(make_app(), "POST", "/health", content=SENTINEL.encode())

    assert response.status_code == 405
    assert_is_envelope(response, ErrorCode.METHOD_NOT_ALLOWED)
    assert response.headers["allow"] == "GET"


@pytest.mark.parametrize(
    ("method", "path", "allowed"),
    [
        ("DELETE", "/documents", "GET, POST"),
        ("PUT", "/documents", "GET, POST"),
        ("POST", "/documents/3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b", "DELETE, GET, PUT"),
        ("PATCH", f"/documents/{SENTINEL}", "DELETE, GET, PUT"),
        ("DELETE", "/ready", "GET"),
    ],
)
def test_a_wrong_method_names_every_method_the_path_allows(
    method: str, path: str, allowed: str
) -> None:
    # Two routes share each document path. The router would name the first one's method only.
    response = send(make_app(), method, path)

    assert response.status_code == 405
    assert_is_envelope(response, ErrorCode.METHOD_NOT_ALLOWED)
    assert response.headers["allow"] == allowed
    assert SENTINEL not in str(response.headers)


def test_allow_does_not_name_methods_of_a_mounted_application() -> None:
    # `/health` answers GET. A sub-application mounted elsewhere also has a `/health`, with
    # PUT: that is another address, and its method must not be offered here.
    async def replaced() -> dict[str, bool]:
        return {"replaced": True}

    mounted = FastAPI()
    mounted.add_api_route("/health", replaced, methods=["PUT"])
    app = make_app()
    app.mount("/sub", mounted)

    response = send(app, "DELETE", "/health")

    assert response.status_code == 405
    assert response.headers["allow"] == "GET"


def test_a_trailing_slash_is_an_unknown_route_not_a_redirect() -> None:
    # A redirect to the path without the slash would repeat the query string in `Location`.
    response = send(make_app(), "GET", "/health/", params={"q": SENTINEL})

    assert response.status_code == 404
    assert_is_envelope(response, ErrorCode.NOT_FOUND)
    assert "location" not in response.headers


@pytest.mark.parametrize(
    ("raised", "code", "level"),
    [
        (418, ErrorCode.INVALID_REQUEST, logging.WARNING),
        (401, ErrorCode.INVALID_REQUEST, logging.WARNING),
        (502, ErrorCode.INTERNAL_ERROR, logging.ERROR),
    ],
)
def test_an_http_exception_from_other_code_keeps_neither_detail_nor_headers(
    raised: int, code: ErrorCode, level: int, caplog: pytest.LogCaptureFixture
) -> None:
    # This application raises DomainError; an HTTPException can only come from a library. Its
    # detail and headers may hold anything, so neither is passed on, and the status it asked
    # for is logged because the response does not show it.
    with caplog.at_level(logging.DEBUG):
        response = send(app_with_probe_routes(), "GET", f"/probe/http-exception/{raised}")

    assert response.status_code == STATUS_OF[code]
    assert_is_envelope(response, code)
    assert SENTINEL not in str(response.headers)
    (record,) = [r for r in caplog.records if r.name == "knowledge_api.api.errors"]
    assert record.levelno == level
    assert record.getMessage() == f"HTTPException {raised} answered as {code.value}"
    assert SENTINEL not in app_log_text(caplog)


@pytest.mark.parametrize("code", list(ErrorCode))
def test_a_domain_error_becomes_its_envelope_and_status(code: ErrorCode) -> None:
    response = send(app_with_probe_routes(), "GET", f"/probe/domain-error/{code.value}")

    assert response.status_code == STATUS_OF[code]
    assert_is_envelope(response, code)


def test_an_unexpected_exception_gets_the_envelope_and_its_message_is_not_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        response = send(app_with_probe_routes(), "GET", "/probe/crash")

    assert response.status_code == 500
    assert_is_envelope(response, ErrorCode.INTERNAL_ERROR)
    (record,) = [r for r in caplog.records if r.name == "knowledge_api.api.request_log"]
    assert record.levelno == logging.ERROR
    # Enough to find the bug: the exception type and where it was raised.
    assert "RuntimeError" in record.getMessage()
    assert "in crashes" in record.getMessage()
    assert SENTINEL not in app_log_text(caplog)
    assert SENTINEL not in response.text
