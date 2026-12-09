"""Exception handlers: every error response is the envelope from `domain/errors.py`.

`{"error": {"code": ..., "message": ...}}`, with one fixed message and one HTTP status per code.
Nothing from the request is ever put into a response: FastAPI's own validation handler, which
answers with the rejected input, is replaced here, and so are Starlette's plain-text 404 and 405.

An exception no handler knows is answered by the request log middleware (`api/request_log.py`),
which also keeps its message out of the logs.
"""

import logging
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final, cast

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException

from knowledge_api.domain.errors import DomainError, ErrorCode, ErrorEnvelope

logger = logging.getLogger(__name__)

# One status per code: part of the public contract, like the codes themselves.
STATUS_OF: Final[Mapping[ErrorCode, int]] = MappingProxyType(
    {
        ErrorCode.INVALID_REQUEST: status.HTTP_422_UNPROCESSABLE_CONTENT,
        ErrorCode.UNAUTHORIZED: status.HTTP_401_UNAUTHORIZED,
        ErrorCode.NOT_FOUND: status.HTTP_404_NOT_FOUND,
        ErrorCode.METHOD_NOT_ALLOWED: status.HTTP_405_METHOD_NOT_ALLOWED,
        ErrorCode.PAYLOAD_TOO_LARGE: status.HTTP_413_CONTENT_TOO_LARGE,
        ErrorCode.UNSUPPORTED_MEDIA_TYPE: status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
        ErrorCode.INVALID_ENCODING: status.HTTP_422_UNPROCESSABLE_CONTENT,
        ErrorCode.EMPTY_DOCUMENT: status.HTTP_422_UNPROCESSABLE_CONTENT,
        ErrorCode.MISSING_TITLE: status.HTTP_422_UNPROCESSABLE_CONTENT,
        ErrorCode.UNKNOWN_GROUP: status.HTTP_422_UNPROCESSABLE_CONTENT,
        ErrorCode.BUDGET_EXCEEDED: status.HTTP_429_TOO_MANY_REQUESTS,
        ErrorCode.PROVIDER_UNAVAILABLE: status.HTTP_503_SERVICE_UNAVAILABLE,
        ErrorCode.PROVIDER_TIMEOUT: status.HTTP_504_GATEWAY_TIMEOUT,
        ErrorCode.NOT_READY: status.HTTP_503_SERVICE_UNAVAILABLE,
        ErrorCode.INTERNAL_ERROR: status.HTTP_500_INTERNAL_SERVER_ERROR,
    }
)

# Routing raises these itself (unknown path, wrong method).
_ROUTING_CODES: Final[Mapping[int, ErrorCode]] = MappingProxyType(
    {
        status.HTTP_404_NOT_FOUND: ErrorCode.NOT_FOUND,
        status.HTTP_405_METHOD_NOT_ALLOWED: ErrorCode.METHOD_NOT_ALLOWED,
    }
)

# OpenAPI entry for a route that can answer with the envelope.
ERROR_RESPONSE: Final[dict[str, object]] = {"model": ErrorEnvelope}


def error_response(code: ErrorCode, headers: Mapping[str, str] | None = None) -> JSONResponse:
    body = ErrorEnvelope.for_code(code).model_dump(mode="json")
    return JSONResponse(body, status_code=STATUS_OF[code], headers=headers)


# Starlette selects a handler by exception class, so each cast below only narrows the type.


# A 401 names the scheme the client has to use (RFC 9110). A fixed value, nothing from the request.
_CHALLENGE: Final[Mapping[str, str]] = MappingProxyType({"WWW-Authenticate": "Bearer"})


async def _handle_domain_error(request: Request, exc: Exception) -> JSONResponse:
    code = cast(DomainError, exc).code
    return error_response(code, headers=_CHALLENGE if code is ErrorCode.UNAUTHORIZED else None)


async def _handle_validation_error(request: Request, exc: Exception) -> JSONResponse:
    # Which field was wrong is not said: FastAPI's description of it includes the input.
    return error_response(ErrorCode.INVALID_REQUEST)


async def _handle_http_exception(request: Request, exc: Exception) -> JSONResponse:
    error = cast(HTTPException, exc)
    code = _ROUTING_CODES.get(error.status_code)
    if code is None:
        # Not raised by this application's code, which uses DomainError. `detail` is never
        # returned: other code could have filled it with input.
        code = ErrorCode.INTERNAL_ERROR if error.status_code >= 500 else ErrorCode.INVALID_REQUEST
        # The status changes on the way out, so the original is recorded here.
        level = logging.ERROR if error.status_code >= 500 else logging.WARNING
        logger.log(level, "HTTPException %d answered as %s", error.status_code, code.value)
    return error_response(code, headers=_allow_header(error))


def _allow_header(error: HTTPException) -> dict[str, str]:
    # A 405 keeps its `Allow` header, which the router wrote; no other header is passed on.
    for name, value in (error.headers or {}).items():
        if name.lower() == "allow":
            return {"Allow": value}
    return {}


def register_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(DomainError, _handle_domain_error)
    app.add_exception_handler(RequestValidationError, _handle_validation_error)
    app.add_exception_handler(HTTPException, _handle_http_exception)
