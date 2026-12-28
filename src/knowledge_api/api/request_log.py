"""One log line per request, and the last line of defence for unexpected exceptions.

The access line holds the method, the route *template* (`/documents/{document_id}`), the status
and the duration. It never holds the path as sent, the query string or a header: those are the
caller's input and may carry document ids, titles or a key. Uvicorn's own access log, which
prints the full path, is switched off (`make run`).

An exception no handler caught is logged here as its type and the stack frames, without its
message: a message can quote request or database values. A database error also shows
PostgreSQL's error code, so an outage can be told from a bug. The client gets the
`internal_error` envelope, except when the database is out of reach (refused, lost, no free
pooled connection; `data.errors.is_database_unreachable`): that is 503 `not_ready` (ADR
0005, rule 7), logged under its own first line, `database unreachable`, with the frames all the
same. The check goes by type, so a stray `OSError` from a bug would be labelled an outage, and an
exhausted pool is usually this application's own doing: the frames are what tells them apart,
and which statement a lost connection was running. Starlette's default would re-raise the
exception, and the server would then log the full message.

A client that goes away while its request is being read is not a server error: it is logged as
one INFO line, nothing is sent, and the access line shows no status.
"""

import logging
import time
import traceback
from typing import Final

from starlette.requests import ClientDisconnect
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from knowledge_api.api.errors import error_response
from knowledge_api.data.errors import describe_error, is_database_unreachable
from knowledge_api.domain.errors import ErrorCode

access_logger = logging.getLogger("knowledge_api.access")
logger = logging.getLogger(__name__)

# Any other method token is the caller's text and is not logged as sent.
_KNOWN_METHODS: Final = frozenset({"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"})
_OTHER_METHOD: Final = "OTHER"
# No API route matched: the path is not logged, because it is entirely the caller's text. The
# generated documentation pages (`/docs`, `/redoc`, `/openapi.json`) are logged this way too:
# they are plain Starlette routes, which do not record themselves in the scope.
_UNMATCHED: Final = "unmatched"
# No response was started, for example because the client disconnected first.
_NO_STATUS: Final = "-"


class ResponseIncompleteError(Exception):
    """An unexpected exception left the response unfinished.

    Either the response headers were already sent, or sending the error response failed too.
    Raised in place of the original, whose message must not reach the server's log, and outside
    any `except` block so it carries no context: the server still learns that the response is
    incomplete and closes the connection.
    """


class RequestLogMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self._app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            # The lifespan (and websockets, if any) pass through untouched. A failure during
            # startup is therefore logged by the server with its message; nothing there handles
            # request data.
            await self._app(scope, receive, send)
            return

        started = time.perf_counter()
        status_code: int | None = None

        async def send_and_record(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
            await send(message)

        try:
            error = await _fails(
                self._app, scope, receive, send_and_record, "unhandled", from_app=True
            )
            if error is not None and status_code is None:
                code = (
                    ErrorCode.NOT_READY
                    if is_database_unreachable(error)
                    else ErrorCode.INTERNAL_ERROR
                )
                error = await _fails(
                    error_response(code),
                    scope,
                    receive,
                    send_and_record,
                    "could not send the error response:",
                )
            if error is not None:
                raise ResponseIncompleteError
        finally:
            access_logger.info(
                "%s %s %s %.1fms",
                scope["method"] if scope["method"] in _KNOWN_METHODS else _OTHER_METHOD,
                # Set by the router once a route matched.
                getattr(scope.get("route"), "path", _UNMATCHED),
                status_code if status_code is not None else _NO_STATUS,
                (time.perf_counter() - started) * 1000,
            )


async def _fails(
    app: ASGIApp,
    scope: Scope,
    receive: Receive,
    send: Send,
    what: str,
    *,
    from_app: bool = False,
) -> Exception | None:
    """Run `app`; if it raises, log the exception without its message and return it.

    Only the application's own exception (`from_app`) is checked for an unreachable database:
    an OS error while sending the error response is the client's connection, not the database.
    """
    try:
        await app(scope, receive, send)
    except ClientDisconnect:
        # The caller hung up mid-request. There is nobody to answer and nothing to fix.
        logger.info("client disconnected before the request was read")
        return None
    except Exception as exc:
        # Frames are file, line, function and source line: code locations, no values.
        frames = "".join(traceback.format_tb(exc.__traceback__))
        if from_app and is_database_unreachable(exc):
            logger.error("database unreachable (%s)\n%s", describe_error(exc), frames)
        else:
            logger.error("%s %s\n%s", what, describe_error(exc), frames)
        return exc
    return None
