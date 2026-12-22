"""Safe, user-facing error categories, separate from internal exceptions.

Every `ErrorCode` has exactly one fixed message, and the envelope refuses any other message or
field, so request input (document text, a question, a key) cannot get into an error response by
mistake. Validation errors hide their input, so `str(exc)` in a log line cannot leak it either.
Pydantic's `model_construct` skips all validation: error responses are built only with
`ErrorEnvelope.for_code`, which the API's error handler (phase 2) is tested to use.

These are the codes the architecture already names; the values are a public, stable contract.
Later phases add theirs; `provider_error` came with phase 6 (ADR 0005).
"""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, model_validator


class ErrorCode(StrEnum):
    INVALID_REQUEST = "invalid_request"
    UNAUTHORIZED = "unauthorized"
    NOT_FOUND = "not_found"
    METHOD_NOT_ALLOWED = "method_not_allowed"
    PAYLOAD_TOO_LARGE = "payload_too_large"
    UNSUPPORTED_MEDIA_TYPE = "unsupported_media_type"
    INVALID_ENCODING = "invalid_encoding"
    EMPTY_DOCUMENT = "empty_document"
    TOO_MANY_CHUNKS = "too_many_chunks"
    MISSING_TITLE = "missing_title"
    UNKNOWN_GROUP = "unknown_group"
    BUDGET_EXCEEDED = "budget_exceeded"
    PROVIDER_UNAVAILABLE = "provider_unavailable"
    PROVIDER_TIMEOUT = "provider_timeout"
    PROVIDER_ERROR = "provider_error"
    NOT_READY = "not_ready"
    INTERNAL_ERROR = "internal_error"


MESSAGES: dict[ErrorCode, str] = {
    ErrorCode.INVALID_REQUEST: "the request is not valid",
    # The same message for a missing, malformed, unknown or revoked key: the caller learns
    # nothing about which one it was.
    ErrorCode.UNAUTHORIZED: "authentication required",
    # The same message for a missing and a forbidden resource, so a caller cannot tell which it was.
    ErrorCode.NOT_FOUND: "not found",
    ErrorCode.METHOD_NOT_ALLOWED: "method not allowed",
    ErrorCode.PAYLOAD_TOO_LARGE: "the request body is too large",
    ErrorCode.UNSUPPORTED_MEDIA_TYPE: "the content type must be text/markdown or text/plain, UTF-8",
    ErrorCode.INVALID_ENCODING: "the document is not valid UTF-8 text",
    ErrorCode.EMPTY_DOCUMENT: "the document is empty",
    ErrorCode.TOO_MANY_CHUNKS: "the document is too long to index",
    ErrorCode.MISSING_TITLE: "a document title is required",
    # The same message for a group that does not exist and one the caller is not in, so group
    # names cannot be probed.
    ErrorCode.UNKNOWN_GROUP: "unknown group",
    ErrorCode.BUDGET_EXCEEDED: "the usage budget for this period is exhausted",
    ErrorCode.PROVIDER_UNAVAILABLE: "the model provider is unavailable, try again later",
    ErrorCode.PROVIDER_TIMEOUT: "the model provider did not answer in time",
    # Not "try again": the provider refused the request, or its reply could not be read, and
    # the same request would most likely fail the same way.
    ErrorCode.PROVIDER_ERROR: "the model provider could not handle the request",
    # Why it is not ready (database down, migration missing) is logged, never returned.
    ErrorCode.NOT_READY: "not ready",
    ErrorCode.INTERNAL_ERROR: "internal error",
}


class ErrorBody(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    code: ErrorCode
    message: str

    @model_validator(mode="after")
    def _message_is_the_fixed_one(self) -> Self:
        if self.message != MESSAGES[self.code]:
            raise ValueError("message must be the fixed message for its code")
        return self


class ErrorEnvelope(BaseModel):
    """The body of every error response: `{"error": {"code": ..., "message": ...}}`."""

    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    error: ErrorBody

    @classmethod
    def for_code(cls, code: ErrorCode) -> Self:
        return cls(error=ErrorBody(code=code, message=MESSAGES[code]))


class DomainError(Exception):
    """An expected failure with a safe code. The API maps it to an `ErrorEnvelope`.

    It carries only the code, so `str(error)` and tracebacks can never contain input values.
    """

    def __init__(self, code: ErrorCode) -> None:
        super().__init__(code.value)
        self.code = code
