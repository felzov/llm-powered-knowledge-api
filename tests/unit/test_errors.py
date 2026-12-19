import json

import pytest
from pydantic import ValidationError

from knowledge_api.domain.errors import (
    MESSAGES,
    DomainError,
    ErrorBody,
    ErrorCode,
    ErrorEnvelope,
)

# Stands in for request input: document text, a question, an API key.
SENTINEL = "SENTINEL-input-7f3a"  # gitleaks:allow


@pytest.mark.parametrize("code", list(ErrorCode))
def test_every_code_has_a_fixed_message(code: ErrorCode) -> None:
    assert MESSAGES[code]


def test_messages_cover_exactly_the_codes() -> None:
    assert set(MESSAGES) == set(ErrorCode)


@pytest.mark.parametrize("code", list(ErrorCode))
def test_envelope_for_code_has_the_documented_shape(code: ErrorCode) -> None:
    body = ErrorEnvelope.for_code(code).model_dump(mode="json")

    assert body == {"error": {"code": code.value, "message": MESSAGES[code]}}


@pytest.mark.parametrize(
    ("code", "message"),
    [
        # The failure path this module exists for: a handler putting input into an error.
        (ErrorCode.INVALID_REQUEST, f"bad title: {SENTINEL}"),
        (ErrorCode.INVALID_REQUEST, f"{MESSAGES[ErrorCode.INVALID_REQUEST]}: {SENTINEL}"),
        # Another code's fixed message is still the wrong message.
        (ErrorCode.NOT_FOUND, MESSAGES[ErrorCode.INTERNAL_ERROR]),
    ],
)
def test_envelope_refuses_any_other_message(code: ErrorCode, message: str) -> None:
    with pytest.raises(ValidationError):
        ErrorBody(code=code, message=message)


def test_envelope_refuses_extra_fields() -> None:
    # An extra field would be a second channel for input, beside the fixed message.
    body = {"code": "not_found", "message": MESSAGES[ErrorCode.NOT_FOUND], "detail": SENTINEL}
    # From JSON, so the only thing wrong with the body is the extra field.
    with pytest.raises(ValidationError, match="extra_forbidden"):
        ErrorBody.model_validate_json(json.dumps(body))


def test_envelope_cannot_be_changed_after_it_is_built() -> None:
    envelope = ErrorEnvelope.for_code(ErrorCode.NOT_FOUND)

    with pytest.raises(ValidationError):
        envelope.error.message = SENTINEL  # type: ignore[misc]


def test_error_code_values_are_stable() -> None:
    # Public contract: renaming a value breaks clients, so it must break this test first.
    assert {code.value for code in ErrorCode} == {
        "invalid_request",
        "unauthorized",
        "not_found",
        "method_not_allowed",
        "payload_too_large",
        "unsupported_media_type",
        "invalid_encoding",
        "empty_document",
        "too_many_chunks",
        "missing_title",
        "unknown_group",
        "budget_exceeded",
        "provider_unavailable",
        "provider_timeout",
        "provider_error",
        "not_ready",
        "internal_error",
    }


def test_unknown_code_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ErrorEnvelope.model_validate_json(
            '{"error": {"code": "teapot", "message": "internal error"}}'
        )


def test_domain_error_carries_only_its_code() -> None:
    error = DomainError(ErrorCode.NOT_FOUND)

    assert error.code is ErrorCode.NOT_FOUND
    assert str(error) == "not_found"
    assert error.args == ("not_found",)


def test_validation_errors_do_not_echo_the_input() -> None:
    with pytest.raises(ValidationError) as excinfo:
        ErrorBody(code=ErrorCode.INVALID_REQUEST, message=f"bad title: {SENTINEL}")

    assert SENTINEL not in str(excinfo.value)
