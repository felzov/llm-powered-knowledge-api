"""`POST /ask` without a database: what is decided before one is needed."""

import logging

import pytest

from knowledge_api.domain.ask import BODY_MAX_BYTES
from knowledge_api.domain.errors import ErrorCode
from tests.api.helpers import app_log_text, assert_is_envelope, make_app, send

CANARY = "CANARY-ask-4b19"


@pytest.mark.parametrize(
    "content",
    [
        f'{{"question": "{CANARY}"}}'.encode(),
        f'{{"question": "{CANARY}", "k": 0, "extra": true}}'.encode(),
        b"not json",
        b"",
        b"x" * (BODY_MAX_BYTES + 1),
    ],
    ids=["valid", "invalid fields", "not json", "empty", "over the cap"],
)
def test_a_question_without_a_key_is_refused_before_its_body_is_read(
    content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    # The app's database cannot be reached: a 401 shows no connection was attempted, and a 401
    # for a body that is not JSON or too large shows the body was not looked at first.
    with caplog.at_level(logging.DEBUG):
        response = send(
            make_app(),
            "POST",
            "/ask",
            content=content,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)
    assert response.headers["www-authenticate"] == "Bearer"
    logged = app_log_text(caplog)
    assert "POST /ask 401" in logged
    assert CANARY not in logged


def test_ask_answers_post_only() -> None:
    response = send(make_app(), "GET", "/ask")

    assert response.status_code == 405
    assert_is_envelope(response, ErrorCode.METHOD_NOT_ALLOWED)
    assert response.headers["allow"] == "POST"


def test_the_ask_route_is_described_for_the_generated_documentation() -> None:
    document = send(make_app(), "GET", "/openapi.json").json()
    operation = document["paths"]["/ask"]["post"]

    request = operation["requestBody"]["content"]["application/json"]["schema"]
    assert set(request["properties"]) == {"question", "k"}
    assert request["required"] == ["question"]
    assert request["additionalProperties"] is False
    # Only what the server accepts: `null` is refused, and leaving `k` out is not sending a value.
    assert request["properties"]["k"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 10,
        "title": "K",
    }
    assert {"200", "401", "413", "422", "502", "503", "504"} <= set(operation["responses"])
    schemas = document["components"]["schemas"]
    assert set(schemas["Answered"]["properties"]) == {"status", "text", "citations"}
    assert set(schemas["Abstained"]["properties"]) == {"status", "reason"}
    assert set(schemas["Citation"]["properties"]) == {"chunk_id", "quote", "source"}
