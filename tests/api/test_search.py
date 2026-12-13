"""`POST /search` without a database: what is decided before one is needed."""

import logging

import pytest

from knowledge_api.domain.errors import ErrorCode
from knowledge_api.domain.search import BODY_MAX_BYTES
from tests.api.helpers import app_log_text, assert_is_envelope, make_app, send

CANARY = "CANARY-search-9d0a"


@pytest.mark.parametrize(
    "content",
    [
        f'{{"query": "{CANARY}"}}'.encode(),
        f'{{"query": "{CANARY}", "k": 0, "extra": true}}'.encode(),
        b"not json",
        b"",
        b"x" * (BODY_MAX_BYTES + 1),
    ],
    ids=["valid", "invalid fields", "not json", "empty", "over the cap"],
)
def test_a_search_without_a_key_is_refused_before_its_body_is_read(
    content: bytes, caplog: pytest.LogCaptureFixture
) -> None:
    # The app's database cannot be reached: a 401 shows no connection was attempted, and a 401
    # for a body that is not JSON or too large shows the body was not looked at first.
    with caplog.at_level(logging.DEBUG):
        response = send(
            make_app(),
            "POST",
            "/search",
            content=content,
            headers={"Content-Type": "application/json"},
        )

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)
    assert response.headers["www-authenticate"] == "Bearer"
    logged = app_log_text(caplog)
    assert "POST /search 401" in logged
    assert CANARY not in logged


def test_search_answers_post_only() -> None:
    response = send(make_app(), "GET", "/search")

    assert response.status_code == 405
    assert_is_envelope(response, ErrorCode.METHOD_NOT_ALLOWED)
    assert response.headers["allow"] == "POST"


def test_the_search_route_is_described_for_the_generated_documentation() -> None:
    document = send(make_app(), "GET", "/openapi.json").json()
    operation = document["paths"]["/search"]["post"]

    request = operation["requestBody"]["content"]["application/json"]["schema"]
    assert set(request["properties"]) == {"query", "k"}
    assert request["required"] == ["query"]
    assert request["additionalProperties"] is False
    assert {"200", "401", "413", "422", "503", "504"} <= set(operation["responses"])
    result = document["components"]["schemas"]["SearchResult"]
    # References and a score, never the text.
    assert set(result["properties"]) == {
        "document_id",
        "document_version",
        "title",
        "heading_path",
        "char_start",
        "char_end",
        "score",
    }
