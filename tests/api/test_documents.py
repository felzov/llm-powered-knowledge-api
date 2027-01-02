"""`POST /documents` without a database: what is decided before one is needed."""

import logging

import pytest

from knowledge_api.domain.api_keys import generate_key
from knowledge_api.domain.errors import ErrorCode
from tests.api.helpers import app_log_text, assert_is_envelope, make_app, send

CANARY = "CANARY-upload-3b90"
BODY = f"# {CANARY}\n".encode()
HEADERS = {
    "Content-Type": "text/markdown",
    "Document-Title": CANARY,
    "Document-Groups": "all",
}


def test_an_upload_without_a_key_is_refused_before_the_database_is_needed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The app's database cannot be reached: a 401 here shows no connection was attempted.
    with caplog.at_level(logging.DEBUG):
        response = send(make_app(), "POST", "/documents", content=BODY, headers=HEADERS)

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)
    assert response.headers["www-authenticate"] == "Bearer"
    logged = app_log_text(caplog)
    assert "POST /documents 401" in logged
    assert CANARY not in logged


@pytest.mark.parametrize(
    "authorization",
    ["Bearer not-a-key", f"Bearer {generate_key().plaintext[:-1]}", "Basic abc", ""],
    ids=["not a key", "a key cut short", "another scheme", "empty"],
)
def test_a_malformed_key_is_refused_without_asking_the_database(authorization: str) -> None:
    # A 500 here would mean the database, which cannot be reached, was asked.
    headers = {**HEADERS, "Authorization": authorization}

    response = send(make_app(), "POST", "/documents", content=BODY, headers=headers)

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)


def test_an_anonymous_caller_learns_nothing_about_what_else_is_wrong() -> None:
    # Authentication comes before validation: without a key, an upload that is invalid in
    # every other way is still a 401, not a 415 or a 422.
    response = send(
        make_app(), "POST", "/documents", content=b"", headers={"Content-Type": "application/pdf"}
    )

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)


def test_a_database_outage_during_authentication_is_a_503_without_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    key = generate_key().plaintext
    headers = {**HEADERS, "Authorization": f"Bearer {key}"}

    with caplog.at_level(logging.DEBUG):
        response = send(make_app(), "POST", "/documents", content=BODY, headers=headers)

    # An outage, not a bug: 503 `not_ready` (ADR 0005, rule 7; it was 500 until 2026-12-21).
    assert response.status_code == 503
    assert_is_envelope(response, ErrorCode.NOT_READY)
    logged = app_log_text(caplog)
    assert "POST /documents 503" in logged
    for secret in (key, key.rsplit("_", 1)[1], CANARY):
        assert secret not in logged
        assert secret not in response.text


def test_the_upload_route_is_described_for_the_generated_documentation() -> None:
    operation = send(make_app(), "GET", "/openapi.json").json()["paths"]["/documents"]["post"]

    assert set(operation["requestBody"]["content"]) == {"text/markdown", "text/plain"}
    assert {parameter["name"] for parameter in operation["parameters"]} == {
        "Document-Title",
        "Document-Groups",
    }
    assert {"200", "201", "401", "413", "415", "422"} <= set(operation["responses"])
    # Both successes have the same body.
    schemas = [
        operation["responses"][code]["content"]["application/json"]["schema"]
        for code in ("200", "201")
    ]
    assert schemas[0] == schemas[1] == {"$ref": "#/components/schemas/DocumentCreated"}


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/documents"),
        ("GET", "/documents?limit=abc"),
        ("GET", f"/documents/{CANARY}"),
        ("GET", "/documents/3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b"),
        ("DELETE", f"/documents/{CANARY}"),
        ("DELETE", "/documents/3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b"),
        ("PUT", f"/documents/{CANARY}"),
        ("PUT", "/documents/3f2b8c1e-5a4d-4e6f-9a7b-0c1d2e3f4a5b"),
    ],
)
def test_reading_and_deleting_need_a_key_before_anything_else_is_looked_at(
    method: str, path: str, caplog: pytest.LogCaptureFixture
) -> None:
    # No key: neither a bad limit nor a bad id is reported, and the database is not asked.
    with caplog.at_level(logging.DEBUG):
        response = send(make_app(), method, path)

    assert response.status_code == 401
    assert_is_envelope(response, ErrorCode.UNAUTHORIZED)
    assert CANARY not in app_log_text(caplog)


def test_the_read_and_delete_routes_are_described_for_the_generated_documentation() -> None:
    paths = send(make_app(), "GET", "/openapi.json").json()["paths"]

    listing = paths["/documents"]["get"]
    assert {"200", "401", "422"} <= set(listing["responses"])
    (limit,) = listing["parameters"]
    assert (limit["name"], limit["in"], limit["required"]) == ("limit", "query", False)
    assert limit["schema"] == {"type": "integer", "minimum": 1, "maximum": 100, "default": 50}
    one = paths["/documents/{document_id}"]
    assert {"200", "401", "404"} <= set(one["get"]["responses"])
    assert {"204", "401", "404"} <= set(one["delete"]["responses"])
    update = one["put"]
    assert {"200", "401", "404", "413", "415", "422", "503", "504"} <= set(update["responses"])
    assert set(update["requestBody"]["content"]) == {"text/markdown", "text/plain"}
    # The title travels in a header; there is no groups header to send.
    headers = [h for h in update["parameters"] if h["in"] == "header"]
    assert [(h["name"], h["required"]) for h in headers] == [("Document-Title", True)]
    schemas = send(make_app(), "GET", "/openapi.json").json()["components"]["schemas"]
    # Exactly this, so the text cannot be added under any name without this test changing.
    assert set(schemas["DocumentOut"]["properties"]) == {
        "id",
        "title",
        "media_type",
        "checksum_sha256",
        "byte_size",
        "version",
        "groups",
        "created_at",
    }
    # An update answers ids and numbers, never the text or the title it was sent.
    assert set(schemas["DocumentUpdated"]["properties"]) == {
        "id",
        "version",
        "checksum_sha256",
        "byte_size",
    }
