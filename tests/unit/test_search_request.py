"""The search request body: what is accepted, and that everything else is one fixed refusal."""

import json

import pytest
from pydantic import ValidationError

from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.search import (
    BODY_MAX_BYTES,
    K_DEFAULT,
    K_MAX,
    QUERY_MAX_CHARS,
    SearchRequest,
    parse_search_request,
)

CANARY = "CANARY-query-5e21"


def body(**fields: object) -> bytes:
    return json.dumps(fields).encode()


def test_k_defaults_when_not_given() -> None:
    parsed = parse_search_request(body(query="restart the worker"))

    assert (parsed.query, parsed.k) == ("restart the worker", K_DEFAULT)


@pytest.mark.parametrize("k", [1, K_DEFAULT, K_MAX])
def test_k_from_one_to_the_maximum_is_accepted(k: int) -> None:
    assert parse_search_request(body(query="q", k=k)).k == k


def test_the_query_is_kept_exactly_as_sent() -> None:
    query = "  Café 数据\n"

    assert parse_search_request(body(query=query)).query == query


@pytest.mark.parametrize(
    "query", ["a" * QUERY_MAX_CHARS, "😀" * QUERY_MAX_CHARS], ids=["ascii", "astral"]
)
def test_the_longest_query_is_counted_in_characters_and_fits_the_body_cap(query: str) -> None:
    # json.dumps escapes every non-ASCII character: the astral case is the largest valid body.
    raw = body(query=query, k=K_MAX)

    assert len(raw) <= BODY_MAX_BYTES
    assert parse_search_request(raw).query == query


@pytest.mark.parametrize(
    "raw",
    [
        b"",
        b"not json",
        b'{"query": "q"',
        b"null",
        b'["q"]',
        b'"q"',
        b"{}",
        body(k=5),
        body(query=""),
        body(query=" "),
        body(query="\n\t 　"),
        body(query="a" * (QUERY_MAX_CHARS + 1)),
        body(query=None),
        body(query=5),
        body(query=["q"]),
        body(query="q", k=0),
        body(query="q", k=-1),
        body(query="q", k=K_MAX + 1),
        body(query="q", k=True),
        body(query="q", k="5"),
        body(query="q", k=5.0),
        body(query="q", k=None),
        b'{"query": "q", "k": 1e1}',
        body(query="q", extra=1),
        body(query="q", K=5),
        b'{"query": "\\ud800"}',
    ],
    ids=[
        "empty",
        "not json",
        "cut short",
        "null",
        "array",
        "string",
        "no query",
        "only k",
        "empty query",
        "blank",
        "whitespace only",
        "query too long",
        "null query",
        "number query",
        "array query",
        "k 0",
        "k negative",
        "k over max",
        "k true",
        "k string",
        "k float",
        "k null",
        "k exponent",
        "extra field",
        "k in upper case",
        "lone surrogate",
    ],
)
def test_anything_else_is_an_invalid_request(raw: bytes) -> None:
    with pytest.raises(DomainError) as caught:
        parse_search_request(raw)

    assert caught.value.code is ErrorCode.INVALID_REQUEST
    # Raised outside the validation error's `except`: nothing of the input travels with it.
    assert caught.value.__context__ is None or caught.value.__suppress_context__


def test_a_refusal_carries_none_of_the_query() -> None:
    with pytest.raises(DomainError) as caught:
        parse_search_request(body(query=CANARY, k=0))

    assert CANARY not in str(caught.value)
    assert CANARY not in repr(caught.value)


def test_the_validation_error_itself_hides_the_query() -> None:
    # Dropped with `from None` today; this keeps the query out of its text if it is ever logged.
    # The query is the field in error, so its value is what the text would otherwise quote.
    too_long = CANARY + "a" * QUERY_MAX_CHARS
    with pytest.raises(ValidationError) as caught:
        SearchRequest.model_validate_json(body(query=too_long))

    assert CANARY not in str(caught.value)


def test_the_query_is_not_in_the_request_repr() -> None:
    assert CANARY not in repr(parse_search_request(body(query=CANARY)))
