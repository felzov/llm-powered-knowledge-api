"""The ask request body: what is accepted, and that everything else is one fixed refusal."""

import json

import pytest

from knowledge_api.domain.ask import (
    BODY_MAX_BYTES,
    K_MAX,
    QUESTION_MAX_CHARS,
    parse_ask_request,
)
from knowledge_api.domain.errors import DomainError, ErrorCode

CANARY = "CANARY-question-7a3e"


def body(**fields: object) -> bytes:
    return json.dumps(fields).encode()


def test_k_is_left_to_the_server_when_not_given() -> None:
    parsed = parse_ask_request(body(question="When do backups run?"))

    assert (parsed.question, parsed.k) == ("When do backups run?", None)


@pytest.mark.parametrize("k", [1, 5, K_MAX])
def test_k_from_one_to_the_maximum_is_accepted(k: int) -> None:
    assert parse_ask_request(body(question="q", k=k)).k == k


def test_the_limits_are_the_planned_ones() -> None:
    # P4-D4, written out: a test that only used the constants would follow any change to them.
    assert parse_ask_request(body(question="q", k=10)).k == 10
    with pytest.raises(DomainError):
        parse_ask_request(body(question="q", k=11))
    assert len(parse_ask_request(body(question="x" * 1000)).question) == 1000
    with pytest.raises(DomainError):
        parse_ask_request(body(question="x" * 1001))


def test_the_question_is_kept_exactly_as_sent() -> None:
    question = "  Café 数据\n"

    assert parse_ask_request(body(question=question)).question == question


def test_a_question_of_the_most_characters_is_accepted() -> None:
    assert len(parse_ask_request(body(question="x" * QUESTION_MAX_CHARS)).question) == 1000


@pytest.mark.parametrize(
    "content",
    [
        body(),
        body(question=""),
        body(question=" \n\t "),
        body(question="x" * (QUESTION_MAX_CHARS + 1)),
        body(question="q", k=0),
        body(question="q", k=K_MAX + 1),
        body(question="q", k=-1),
        body(question="q", k="5"),
        body(question="q", k=5.0),
        body(question="q", k=True),
        body(question="q", k=None),
        body(question=5),
        body(question="q", query="q"),
        body(question=CANARY, extra=True),
        b"[]",
        b"not json",
        b"",
    ],
    ids=[
        "no-question",
        "empty",
        "blank",
        "too-long",
        "k-zero",
        "k-over-max",
        "k-negative",
        "k-string",
        "k-float",
        "k-bool",
        "k-null",
        "question-number",
        "unknown-field",
        "unknown-field-with-canary",
        "array",
        "not-json",
        "empty-body",
    ],
)
def test_anything_else_is_the_one_fixed_refusal(content: bytes) -> None:
    with pytest.raises(DomainError) as caught:
        parse_ask_request(content)

    assert caught.value.code is ErrorCode.INVALID_REQUEST
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert CANARY not in str(caught.value)


def test_the_question_is_not_in_the_requests_repr() -> None:
    assert CANARY not in repr(parse_ask_request(body(question=CANARY)))


def test_the_longest_valid_body_fits_under_the_cap() -> None:
    # Every character escaped as a surrogate pair: the worst case JSON can make of a question.
    # A code point outside the BMP counts as one character and is written as two `\uXXXX`.
    longest = json.dumps({"question": "😀" * QUESTION_MAX_CHARS, "k": K_MAX})

    assert 12_000 < len(longest.encode()) <= BODY_MAX_BYTES
    assert parse_ask_request(longest.encode()).k == K_MAX
