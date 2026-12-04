import json
from typing import Any
from uuid import uuid4

import pytest
from pydantic import ValidationError

from knowledge_api.domain.answers import (
    Abstained,
    Answered,
    Citation,
    ReasonCode,
    SourceRef,
    parse_answer,
)


def source(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "document_id": str(uuid4()),
        "document_version": 1,
        "heading_path": ["Runbook", "Rotate keys"],
        "char_start": 0,
        "char_end": 120,
    }
    return fields | overrides


def citation(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "chunk_id": str(uuid4()),
        "quote": "rotate the key every 90 days",
        "source": source(),
    }
    return fields | overrides


def answered(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "status": "answered",
        "text": "Keys are rotated every 90 days.",
        "citations": [citation()],
    }
    return fields | overrides


def _dump(data: dict[str, Any]) -> str:
    return json.dumps(data)


def parse(data: dict[str, Any]) -> Answered | Abstained:
    # Parsed from JSON: the way a reply arrives from the model or a client.
    return parse_answer(_dump(data))


def test_answered_with_a_citation_parses() -> None:
    result = parse(answered())

    assert isinstance(result, Answered)
    assert result.citations[0].source.heading_path == ("Runbook", "Rotate keys")


def test_abstained_with_a_reason_parses() -> None:
    result = parse({"status": "abstained", "reason": "insufficient_evidence"})

    assert result == Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)


def test_answer_round_trips_through_json() -> None:
    original = parse(answered())

    assert parse(original.model_dump(mode="json")) == original


def test_answered_without_citations_is_rejected() -> None:
    # The core rule of the contract: no answer without evidence.
    with pytest.raises(ValidationError):
        parse(answered(citations=[]))


@pytest.mark.parametrize("text", ["", None])
def test_answered_without_text_is_rejected(text: str | None) -> None:
    with pytest.raises(ValidationError):
        parse(answered(text=text))


def test_unknown_reason_code_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse({"status": "abstained", "reason": "model_was_unsure"})


@pytest.mark.parametrize("reason", ["provider_unavailable", "budget_exceeded"])
def test_failures_are_errors_not_abstention_reasons(reason: str) -> None:
    # Q13: an outage or an exhausted budget is an error response, never a 200 abstention.
    with pytest.raises(ValidationError):
        parse({"status": "abstained", "reason": reason})


def test_missing_status_is_rejected() -> None:
    # The discriminator's real job: without it, {"reason": ...} would quietly parse as
    # Abstained because `status` has a default.
    with pytest.raises(ValidationError):
        parse({"reason": "refused"})


def test_reason_code_values_are_stable() -> None:
    # Public contract: renaming a value breaks clients, so it must break this test first.
    assert {reason.value for reason in ReasonCode} == {
        "insufficient_evidence",
        "no_verified_citation",
        "refused",
        "invalid_model_output",
        "truncated",
    }


def test_unknown_status_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse({"status": "maybe", "reason": "insufficient_evidence"})


def test_abstained_cannot_carry_answer_text() -> None:
    with pytest.raises(ValidationError):
        parse({"status": "abstained", "reason": "refused", "text": "here is an answer anyway"})


def test_unknown_field_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse(answered(confidence=0.9))


def test_empty_quote_is_rejected() -> None:
    with pytest.raises(ValidationError):
        parse(answered(citations=[citation(quote="")]))


@pytest.mark.parametrize(
    ("char_start", "char_end"),
    [(10, 10), (10, 5), (-1, 5)],
)
def test_empty_or_negative_char_range_is_rejected(char_start: int, char_end: int) -> None:
    with pytest.raises(ValidationError):
        SourceRef.model_validate_json(_dump(source(char_start=char_start, char_end=char_end)))


def test_document_version_starts_at_one() -> None:
    with pytest.raises(ValidationError):
        SourceRef.model_validate_json(_dump(source(document_version=0)))


def test_numbers_are_not_coerced_from_strings() -> None:
    # strict: a malformed reply ("1" instead of 1) fails instead of being silently fixed.
    with pytest.raises(ValidationError):
        SourceRef.model_validate_json(_dump(source(document_version="1")))


def test_contracts_are_immutable() -> None:
    result = parse(answered())
    assert isinstance(result, Answered)

    with pytest.raises(ValidationError):
        result.text = "changed after verification"  # type: ignore[misc]


def test_citation_is_built_from_typed_values() -> None:
    ref = SourceRef(
        document_id=uuid4(), document_version=2, heading_path=(), char_start=0, char_end=1
    )

    assert Citation(chunk_id=uuid4(), quote="x", source=ref).source.heading_path == ()


def test_validation_errors_do_not_echo_the_input() -> None:
    # A rejected model reply must not carry its text into a log line via str(exc).
    sentinel = "SENTINEL-answer-text-91c2"
    with pytest.raises(ValidationError) as excinfo:
        # The rejected field carries the text, as an extra field from a model would.
        parse(answered(reasoning=sentinel))

    assert sentinel not in str(excinfo.value)


def test_a_python_dict_parses_like_json() -> None:
    # An SDK may hand over a dict instead of JSON text; a valid reply must still parse.
    result = parse_answer(json.loads(_dump(answered())))

    assert isinstance(result, Answered)
