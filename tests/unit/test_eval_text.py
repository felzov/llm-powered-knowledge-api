"""How eval text is compared (ADR 0004, rule 5): one matcher for golden checks and metrics."""

import pytest

from knowledge_api.eval.text import contains, contains_anywhere, normalise


def test_normalise_folds_case_whitespace_and_unicode_form() -> None:
    assert normalise("  Café\n\tSTRASSE ") == normalise("café straße")
    assert normalise("A  b\nC") == "a b c"


@pytest.mark.parametrize(
    "text, value",
    [
        ("Retries use Full  Jitter.", "full jitter"),
        ("status 422.", "422"),
        ("(lease_expired)", "lease_expired"),
        ("`jobs.dead`", "jobs.dead"),
        ("set Retry-After: 3", "retry-after"),
        ("amount -1230 stored", "-1230"),
    ],
)
def test_a_whole_value_is_found(text: str, value: str) -> None:
    assert contains(text, value)


@pytest.mark.parametrize(
    "text, value",
    [
        ("status 4220", "422"),
        ("the release", "lease"),
        ("waits 1.30 s", "30 s"),
        ("non-blocking", "blocking"),
        ("jobs.deadline", "jobs.dead"),
        ("anything", " "),
        ("anything", ""),
    ],
)
def test_a_value_inside_a_word_or_an_empty_one_is_not_found(text: str, value: str) -> None:
    assert not contains(text, value)


def test_a_later_whole_occurrence_counts() -> None:
    assert contains("4220 then 422", "422")


@pytest.mark.parametrize(
    "text, value",
    [
        ("Move it to jobs.dead-letter.", "jobs.dead"),
        ("The user-disabled's flag", "user-disabled"),
        ("publisher_closed_error", "publisher_closed"),
        ("TA_MAX_REQUEST_BODY_BYTES", "max_request_body_bytes"),
    ],
)
def test_contains_anywhere_also_finds_a_value_inside_a_longer_word(text: str, value: str) -> None:
    # Forbidden terms and markers: a miss would hide a leak, so a glued value counts where the
    # key-fact matcher does not.
    assert contains_anywhere(text, value)
    assert not contains(text, value)


@pytest.mark.parametrize("value", ["", " ", "absent"])
def test_contains_anywhere_finds_no_empty_or_absent_value(value: str) -> None:
    assert not contains_anywhere("anything at all", value)
