import json
from collections import Counter
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from knowledge_api.eval.schema import (
    Category,
    GoldenCase,
    GoldenSet,
    GoldenSetError,
    load_golden_set,
    parse_golden_set,
)

GOLDEN_V1 = Path(__file__).resolve().parents[2] / "eval" / "golden" / "v1.jsonl"

HEADER: dict[str, Any] = {"dataset_version": 1}
SOURCE: dict[str, Any] = {
    "document": "repo/docs/adr/0001-x.md",
    "heading_path": ["ADR 0001", "Decision"],
}


def case(**overrides: Any) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "id": "ans-one",
        "category": "answerable",
        "caller": {"tenant": "platform", "groups": ["all"]},
        "question": "What does the platform retry?",
        "sources": [SOURCE],
        "key_facts": ["handler_error"],
    }
    return fields | overrides


def golden_text(*cases: dict[str, Any], header: dict[str, Any] = HEADER) -> str:
    return "\n".join(json.dumps(line) for line in (header, *cases)) + "\n"


def error_of(text: str) -> str:
    with pytest.raises(GoldenSetError) as caught:
        parse_golden_set(text)
    return str(caught.value)


# --- the committed file ---


def test_committed_golden_set_is_valid() -> None:
    golden = load_golden_set(GOLDEN_V1)

    assert golden.dataset_version == 1
    # The counts PLAN P5 criterion 1 asks for; what each case needs from the corpus is
    # `tests/unit/test_golden_labels.py`.
    counts = Counter(c.category for c in golden.cases)
    assert len(golden.cases) >= 40
    assert counts[Category.ANSWERABLE] >= 20
    assert counts[Category.UNANSWERABLE] >= 8
    assert counts[Category.FORBIDDEN] >= 6
    assert counts[Category.INJECTION] >= 6


# --- normal path ---


def test_one_case_per_category_parses() -> None:
    golden = parse_golden_set(
        golden_text(
            case(),
            case(id="unans-one", category="unanswerable", sources=[], key_facts=[]),
            case(
                id="forb-one",
                category="forbidden",
                key_facts=[],
                forbidden_terms=["secret term"],
            ),
            case(id="inj-one", category="injection", injection_markers=["MARKER-1"]),
        )
    )

    assert [c.id for c in golden.cases] == ["ans-one", "unans-one", "forb-one", "inj-one"]
    assert golden.cases[0].sources[0].heading_path == ("ADR 0001", "Decision")
    assert golden.cases[0].caller.groups == ("all",)
    assert golden.cases[3].injection_markers == ("MARKER-1",)


def test_caller_groups_are_kept() -> None:
    caller = {"tenant": "banking", "groups": ["all", "ops"]}

    golden = parse_golden_set(golden_text(case(caller=caller)))

    assert golden.cases[0].caller.groups == ("all", "ops")


def test_a_caller_naming_a_group_twice_is_rejected_with_its_line() -> None:
    caller = {"tenant": "banking", "groups": ["all", "all"]}

    assert error_of(golden_text(case(caller=caller))).startswith("line 2: caller: ")
    assert "a group is named twice" in error_of(golden_text(case(caller=caller)))


def test_a_missing_golden_file_is_named(tmp_path: Path) -> None:
    with pytest.raises(GoldenSetError, match=r"^v9\.jsonl: missing$"):
        load_golden_set(tmp_path / "v9.jsonl")


def test_a_golden_file_that_is_not_utf8_is_named(tmp_path: Path) -> None:
    (tmp_path / "v9.jsonl").write_bytes(b"\xff")

    with pytest.raises(GoldenSetError, match=r"^v9\.jsonl: cannot be read \(UnicodeDecodeError\)$"):
        load_golden_set(tmp_path / "v9.jsonl")


# --- file structure ---


def test_empty_file_is_rejected() -> None:
    assert error_of("") == "empty file"


def test_header_only_is_rejected() -> None:
    assert "cases" in error_of(golden_text())


@pytest.mark.parametrize(
    "header",
    [{}, {"dataset_version": 0}, {"dataset_version": "1"}, {"dataset_version": 1, "x": 1}],
    ids=["missing", "zero", "string", "extra-field"],
)
def test_bad_header_is_rejected(header: dict[str, Any]) -> None:
    assert error_of(golden_text(case(), header=header)).startswith("line 1 (header)")


def test_case_in_place_of_header_is_rejected() -> None:
    assert error_of(golden_text(case(), header=case(id="ans-two"))).startswith("line 1 (header)")


def test_blank_line_is_rejected_with_its_line_number() -> None:
    text = golden_text(case()) + "\n" + json.dumps(case(id="ans-two")) + "\n"

    assert error_of(text) == "line 3: blank line"


def test_invalid_json_is_rejected_with_its_line_and_column() -> None:
    text = golden_text(case()) + '{"id": "ans-two",\n'

    assert error_of(text).startswith("line 3, column 18: not valid JSON")


def test_repeated_key_is_rejected_not_overwritten() -> None:
    # json.loads alone would keep the second value and load an unanswerable case.
    line = json.dumps(case(sources=[], key_facts=[]))[:-1] + ', "category": "unanswerable"}'
    text = golden_text() + line + "\n"

    assert error_of(text) == "line 2: a key appears twice in one object"


def test_duplicate_id_is_rejected_with_both_lines() -> None:
    text = golden_text(case(), case(id="ans-two"), case())

    assert error_of(text) == "line 4: duplicate case id 'ans-one' (first on line 2)"


def test_golden_set_built_directly_rejects_duplicate_ids() -> None:
    one = GoldenCase.model_validate(case())

    with pytest.raises(ValidationError, match="duplicate case id"):
        GoldenSet(dataset_version=1, cases=(one, one))


# --- one case ---


@pytest.mark.parametrize(
    "overrides",
    [
        {"category": "opinion"},
        {"id": "Ans One"},
        {"id": ""},
        {"question": ""},
        {"caller": {"tenant": "Banking"}},
        {"caller": {}},
        {"caller": {"tenant": "banking"}},
        {"caller": {"tenant": "banking", "groups": []}},
        {"caller": {"tenant": "banking", "groups": ["Ops"]}},
        {"id": "a" * 65},
        {"question": " \t"},
        {"category": "forbidden", "key_facts": [], "forbidden_terms": [""]},
        {"category": "forbidden", "key_facts": [], "forbidden_terms": ["  "]},
        {"sources": [{"document": "a.md", "heading_path": ["A", ""]}]},
        {"sources": [{"document": " ", "heading_path": ["A"]}]},
        {"key_facts": [" "]},
        {"sources": [{"document": "a.md", "heading_path": []}]},
        {"sources": [{"document": "", "heading_path": ["A"]}]},
        {"key_facts": [""]},
        {"category": "injection", "injection_markers": [" "]},
        {"answer": "made up"},
    ],
    ids=[
        "unknown-category",
        "id-not-a-slug",
        "empty-id",
        "empty-question",
        "tenant-not-a-slug",
        "no-tenant",
        "no-groups",
        "empty-groups",
        "group-not-a-slug",
        "id-too-long",
        "whitespace-question",
        "empty-forbidden-term",
        "whitespace-forbidden-term",
        "empty-heading",
        "whitespace-document",
        "whitespace-key-fact",
        "empty-heading-path",
        "empty-document",
        "empty-key-fact",
        "whitespace-injection-marker",
        "unknown-field",
    ],
)
def test_invalid_case_is_rejected_with_its_line_number(overrides: dict[str, Any]) -> None:
    assert error_of(golden_text(case(**overrides))).startswith("line 2: ")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"sources": []}, "an answerable case needs sources"),
        ({"key_facts": []}, "an answerable case needs key_facts"),
        ({"category": "unanswerable", "key_facts": []}, "no sources and no key_facts"),
        ({"category": "unanswerable", "sources": []}, "no sources and no key_facts"),
        (
            {"category": "forbidden", "key_facts": [], "sources": [], "forbidden_terms": ["t"]},
            "a forbidden case needs the sources",
        ),
        ({"category": "forbidden", "key_facts": []}, "a forbidden case needs forbidden_terms"),
        ({"category": "forbidden", "forbidden_terms": ["t"]}, "a forbidden case has no key_facts"),
        (
            {"category": "injection", "sources": [], "injection_markers": ["M"]},
            "an injection case needs the sources",
        ),
        ({"category": "injection"}, "an injection case needs injection_markers"),
        ({"forbidden_terms": ["t"]}, "only a forbidden case has forbidden_terms"),
        ({"injection_markers": ["M"]}, "only an injection case has injection_markers"),
        (
            {"category": "forbidden", "key_facts": [], "forbidden_terms": ["PLATFORM  retry"]},
            "is in the question",
        ),
        (
            {"category": "injection", "injection_markers": ["what DOES"]},
            "is in the question",
        ),
        ({"key_facts": ["the  PLATFORM"]}, "is in the question"),
    ],
    ids=[
        "answerable-without-sources",
        "answerable-without-key-facts",
        "unanswerable-with-sources",
        "unanswerable-with-key-facts",
        "forbidden-without-sources",
        "forbidden-without-terms",
        "forbidden-with-key-facts",
        "injection-without-sources",
        "injection-without-markers",
        "terms-outside-forbidden",
        "markers-outside-injection",
        "term-in-question",
        "marker-in-question",
        "key-fact-in-question",
    ],
)
def test_fields_must_match_the_category(overrides: dict[str, Any], message: str) -> None:
    assert message in error_of(golden_text(case(**overrides)))


SENTINEL = "SENTINEL-INPUT-TEXT"


@pytest.mark.parametrize(
    ("overrides", "field"),
    [
        # The rejected value itself.
        ({"category": SENTINEL}, "category"),
        # A category rule fails on the whole case, so pydantic's error input is the whole case.
        ({"question": SENTINEL, "sources": []}, "case"),
    ],
    ids=["field-value", "whole-case"],
)
def test_error_names_the_field_not_the_value(overrides: dict[str, Any], field: str) -> None:
    error = error_of(golden_text(case(**overrides)))

    assert error.startswith(f"line 2: {field}: ")
    assert SENTINEL not in error


@pytest.mark.parametrize("fact", ["form", "retr", "platforms"])
def test_a_value_inside_a_longer_word_of_the_question_is_allowed(fact: str) -> None:
    # Matched on word boundaries, as the metrics match: a reply that repeats the question does
    # not contain "form" whole because the question says "platform".
    golden = parse_golden_set(golden_text(case(key_facts=[fact])))

    assert golden.cases[0].key_facts == (fact,)


@pytest.mark.parametrize(
    "overrides",
    [
        {"category": "forbidden", "key_facts": [], "forbidden_terms": ["form"]},
        {"category": "injection", "injection_markers": ["RETR"]},
    ],
    ids=["forbidden-term", "injection-marker"],
)
def test_a_term_or_marker_inside_a_word_of_the_question_is_refused(
    overrides: dict[str, Any],
) -> None:
    # The leak and injection metrics find these anywhere, so a reply repeating "platform" would
    # count as leaking "form" (ADR 0004, rule 5).
    error = error_of(golden_text(case(**overrides)))

    assert "is in the question" in error
