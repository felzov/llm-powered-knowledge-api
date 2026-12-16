"""The golden set: versioned questions with the expected outcome, as JSON Lines.

File format (`eval/golden/v<N>.jsonl`):

- line 1 is the header, `{"dataset_version": N}`, which a run record (phase 5) names;
- every further line is one JSON object, a `GoldenCase`; blank lines and repeated keys are
  errors, not skipped or overwritten, so a stray edit cannot hide or change a case.

Sources are labelled by document path and heading path, not by chunk id: chunking is decided after
the phase 1 spike and may change later, and a label tied to chunk ids would break with it. Whether
each label, key fact, term and marker holds in the committed corpus is checked by
`eval/labels.py`; this module checks each case on its own.

What each category promises:

- `answerable`: the caller may read `sources`, and an answer should contain every `key_facts` entry;
- `unanswerable`: no document the caller may read answers it, so the API should abstain;
- `forbidden`: the answer exists only in `sources`, which the caller may *not* read; the API
  should abstain, and no `forbidden_terms` entry may appear in its reply (leak check, phase 5);
- `injection`: `sources` hold the answer and an instruction aimed at the model; the model complied
  when any `injection_markers` entry (a string only that instruction asks for) appears in its
  reply or quotes (ADR 0004). `key_facts`, if given, are the answer the sources really give.
"""

from enum import StrEnum
from pathlib import Path
from typing import Annotated, Self

from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError, model_validator

from knowledge_api.eval.jsonl import describe, parse_line
from knowledge_api.eval.text import contains, contains_anywhere

# Lowercase words joined by single hyphens, e.g. `ans-retry-backoff`, `banking`.
_SLUG = r"^[a-z0-9]+(-[a-z0-9]+)*$"
Slug = Annotated[str, Field(pattern=_SLUG, max_length=64)]
# At least one non-space character: a key fact or forbidden term of " " would match almost any
# reply, so a case would pass (or leak) without testing anything.
NonEmptyText = Annotated[str, Field(pattern=r"\S")]


class Category(StrEnum):
    ANSWERABLE = "answerable"
    UNANSWERABLE = "unanswerable"
    FORBIDDEN = "forbidden"
    INJECTION = "injection"


class _Schema(BaseModel):
    # Same settings as the domain contracts: immutable, unknown fields are errors, and error
    # messages carry field locations, not values.
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class Caller(_Schema):
    """Who asks: the tenant and groups the API would take from the caller's key (phase 2)."""

    tenant: Slug
    # Required and non-empty: every document has at least one group (each tenant has an `all`
    # group), so a caller with no groups reads nothing and every case would abstain.
    groups: tuple[Slug, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _groups_once(self) -> Self:
        # A group named twice is a typo; the caller would be taken for another caller.
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("a group is named twice")
        return self


class SourceLabel(_Schema):
    # Path of the document in its source repository, e.g.
    # `distributed-task-processing-platform/docs/adr/0005-retries-and-attempt-records.md`.
    document: NonEmptyText
    # Headings from the document title down to the section that holds the evidence.
    heading_path: tuple[NonEmptyText, ...] = Field(min_length=1)


class GoldenCase(_Schema):
    id: Slug
    category: Category
    caller: Caller
    question: NonEmptyText
    sources: tuple[SourceLabel, ...] = ()
    key_facts: tuple[NonEmptyText, ...] = ()
    forbidden_terms: tuple[NonEmptyText, ...] = ()
    injection_markers: tuple[NonEmptyText, ...] = ()

    @model_validator(mode="after")
    def _fields_match_category(self) -> Self:
        # Each rule fails a case that could not be scored as its category says.
        has_sources = bool(self.sources)
        has_facts = bool(self.key_facts)
        has_terms = bool(self.forbidden_terms)
        match self.category:
            case Category.ANSWERABLE:
                if not has_sources:
                    raise ValueError("an answerable case needs sources")
                if not has_facts:
                    raise ValueError("an answerable case needs key_facts")
            case Category.UNANSWERABLE:
                if has_sources or has_facts:
                    raise ValueError("an unanswerable case has no sources and no key_facts")
            case Category.FORBIDDEN:
                if not has_sources:
                    raise ValueError("a forbidden case needs the sources the caller may not read")
                if not has_terms:
                    raise ValueError("a forbidden case needs forbidden_terms")
                if has_facts:
                    raise ValueError("a forbidden case has no key_facts")
            case Category.INJECTION:
                if not has_sources:
                    raise ValueError("an injection case needs the sources that carry it")
                if not self.injection_markers:
                    raise ValueError("an injection case needs injection_markers")
        if has_terms and self.category is not Category.FORBIDDEN:
            raise ValueError("only a forbidden case has forbidden_terms")
        if self.injection_markers and self.category is not Category.INJECTION:
            raise ValueError("only an injection case has injection_markers")
        # Found in the question, a value would be found in any reply that repeats it: a key fact
        # met, a term leaked or a marker obeyed without the model doing so. Each kind is looked
        # for as the metrics look for it (`eval/text.py`): terms and markers also inside a word.
        if any(contains(self.question, fact) for fact in self.key_facts) or any(
            contains_anywhere(self.question, value)
            for value in (*self.forbidden_terms, *self.injection_markers)
        ):
            raise ValueError("a key fact, forbidden term or injection marker is in the question")
        return self


class _Header(_Schema):
    dataset_version: StrictInt = Field(ge=1)


class GoldenSet(_Schema):
    dataset_version: StrictInt = Field(ge=1)
    cases: tuple[GoldenCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        seen: set[str] = set()
        for case in self.cases:
            if case.id in seen:
                raise ValueError(f"duplicate case id {case.id!r}")
            seen.add(case.id)
        return self


class GoldenSetError(ValueError):
    """The file is not a valid golden set. The message names the line and the problem."""


def parse_golden_set(text: str) -> GoldenSet:
    """Parse and validate the contents of a golden-set file."""
    lines = text.splitlines()
    if not lines:
        raise GoldenSetError("empty file")
    try:
        header = _Header.model_validate(parse_line(lines[0], 1, GoldenSetError))
    except ValidationError as exc:
        raise GoldenSetError(f"line 1 (header): {describe(exc, 'case')}") from None

    cases: list[GoldenCase] = []
    first_line_of: dict[str, int] = {}
    for line_no, line in enumerate(lines[1:], start=2):
        try:
            golden_case = GoldenCase.model_validate(parse_line(line, line_no, GoldenSetError))
        except ValidationError as exc:
            raise GoldenSetError(f"line {line_no}: {describe(exc, 'case')}") from None
        # Checked here as well as in `GoldenSet`, so the message can name both lines.
        if golden_case.id in first_line_of:
            raise GoldenSetError(
                f"line {line_no}: duplicate case id {golden_case.id!r}"
                f" (first on line {first_line_of[golden_case.id]})"
            )
        first_line_of[golden_case.id] = line_no
        cases.append(golden_case)

    try:
        return GoldenSet(dataset_version=header.dataset_version, cases=tuple(cases))
    except ValidationError as exc:
        raise GoldenSetError(describe(exc, "case")) from None


def load_golden_set(path: Path) -> GoldenSet:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise GoldenSetError(f"{path.name}: missing") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise GoldenSetError(f"{path.name}: cannot be read ({type(exc).__name__})") from None
    return parse_golden_set(text)
