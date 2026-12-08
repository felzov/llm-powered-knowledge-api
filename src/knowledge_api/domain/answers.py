"""The answer contract: what `/ask` returns, and why it may refuse to answer.

An answer is either `Answered` (text plus at least one citation) or `Abstained` (a reason code).
There is no third shape: an answer without a citation cannot be built, so "answered but
unsupported" is not representable. Whether a citation is *true* is checked by the citation
verifier (`domain/citations.py`) before an `Answered` is built; this module only fixes the shape.

Provider outages, timeouts and an exhausted budget are not abstentions: the request failed, so
the API returns an error envelope with an `ErrorCode` instead.
"""

from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictInt, TypeAdapter, model_validator


class ReasonCode(StrEnum):
    """Why the API answered 200 without an answer. Values are a public, stable contract."""

    # Retrieval found nothing close enough, or the model said the sources do not answer it.
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    # The model answered, but none of its citations survived server-side verification.
    NO_VERIFIED_CITATION = "no_verified_citation"
    # The model refused (stop reason `refusal`).
    REFUSED = "refused"
    # The model's reply did not match the answer schema.
    INVALID_MODEL_OUTPUT = "invalid_model_output"
    # The reply hit the output token cap (stop reason `max_tokens`) and may be cut short.
    TRUNCATED = "truncated"


class _Contract(BaseModel):
    # frozen: a verified answer cannot be changed after verification.
    # extra="forbid": an unknown field is an error, not silently dropped.
    # hide_input_in_errors: a rejected reply's text never reaches a log line via str(exc).
    # Numbers are StrictInt ("1" is not 1) instead of model-wide strict mode, which would also
    # refuse a Python dict's lists for tuple fields and so break parsing an SDK object.
    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)


class SourceRef(_Contract):
    """Where a cited chunk lives. The range is the chunk's, not the quote's.

    The quote is matched after normalisation (whitespace, Unicode form), so its exact offsets
    inside the chunk are not tracked; the chunk range always resolves (`chunk.text ==
    document.text[char_start:char_end]`, phase 3).
    """

    document_id: UUID
    document_version: StrictInt = Field(ge=1)
    # Empty for text before the first heading.
    heading_path: tuple[str, ...]
    char_start: StrictInt = Field(ge=0)
    char_end: StrictInt

    @model_validator(mode="after")
    def _range_is_not_empty(self) -> Self:
        if self.char_end <= self.char_start:
            raise ValueError("char_end must be greater than char_start")
        return self


class Citation(_Contract):
    chunk_id: UUID
    quote: str = Field(min_length=1)
    source: SourceRef


class Answered(_Contract):
    status: Literal["answered"] = "answered"
    text: str = Field(min_length=1)
    citations: tuple[Citation, ...] = Field(min_length=1)


class Abstained(_Contract):
    status: Literal["abstained"] = "abstained"
    reason: ReasonCode


# `status` tells the two shapes apart when parsing JSON, so an unknown status is rejected
# instead of falling through to whichever shape happens to fit.
Answer = Annotated[Answered | Abstained, Field(discriminator="status")]

# The one way to parse an answer. Errors are rendered by the outermost validator, so the adapter
# needs `hide_input_in_errors` too, not only the models inside it.
_ANSWER = TypeAdapter[Answered | Abstained](Answer, config=ConfigDict(hide_input_in_errors=True))


def parse_answer(data: str | bytes | object) -> Answered | Abstained:
    """Parse JSON text, or an already-decoded object (e.g. from an SDK), into an `Answer`."""
    if isinstance(data, str | bytes):
        return _ANSWER.validate_json(data)
    return _ANSWER.validate_python(data)
