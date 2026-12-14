"""What an ask request must look like: `{"question": "...", "k": 5}`, and nothing else.

Parsed like a search request (`domain/search.py`), with the same strictness and the same two
exceptions kept on purpose (the `Content-Type` is not checked; a key sent twice counts with its
last value). `k` is how many passages the model may see: at most `K_MAX`, fewer than search
allows, because every passage is sent to the model and paid for. Left out, the server's
`ASK_TOP_K` applies.
"""

from typing import Annotated, Final, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    WithJsonSchema,
    field_validator,
    model_validator,
)

from knowledge_api.domain.errors import DomainError, ErrorCode

QUESTION_MAX_CHARS: Final = 1000
K_MAX: Final = 10
# The same cap as search: a question of the most characters, each escaped in JSON as a surrogate
# pair (12 bytes), is 12 000 bytes.
BODY_MAX_BYTES: Final = 16_384


class AskRequest(BaseModel):
    # Strict: JSON `true`, `"5"` and `5.0` are not integers here. Input is hidden in validation
    # errors, and the question is left out of `repr`, so neither can carry it into a log line.
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    question: str = Field(min_length=1, max_length=QUESTION_MAX_CHARS, repr=False)
    # Left out, the server's default applies; sent as `null`, it is refused like any non-integer
    # (the check runs only on a value that was sent, never on the default). `None` is how "left
    # out" is held, not a value a client may send, so the published schema is only an integer: a
    # client generated from `/openapi.json` would otherwise send `null` and get 422.
    k: Annotated[
        int | None,
        WithJsonSchema({"type": "integer", "minimum": 1, "maximum": K_MAX}),
    ] = Field(default=None, ge=1, le=K_MAX)

    @field_validator("k", mode="before")
    @classmethod
    def _k_is_not_null(cls, value: object) -> object:
        if value is None:
            raise ValueError("k must be an integer when given")
        return value

    @model_validator(mode="after")
    def _question_is_not_blank(self) -> Self:
        if not self.question.strip():
            raise ValueError("the question is blank")
        return self


def parse_ask_request(body: bytes) -> AskRequest:
    """The request in `body`, or `invalid_request` for anything that is not exactly one."""
    try:
        return AskRequest.model_validate_json(body)
    except ValidationError:
        raise DomainError(ErrorCode.INVALID_REQUEST) from None
