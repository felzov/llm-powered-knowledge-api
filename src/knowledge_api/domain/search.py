"""What a search request must look like: `{"query": "...", "k": 5}`, and nothing else.

The body is parsed here, not by the framework, so that it is read only after the caller is
authenticated and every refusal is the one fixed `invalid_request`. The rules are strict: an
unknown field, a `k` sent as `true`, `"5"` or `5.0`, and a query of only whitespace are all
refused, where a lenient parser would guess what was meant.

Two exceptions, kept on purpose: the `Content-Type` is not checked (the caller is identified by
a bearer token, which a cross-site form cannot send, so the header guards nothing here), and a
key sent twice counts with its last value, as JSON parsers commonly do. Neither lets anything
of the request reach a log or a response.
"""

from typing import Final, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from knowledge_api.domain.errors import DomainError, ErrorCode

QUERY_MAX_CHARS: Final = 1000
K_DEFAULT: Final = 5
K_MAX: Final = 20
# The largest body a valid request can need, with room to spare: a query of the most characters,
# each escaped in JSON as a surrogate pair (`😀`, 12 bytes), is 12 000 bytes. A body
# over the cap is refused while it is read, before it is held in memory or parsed.
BODY_MAX_BYTES: Final = 16_384


class SearchRequest(BaseModel):
    # Strict: JSON `true`, `"5"` and `5.0` are not integers here. Input is hidden in validation
    # errors, and the query is left out of `repr`, so neither can carry it into a log line.
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True, hide_input_in_errors=True)

    query: str = Field(min_length=1, max_length=QUERY_MAX_CHARS, repr=False)
    k: int = Field(default=K_DEFAULT, ge=1, le=K_MAX)

    @model_validator(mode="after")
    def _query_is_not_blank(self) -> Self:
        if not self.query.strip():
            raise ValueError("the query is blank")
        return self


def parse_search_request(body: bytes) -> SearchRequest:
    """The request in `body`, or `invalid_request` for anything that is not exactly one."""
    try:
        return SearchRequest.model_validate_json(body)
    except ValidationError:
        raise DomainError(ErrorCode.INVALID_REQUEST) from None
