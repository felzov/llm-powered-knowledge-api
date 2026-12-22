"""What is recorded about one `/ask`: ids, outcome and counts, never text (ADR 0003, rule 9).

The question, the prompt, the answer and the quotes stay out: a log of what every caller asked
is a store of private text. What remains says what happened, with which chunks, which prompt
and model, how long it took and what it cost in tokens.
"""

from dataclasses import dataclass
from typing import Final
from uuid import UUID

from knowledge_api.domain.answers import ReasonCode
from knowledge_api.domain.errors import ErrorCode

ANSWERED: Final = "answered"

# Every outcome a row can have: an answer, an abstention's reason, the provider error that
# ended the request, or a budget that did not allow the call. Migration 0004 checks the column
# against the same list.
OUTCOMES: Final = frozenset(
    {
        ANSWERED,
        *(reason.value for reason in ReasonCode),
        ErrorCode.PROVIDER_UNAVAILABLE.value,
        ErrorCode.PROVIDER_TIMEOUT.value,
        ErrorCode.PROVIDER_ERROR.value,
        ErrorCode.BUDGET_EXCEEDED.value,
    }
)


@dataclass(frozen=True, slots=True)
class QueryLogEntry:
    """One row of `query_log`. Holds no text, so it is safe to show in a log or a traceback."""

    tenant_id: UUID
    principal_id: UUID
    outcome: str
    # The chunks found for the question, nearest first, and those an answer cited (verified).
    retrieved_chunk_ids: tuple[UUID, ...]
    cited_chunk_ids: tuple[UUID, ...]
    # Citations the model gave that failed verification.
    rejected_citations: int
    # Set once the request got as far as the model: asked, or refused by the budget just before
    # (`budget_exceeded`: which model was refused). None when it ended earlier (no evidence, or
    # the question could not be embedded).
    prompt_version: str | None
    model_id: str | None
    latency_ms: int
    # As the provider reported them; None when no reply arrived.
    input_tokens: int | None
    output_tokens: int | None

    def __post_init__(self) -> None:
        # The same rules the table enforces, checked before a connection is used: a wrong entry
        # is a bug in the service, and the database would refuse it anyway.
        if self.outcome not in OUTCOMES:
            raise ValueError("unknown outcome")
        if self.rejected_citations < 0 or self.latency_ms < 0:
            raise ValueError("counts cannot be negative")
        if (self.outcome == ANSWERED) != bool(self.cited_chunk_ids):
            raise ValueError("an answer has citations, and only an answer")
        if not set(self.cited_chunk_ids) <= set(self.retrieved_chunk_ids):
            raise ValueError("a cited chunk must be one that was retrieved")
        if (self.prompt_version is None) != (self.model_id is None):
            raise ValueError("a prompt version and a model id go together")
        if self.prompt_version == "" or self.model_id == "":
            raise ValueError("a prompt version or model id cannot be empty")
        if self.outcome == ANSWERED and self.model_id is None:
            raise ValueError("an answer needs the model that wrote it")
        if (self.input_tokens is None) != (self.output_tokens is None):
            raise ValueError("token counts go together")
        if self.input_tokens is not None and self.model_id is None:
            raise ValueError("tokens without a model call")
        if (self.input_tokens or 0) < 0 or (self.output_tokens or 0) < 0:
            raise ValueError("token counts cannot be negative")
