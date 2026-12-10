"""What the services need from a provider, and nothing more (ADR 0001 C1).

Two Protocols: `Embedder` (vectors for chunks and questions) and `AnswerModel` (one grounded
answer). Each has a real adapter (phases 3 and 4) and a deterministic fake (`fakes.py`). Methods
are async because the real calls are network I/O inside an async request handler.

Failures are raised as `ProviderError` subclasses (`errors.py`), never as SDK exceptions. A reply
that arrived but carries no usable answer (refusal, cut off at the token cap) is *not* an error:
it is a `ModelReply` whose `stop_reason` says so, and the ask service turns it into an abstention.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, model_validator

from knowledge_api.domain.citations import CitedQuote


class Embedder(Protocol):
    @property
    def model_id(self) -> str:
        """Stored next to every vector, so vectors of different models are never compared."""
        ...

    @property
    def dimension(self) -> int: ...

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """One vector per text, in input order."""
        ...

    async def embed_query(self, text: str) -> list[float]: ...


@dataclass(frozen=True, slots=True)
class SourceChunk:
    """A chunk as the model sees it: an id to cite and the text. Only chunks the caller may read
    are ever put into a request: the model must never see text the caller may not read."""

    id: str
    text: str


@dataclass(frozen=True, slots=True)
class AnswerRequest:
    question: str
    sources: tuple[SourceChunk, ...]


class StopReason(StrEnum):
    """Why the model stopped. Only `END_TURN` can carry an answer."""

    END_TURN = "end_turn"
    MAX_TOKENS = "max_tokens"
    REFUSAL = "refusal"


@dataclass(frozen=True, slots=True)
class Usage:
    """Billed tokens as the provider reports them; thinking counts as output (ADR 0001 C)."""

    input_tokens: int
    output_tokens: int

    def __post_init__(self) -> None:
        # Budget accounting (phase 6) adds these up; a negative count would refund spend.
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("token counts cannot be negative")


class ModelOutput(BaseModel):
    """The answer schema the model is asked to fill (structured output, ADR 0001 C-own).

    Citations are unverified here: `domain.citations.verify_quotes` decides which survive.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", hide_input_in_errors=True)

    status: Literal["answered", "insufficient_evidence"]
    answer: str
    citations: tuple[CitedQuote, ...]

    @model_validator(mode="after")
    def _answered_has_text(self) -> Self:
        # Caught here so the adapter maps it to `ModelOutputError` (abstain), instead of the
        # service failing later on `Answered(text="")`. No citations is allowed: the service
        # turns that into `no_verified_citation`.
        if self.status == "answered" and not self.answer.strip():
            raise ValueError("an answered output needs answer text")
        return self


@dataclass(frozen=True, slots=True)
class ModelReply:
    stop_reason: StopReason
    usage: Usage
    # Present exactly when the model finished normally: a refusal or a cut-off reply has no
    # answer to read, even if some text came back.
    output: ModelOutput | None

    def __post_init__(self) -> None:
        # The SDK reports `stop_reason` as a plain str: convert it, so an unknown value is an
        # error and "end_turn" the string is checked like the enum member.
        object.__setattr__(self, "stop_reason", StopReason(self.stop_reason))
        if (self.output is not None) != (self.stop_reason is StopReason.END_TURN):
            raise ValueError("a reply has output exactly when stop_reason is end_turn")


class AnswerModel(Protocol):
    @property
    def model_id(self) -> str: ...

    async def answer(self, request: AnswerRequest) -> ModelReply: ...
