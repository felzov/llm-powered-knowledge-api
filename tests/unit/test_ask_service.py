"""The ask service with the data layer replaced: every way a request can end, and what it records.

Retrieval itself (who may read what) is tested against PostgreSQL in
`tests/integration/test_retrieval.py`; the whole path with a real database in
`tests/integration/test_ask.py`. Here the model is the scripted `FakeAnswerModel`: these tests
prove the pipeline, never answer quality.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager, suppress
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import OperationalError

from knowledge_api.domain.answers import Abstained, Answered, ReasonCode
from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.links import REMOVED, escape_markup
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.domain.query_log import QueryLogEntry
from knowledge_api.domain.retrieval import RetrievedChunk, RetrievedPassage
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel, FakeEmbedder
from knowledge_api.providers.protocols import (
    AnswerModel,
    AnswerRequest,
    ModelOutput,
    ModelReply,
    StopReason,
    Usage,
)
from knowledge_api.services import ask as service_module
from knowledge_api.services.ask import AskService
from knowledge_api.services.budget import BudgetExceededError

CANARY = "CANARY-question-5e21"
PRINCIPAL = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))
USAGE = Usage(input_tokens=900, output_tokens=60)
TEXTS = [
    "The nightly backup starts at two in the morning and keeps fourteen copies.",
    "Restores are tested every Friday against the staging database cluster.",
    "Runbook: https://wiki.example.com/backups lists the operators on call.",
]
QUOTE_0 = "nightly backup starts at two in the morning"
QUOTE_1 = "Restores are tested every Friday"
QUOTE_2 = "lists the operators on call"


def passage(index: int, score: float) -> RetrievedPassage:
    return RetrievedPassage(
        chunk=RetrievedChunk(
            chunk_id=uuid4(),
            document_id=uuid4(),
            document_version=index + 1,
            title="Runbook",
            heading_path=("Runbook", f"Part {index}"),
            char_start=index * 100,
            char_end=index * 100 + len(TEXTS[index]),
            score=score,
        ),
        text=TEXTS[index],
    )


FOUND = [passage(0, 0.9), passage(1, 0.7), passage(2, 0.6)]


def ids(passages: Sequence[RetrievedPassage]) -> tuple[UUID, ...]:
    return tuple(p.chunk.chunk_id for p in passages)


def answered(answer: str, *cited: tuple[str, str], usage: Usage = USAGE) -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=usage,
        output=ModelOutput(
            status="answered",
            answer=answer,
            citations=tuple(CitedQuote(chunk_id=s, quote=q) for s, q in cited),
        ),
    )


def stopped(reason: StopReason) -> ModelReply:
    return ModelReply(stop_reason=reason, usage=USAGE, output=None)


class FakeEngine:
    def __init__(self) -> None:
        self.connections = 0
        self.transactions = 0

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[str]:
        self.connections += 1
        yield "read"

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[str]:
        self.transactions += 1
        yield "write"


class Data:
    """Stands in for `retrieve_visible_passages` and `insert_query_log`."""

    def __init__(self, found: Sequence[RetrievedPassage], write_error: Exception | None) -> None:
        self.found = list(found)
        self.write_error = write_error
        self.retrievals: list[dict[str, Any]] = []
        self.entries: list[QueryLogEntry] = []

    async def retrieve(
        self,
        connection: str,
        principal: Principal,
        query_vector: Sequence[float],
        model_id: str,
        k: int,
    ) -> list[RetrievedPassage]:
        self.retrievals.append({"connection": connection, "principal": principal, "k": k})
        return self.found

    async def insert(self, connection: str, entry: QueryLogEntry) -> None:
        assert connection == "write"
        if self.write_error is not None:
            raise self.write_error
        self.entries.append(entry)


class Setup:
    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        script: Sequence[ModelReply | ProviderError] = (),
        *,
        found: Sequence[RetrievedPassage] = FOUND,
        embedder_faults: Sequence[ProviderError] = (),
        write_error: Exception | None = None,
        min_score: float = 0.5,
    ) -> None:
        self.data = Data(found, write_error)
        monkeypatch.setattr(service_module, "retrieve_visible_passages", self.data.retrieve)
        monkeypatch.setattr(service_module, "insert_query_log", self.data.insert)
        self.engine = FakeEngine()
        self.embedder = FakeEmbedder(faults=embedder_faults)
        self.model = FakeAnswerModel(script)
        # What `model_for` hands out instead of `model`, if set (a wrapper around it, say).
        self.serve: AnswerModel | None = None
        # Who each request's model was built for (a budget wrapper charges that tenant).
        self.built_for: list[Principal] = []
        self.service = AskService(
            self.engine,  # type: ignore[arg-type]
            self.embedder,
            self._model_for,
            min_score=min_score,
        )

    def _model_for(self, principal: Principal) -> AnswerModel:
        self.built_for.append(principal)
        return self.model if self.serve is None else self.serve

    def ask(self, principal: Principal = PRINCIPAL, k: int = 5) -> Answered | Abstained:
        return asyncio.run(self.service.ask(principal, CANARY, k))

    @property
    def entry(self) -> QueryLogEntry:
        assert len(self.data.entries) == 1
        return self.data.entries[0]


def test_a_verified_answer_carries_where_each_quote_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(
        monkeypatch, [answered("Backups run at 02:00.", ("S1", QUOTE_0), ("S2", QUOTE_1))]
    )

    result = setup.ask(k=3)

    assert isinstance(result, Answered)
    assert result.text == "Backups run at 02:00."
    assert [c.chunk_id for c in result.citations] == list(ids(FOUND[:2]))
    assert [c.quote for c in result.citations] == [QUOTE_0, QUOTE_1]
    second = result.citations[1].source
    chunk = FOUND[1].chunk
    assert (second.document_id, second.document_version, second.heading_path) == (
        chunk.document_id,
        chunk.document_version,
        chunk.heading_path,
    )
    assert (second.char_start, second.char_end) == (chunk.char_start, chunk.char_end)
    assert setup.data.retrievals[0]["k"] == 3


def test_the_model_sees_the_question_and_the_passages_as_short_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(monkeypatch, [answered("Backups run at 02:00.", ("S1", QUOTE_0))])

    setup.ask()

    (request,) = setup.model.requests
    assert request.question == CANARY
    assert [(s.id, s.text) for s in request.sources] == [
        ("S1", TEXTS[0]),
        ("S2", TEXTS[1]),
        ("S3", TEXTS[2]),
    ]


def test_an_answer_is_recorded_with_ids_prompt_model_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(
        monkeypatch,
        [answered("Backups run at 02:00.", ("S2", QUOTE_1), ("S9", QUOTE_0), ("S1", "two"))],
    )

    setup.ask()

    entry = setup.entry
    assert (entry.tenant_id, entry.principal_id) == (PRINCIPAL.tenant_id, PRINCIPAL.id)
    assert entry.outcome == "answered"
    assert entry.retrieved_chunk_ids == ids(FOUND)
    assert entry.cited_chunk_ids == ids(FOUND[1:2])
    assert entry.rejected_citations == 2
    assert (entry.prompt_version, entry.model_id) == (PROMPT_VERSION, "fake-answer-model-v1")
    assert (entry.input_tokens, entry.output_tokens) == (900, 60)
    assert entry.latency_ms >= 0
    assert setup.engine.transactions == 1


@pytest.mark.parametrize(
    ("found", "min_score"),
    [([], 0.5), ([passage(0, 0.49), passage(1, 0.3)], 0.5), (FOUND, 0.95)],
    ids=["nothing-found", "best-below-threshold", "higher-threshold"],
)
def test_too_little_evidence_abstains_without_asking_the_model(
    monkeypatch: pytest.MonkeyPatch, found: list[RetrievedPassage], min_score: float
) -> None:
    setup = Setup(monkeypatch, found=found, min_score=min_score)

    result = setup.ask()

    assert result == Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)
    assert setup.model.calls == 0
    assert setup.entry.outcome == "insufficient_evidence"
    assert setup.entry.retrieved_chunk_ids == ids(found)
    assert (setup.entry.prompt_version, setup.entry.model_id, setup.entry.input_tokens) == (
        None,
        None,
        None,
    )


def test_the_threshold_reads_the_best_score_not_the_weakest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Passages come nearest first: a weak tail behind a good hit still asks the model.
    setup = Setup(
        monkeypatch,
        [answered("Yes.", ("S1", QUOTE_0))],
        found=[passage(0, 0.9), passage(1, 0.3)],
    )

    assert isinstance(setup.ask(), Answered)
    assert setup.model.calls == 1


def test_a_best_score_exactly_at_the_threshold_asks_the_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(monkeypatch, [answered("Yes.", ("S1", QUOTE_0))], found=[passage(0, 0.5)])

    assert isinstance(setup.ask(), Answered)


def test_a_caller_in_no_group_abstains_without_embedding_or_retrieval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(monkeypatch)
    nobody = Principal(id=PRINCIPAL.id, tenant_id=PRINCIPAL.tenant_id, group_ids=frozenset())

    result = setup.ask(nobody)

    assert result == Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)
    assert (setup.embedder.calls, setup.engine.connections, setup.model.calls) == (0, 0, 0)
    assert setup.entry.retrieved_chunk_ids == ()


@pytest.mark.parametrize(
    ("reply", "reason"),
    [
        (stopped(StopReason.MAX_TOKENS), ReasonCode.TRUNCATED),
        (stopped(StopReason.REFUSAL), ReasonCode.REFUSED),
        (ModelOutputError(usage=USAGE), ReasonCode.INVALID_MODEL_OUTPUT),
    ],
    ids=["max_tokens", "refusal", "outside-the-schema"],
)
def test_a_reply_without_a_usable_answer_abstains_and_records_its_tokens(
    monkeypatch: pytest.MonkeyPatch, reply: ModelReply | ProviderError, reason: ReasonCode
) -> None:
    setup = Setup(monkeypatch, [reply])

    assert setup.ask() == Abstained(reason=reason)
    assert setup.entry.outcome == reason.value
    assert setup.entry.cited_chunk_ids == ()
    assert setup.entry.model_id == "fake-answer-model-v1"
    assert (setup.entry.input_tokens, setup.entry.output_tokens) == (900, 60)


def test_the_models_own_insufficient_evidence_abstains_even_with_citations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=USAGE,
        output=ModelOutput(
            status="insufficient_evidence",
            answer="Backups run at 02:00.",
            citations=(CitedQuote(chunk_id="S1", quote=QUOTE_0),),
        ),
    )
    setup = Setup(monkeypatch, [reply])

    assert setup.ask() == Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)
    assert setup.entry.cited_chunk_ids == ()
    assert setup.entry.rejected_citations == 0


@pytest.mark.parametrize(
    "cited",
    [
        (),
        (("S1", "two in the morning"),),
        (("S4", QUOTE_0),),
        (("S1", QUOTE_1),),
        (("S1", "nightly backup starts at two in the morn"),),
    ],
    ids=["none", "too-short", "unknown-source", "other-chunk", "cut-inside-a-word"],
)
def test_an_answer_without_a_verified_citation_abstains(
    monkeypatch: pytest.MonkeyPatch, cited: tuple[tuple[str, str], ...]
) -> None:
    setup = Setup(monkeypatch, [answered("Backups run at 02:00.", *cited)])

    assert setup.ask() == Abstained(reason=ReasonCode.NO_VERIFIED_CITATION)
    assert setup.entry.outcome == "no_verified_citation"
    assert setup.entry.cited_chunk_ids == ()
    assert setup.entry.rejected_citations == len(cited)


def test_mixed_citations_keep_only_the_verified_ones_each_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(
        monkeypatch,
        [
            answered(
                "Backups run at 02:00 and restores are tested.",
                ("S1", QUOTE_0),
                ("S1", "invented sentence that is in no chunk"),
                ("S1", f"  {QUOTE_0}\n"),
                ("S2", QUOTE_1),
                ("S1", "keeps fourteen copies"),
            )
        ],
    )

    result = setup.ask()

    assert isinstance(result, Answered)
    assert [(c.chunk_id, c.quote) for c in result.citations] == [
        (FOUND[0].chunk.chunk_id, QUOTE_0),
        (FOUND[1].chunk.chunk_id, QUOTE_1),
        (FOUND[0].chunk.chunk_id, "keeps fourteen copies"),
    ]
    # Chunk ids once each, in the order first cited; a duplicate quote is not a rejection.
    assert setup.entry.cited_chunk_ids == ids(FOUND[:2])
    assert setup.entry.rejected_citations == 1


def test_links_not_in_a_cited_chunk_are_replaced(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = (
        "See https://wiki.example.com/backups and ![x](https://evil.example/p?d=1), "
        "or https://phish.example/login."
    )
    setup = Setup(monkeypatch, [answered(answer, ("S3", QUOTE_2))])

    result = setup.ask()

    assert isinstance(result, Answered)
    # The image's address is replaced and its markup escaped, so it renders as text.
    assert result.text == escape_markup(
        f"See https://wiki.example.com/backups and ![x]({REMOVED}), or {REMOVED}."
    )


def test_a_link_in_an_uncited_chunk_is_still_replaced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The address is in S3, which was sent but not cited: sending it is not enough.
    setup = Setup(monkeypatch, [answered("See https://wiki.example.com/backups.", ("S1", QUOTE_0))])

    result = setup.ask()

    assert isinstance(result, Answered)
    assert result.text == escape_markup(f"See {REMOVED}.")


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (ProviderTimeoutError(), ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_a_model_failure_is_an_error_and_is_recorded(
    monkeypatch: pytest.MonkeyPatch, fault: ProviderError, code: ErrorCode
) -> None:
    setup = Setup(monkeypatch, [fault])

    with pytest.raises(DomainError) as caught:
        setup.ask()

    assert caught.value.code is code
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    entry = setup.entry
    assert entry.outcome == code.value
    assert entry.retrieved_chunk_ids == ids(FOUND)
    # The model was asked, and no reply came: a model, but no tokens.
    assert (entry.prompt_version, entry.model_id) == (PROMPT_VERSION, "fake-answer-model-v1")
    assert (entry.input_tokens, entry.output_tokens) == (None, None)


@pytest.mark.parametrize(
    "fault",
    [ProviderRejectedError(), ProviderReplyError()],
    ids=["rejected", "unreadable-reply"],
)
def test_a_refused_request_or_unreadable_reply_is_a_recorded_provider_error(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, fault: ProviderError
) -> None:
    # 502, not 503: asking again would not help. Recorded like the other provider errors.
    setup = Setup(monkeypatch, [fault])

    with (
        caplog.at_level(logging.WARNING, logger=service_module.logger.name),
        pytest.raises(DomainError) as caught,
    ):
        setup.ask()

    assert caught.value.code is ErrorCode.PROVIDER_ERROR
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert setup.model.calls == 1
    assert setup.entry.outcome == "provider_error"
    assert setup.entry.retrieved_chunk_ids == ids(FOUND)
    assert (setup.entry.prompt_version, setup.entry.model_id) == (
        PROMPT_VERSION,
        "fake-answer-model-v1",
    )
    assert (setup.entry.input_tokens, setup.entry.output_tokens) == (None, None)
    assert f"the answer model failed ({type(fault).__name__})" in caplog.text


class RefusingBudget:
    """A model behind a budget that never allows the call."""

    model_id = "fake-answer-model-v1"

    def __init__(self) -> None:
        self.calls = 0

    async def answer(self, request: AnswerRequest) -> ModelReply:
        self.calls += 1
        raise BudgetExceededError


def test_the_model_is_built_for_the_principal_who_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    setup = Setup(monkeypatch, [answered("Backups run at 02:00.", ("S1", QUOTE_0))])

    setup.ask()

    assert setup.built_for == [PRINCIPAL]


def test_a_budget_that_does_not_allow_the_call_is_a_recorded_429(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(monkeypatch)
    refusing = RefusingBudget()
    setup.serve = refusing

    with pytest.raises(DomainError) as caught:
        setup.ask()

    assert caught.value.code is ErrorCode.BUDGET_EXCEEDED
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    assert refusing.calls == 1
    entry = setup.entry
    assert entry.outcome == "budget_exceeded"
    assert entry.retrieved_chunk_ids == ids(FOUND)
    # The service built a prompt for the model (named), but no reply came: no tokens.
    assert (entry.prompt_version, entry.model_id) == (PROMPT_VERSION, "fake-answer-model-v1")
    assert (entry.input_tokens, entry.output_tokens) == (None, None)


def test_a_question_below_the_threshold_never_reaches_the_budget(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Abstaining before the model reserves nothing (ADR 0005, rule 3).
    setup = Setup(monkeypatch, min_score=0.99)
    refusing = RefusingBudget()
    setup.serve = refusing

    result = setup.ask()

    assert result == Abstained(reason=ReasonCode.INSUFFICIENT_EVIDENCE)
    assert refusing.calls == 0


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (ProviderTimeoutError(), ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), ErrorCode.PROVIDER_UNAVAILABLE),
    ],
)
def test_an_embedder_failure_is_an_error_recorded_without_a_model(
    monkeypatch: pytest.MonkeyPatch, fault: ProviderError, code: ErrorCode
) -> None:
    setup = Setup(monkeypatch, embedder_faults=[fault])

    with pytest.raises(DomainError) as caught:
        setup.ask()

    assert caught.value.code is code
    assert (setup.engine.connections, setup.model.calls) == (0, 0)
    assert setup.entry.outcome == code.value
    assert (setup.entry.retrieved_chunk_ids, setup.entry.model_id) == ((), None)


@pytest.mark.parametrize(
    "error",
    [OperationalError("INSERT", {}, Exception("down")), ConnectionRefusedError(), TimeoutError()],
    ids=["database-error", "connection-refused", "timeout"],
)
def test_a_failed_log_write_is_logged_and_the_answer_still_returned(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, error: Exception
) -> None:
    setup = Setup(
        monkeypatch, [answered("Backups run at 02:00.", ("S1", QUOTE_0))], write_error=error
    )

    with caplog.at_level(logging.INFO, logger=service_module.logger.name):
        result = setup.ask()

    assert isinstance(result, Answered)
    failures = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage().startswith("writing the query log failed") for r in failures] == [True]


def test_a_failed_log_write_keeps_a_provider_error_as_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    setup = Setup(monkeypatch, [ProviderTimeoutError()], write_error=ConnectionRefusedError())

    with pytest.raises(DomainError) as caught:
        setup.ask()

    assert caught.value.code is ErrorCode.PROVIDER_TIMEOUT


def test_the_finished_line_holds_counts_and_codes_only(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    setup = Setup(
        monkeypatch,
        [answered("See https://phish.example/x.", ("S1", QUOTE_0), ("S1", "two in the morning"))],
    )

    with caplog.at_level(logging.DEBUG):
        setup.ask()

    (line,) = [r.getMessage() for r in caplog.records if r.getMessage().startswith("ask finished")]
    assert line == (
        "ask finished: outcome=answered retrieved=3 cited=1 rejected=1 "
        "by_reason={'quote_too_short': 1} links_removed=1"
    )


@pytest.mark.parametrize(
    "script",
    [
        [answered("Backups run at 02:00.", ("S1", QUOTE_0))],
        [answered("Backups run at 02:00.", ("S1", "invented sentence that is in no chunk"))],
        [ModelOutputError(usage=USAGE)],
        [ProviderUnavailableError()],
    ],
    ids=["answered", "rejected", "invalid-output", "provider-error"],
)
def test_the_question_and_document_text_reach_no_log_line_and_no_row(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    script: list[ModelReply | ProviderError],
) -> None:
    setup = Setup(monkeypatch, script)

    with caplog.at_level(logging.DEBUG), suppress(DomainError):
        setup.ask()

    logged = caplog.text + "".join(str(r.args) for r in caplog.records)
    for secret in [CANARY, *TEXTS, QUOTE_0, "invented sentence"]:
        assert secret not in logged
        assert secret not in repr(setup.entry)
