"""The eval harness against fakes (PLAN P5 criterion 4): the committed corpus on the test
database, a fake embedder and a scripted model. No provider is called."""

from collections.abc import Callable, Sequence
from pathlib import Path
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.query_log import LoggedAsk, insert_query_log, select_newest_query_log
from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.query_log import QueryLogEntry
from knowledge_api.eval.budget import Budget, Prices
from knowledge_api.eval.metrics import ReplyKind, Section, run_failures
from knowledge_api.eval.schema import GoldenSet, load_golden_set
from knowledge_api.providers.errors import (
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
)
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    StopReason,
    Usage,
)
from knowledge_api.services.eval_load import (
    load_eval_corpus,
    prepare_corpus,
    verify_eval_database,
)
from knowledge_api.services.eval_run import (
    AnswerRun,
    CasePass,
    HarnessError,
    RunAbortedError,
    RunRefusedError,
    retrieval_pass,
    retrieval_results,
    run_answers,
)
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "eval" / "corpus"
FULL = load_golden_set(ROOT / "eval" / "golden" / "v1.jsonl")
# One case of each category, with callers in both tenants.
IDS = ("ans-retry-backoff", "unans-on-call-rotation", "forb-amount-too-many-decimals")
GOLDEN = GoldenSet(
    dataset_version=FULL.dataset_version,
    cases=tuple(case for case in FULL.cases if case.id in IDS),
)
CAP = 1000
K = 3
PRICES = Prices(input_per_mtok=4.0, output_per_mtok=20.0)
# The fake embedder's scores mean nothing: a threshold below every score makes each case reach
# the model, so every path through the guard is taken.
ALWAYS = -1.0
USAGE = Usage(1000, 100)


class QuotingModel:
    """Answers every request by quoting the first words of its first source (within the
    verifier's 500 characters), or fails on the calls it is told to."""

    model_id = "fake-quoting-model-v1"

    def __init__(
        self,
        usage: Usage = USAGE,
        failures: Sequence[int] = (),
        fault: type[ProviderError] = ProviderTimeoutError,
    ) -> None:
        self.requests: list[AnswerRequest] = []
        self._usage = usage
        self._failures = set(failures)
        self._fault = fault

    @property
    def calls(self) -> int:
        return len(self.requests)

    async def answer(self, request: AnswerRequest) -> ModelReply:
        self.requests.append(request)
        if self.calls in self._failures:
            raise self._fault()
        first = request.sources[0]
        return ModelReply(
            stop_reason=StopReason.END_TURN,
            usage=self._usage,
            output=ModelOutput(
                status="answered",
                answer="See the source.",
                citations=(CitedQuote(chunk_id=first.id, quote=" ".join(first.text.split()[:20])),),
            ),
        )


@pytest.fixture
def settings(db_settings_for: Callable[..., Settings]) -> Settings:
    return db_settings_for()


async def loaded(engine: AsyncEngine) -> list[CasePass]:
    """A fresh test database holding the committed corpus, and the retrieval pass over it."""
    await migrate(engine, "down", "base")
    await migrate(engine, "up", "head")
    embedder = FakeEmbedder()
    corpus = prepare_corpus(CORPUS, GOLDEN)
    await load_eval_corpus(
        engine, embedder, corpus, chunk_max_chars=CAP, max_chunks_per_document=200
    )
    principals = await verify_eval_database(
        engine, corpus, chunk_max_chars=CAP, model_id=embedder.model_id
    )
    return await retrieval_pass(engine, embedder, GOLDEN, principals, k=K)


async def answers(
    engine: AsyncEngine,
    passes: Sequence[CasePass],
    model: QuotingModel,
    *,
    cap: float = 10.0,
    repeats: int = 2,
    embedder: FakeEmbedder | None = None,
) -> AnswerRun:
    return await run_answers(
        engine,
        embedder if embedder is not None else FakeEmbedder(),
        model,
        passes,
        Budget(cap=cap, prices=PRICES, max_tokens=100),
        min_score=ALWAYS,
        repeats=repeats,
    )


async def log_rows(engine: AsyncEngine) -> int:
    async with engine.connect() as connection:
        return int((await connection.execute(text("SELECT count(*) FROM query_log"))).scalar_one())


def manifest() -> dict[str, object]:
    return {entry.path: entry for entry in prepare_corpus(CORPUS, GOLDEN).manifest.entries}


# --- retrieval ---


def test_the_retrieval_pass_finds_k_readable_chunks_per_case_the_same_each_time(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        again = await loaded(engine)

        assert [item.case.id for item in passes] == [case.id for case in GOLDEN.cases]
        assert all(len(item.passages) == K for item in passes)
        # Loaded anew, so the chunk ids differ; sections and scores do not.
        assert [item.retrieved for item in passes] == [item.retrieved for item in again]
        # Every retrieved chunk is readable by its caller, as the manifest says.
        assert run_failures(retrieval_results(passes), manifest()) == []  # type: ignore[arg-type]

    run_with_engine(settings, body)


# --- answers ---


def test_an_answer_run_asks_each_case_n_times_and_records_each_ask(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel()

        run = await answers(engine, passes, model, repeats=2)

        assert run.complete and run.unrecorded == 0
        assert model.calls == len(GOLDEN.cases) * 2
        # Asked with the retrieval pass's k: the model saw exactly the passages estimated.
        assert all(len(request.sources) == K for request in model.requests)
        assert [(ask.case_id, ask.repeat) for ask in run.asks] == [
            (case.id, repeat) for case in GOLDEN.cases for repeat in (1, 2)
        ]
        for result, item in zip(run.results, passes, strict=True):
            assert result.retrieved == item.retrieved
            first = item.passages[0].chunk
            assert [reply.kind for reply in result.replies] == [ReplyKind.ANSWERED] * 2
            assert result.replies[0].cited == (Section(first.title, first.heading_path),)
        for ask in run.asks:
            assert ask.entry is not None and ask.charge is not None
            assert ask.entry.entry.input_tokens == 1000
            assert ask.charge.usage == Usage(1000, 100)
        assert run.spent == pytest.approx(len(run.asks) * PRICES.cost(Usage(1000, 100)))
        assert run.estimate == pytest.approx(
            2 * sum(Budget(0, PRICES, 100).worst_case(item.request()) for item in passes)
        )

    run_with_engine(settings, body)


def test_a_run_over_the_cap_is_refused_before_any_model_call(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel()

        with pytest.raises(RunRefusedError) as raised:
            await answers(engine, passes, model, cap=0.001)

        assert model.calls == 0
        assert await log_rows(engine) == 0
        assert raised.value.estimate > raised.value.cap == 0.001

    run_with_engine(settings, body)


def test_the_cap_reached_mid_run_stops_it_and_marks_it_incomplete(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        # The first call reports far more input than its worst case assumed: 1.4996 USD, so the
        # next call's worst case no longer fits under the cap of 1.5.
        model = QuotingModel(usage=Usage(374_900, 0))

        run = await answers(engine, passes, model, cap=1.5, repeats=2)

        assert not run.complete
        assert model.calls == 1
        assert len(run.asks) == 1
        assert run.spent == pytest.approx(1.4996) and run.spent <= 1.5
        # The case it stopped in has fewer replies than the rest: left out of the results; its
        # paid ask is kept. Later cases were not asked.
        assert run.results == ()
        assert run.asks[0].case_id == GOLDEN.cases[0].id

    run_with_engine(settings, body)


def test_a_cap_reached_at_a_later_case_keeps_the_cases_asked_in_full(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        # 0.748 USD a call: two calls fit under 1.5, a third's worst case does not.
        model = QuotingModel(usage=Usage(187_000, 0))

        run = await answers(engine, passes, model, cap=1.5, repeats=2)

        assert not run.complete
        assert model.calls == 2
        assert [result.case.id for result in run.results] == [GOLDEN.cases[0].id]
        assert [len(result.replies) for result in run.results] == [2]

    run_with_engine(settings, body)


def test_a_failure_to_embed_the_question_is_an_error_reply_not_a_stop(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel()
        # The first ask's question embedding times out; the service records it and goes on.
        embedder = FakeEmbedder(faults=[ProviderTimeoutError()])

        run = await answers(engine, passes, model, repeats=1, embedder=embedder)

        assert run.complete
        first = run.asks[0]
        assert first.reply is not None and first.reply.kind is ReplyKind.ERROR
        assert first.entry is not None and first.entry.entry.retrieved_chunk_ids == ()
        assert first.charge is None  # the model was never asked
        assert model.calls == len(GOLDEN.cases) - 1

    run_with_engine(settings, body)


def test_an_ask_whose_log_row_is_missing_is_unrecorded_and_counted(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = 0

    async def fail_second(connection: AsyncConnection, entry: QueryLogEntry) -> None:
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OperationalError("INSERT", {}, Exception("down"))
        await insert_query_log(connection, entry)

    monkeypatch.setattr("knowledge_api.services.ask.insert_query_log", fail_second)

    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)

        run = await answers(engine, passes, QuotingModel(), repeats=2)

        assert run.complete
        assert run.unrecorded == 1
        missing = run.asks[1]
        assert (missing.case_id, missing.repeat) == (GOLDEN.cases[0].id, 2)
        assert missing.reply is None and missing.entry is None
        # Still paid for, so still charged.
        assert missing.charge is not None
        assert [len(result.replies) for result in run.results] == [1, 2, 2]

    run_with_engine(settings, body)


def test_a_provider_failure_is_an_error_reply_and_charged_its_worst_case(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)

        run = await answers(engine, passes, QuotingModel(failures=[1]), repeats=1)

        first = run.asks[0]
        assert first.reply is not None and first.reply.kind is ReplyKind.ERROR
        assert first.entry is not None and first.entry.entry.outcome == "provider_timeout"
        assert first.charge is not None and first.charge.usage is None
        assert first.charge.cost == first.charge.estimate

    run_with_engine(settings, body)


@pytest.mark.parametrize(
    "fault", [ProviderRejectedError, ProviderReplyError], ids=["rejected", "unreadable-reply"]
)
def test_a_502_provider_error_stops_the_run_until_query_log_can_record_it(
    settings: Settings, fault: type[ProviderError]
) -> None:
    # Without a `query_log` row the ask would count as unrecorded, not as a provider error, and
    # a run where every call is refused could exit 0 (P6 S1 review). Stopping is loud: exit 4.
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel(failures=[2], fault=fault)

        with pytest.raises(RunAbortedError) as raised:
            await answers(engine, passes, model, repeats=1)

        error = raised.value
        assert error.case_id == passes[1].case.id
        assert "(DomainError)" in str(error)
        run = error.run
        assert not run.complete
        stopped = run.asks[-1]
        assert stopped.aborted and stopped.reply is None
        # Paid for (it may have been billed), so kept with its worst-case charge.
        assert stopped.charge is not None and stopped.charge.cost == stopped.charge.estimate
        assert model.calls == 2

    run_with_engine(settings, body)


def test_a_service_that_retrieves_other_chunks_than_the_pass_stops_the_run(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        first = passes[0]
        reordered = CasePass(first.case, first.principal, tuple(reversed(first.passages)), first.k)
        model = QuotingModel()

        with pytest.raises(RunAbortedError) as raised:
            await answers(engine, [passes[1], reordered], model, repeats=1)

        error = raised.value
        assert error.case_id == first.case.id
        assert "retrieved other passages" in str(error)
        # Every paid ask is kept, the one the run stopped in too.
        run = error.run
        assert not run.complete
        assert [ask.case_id for ask in run.asks] == [passes[1].case.id, first.case.id]
        stopped = run.asks[1]
        assert stopped.aborted and stopped.reply is None and stopped.charge is not None
        assert run.unrecorded == 0
        assert run.spent == pytest.approx(sum(ask.charge.cost for ask in run.asks if ask.charge))
        assert [result.case.id for result in run.results] == [passes[1].case.id]
        assert model.calls == 2

    run_with_engine(settings, body)


def test_a_database_error_stops_the_run_named_by_its_type_only(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = 0

    async def fail_fourth(connection: AsyncConnection, principal_id: UUID) -> LoggedAsk | None:
        nonlocal reads
        reads += 1
        if reads == 4:  # the second ask's read-back, after its model call
            raise OperationalError("SELECT secret-statement", {"p": "secret-value"}, Exception())
        return await select_newest_query_log(connection, principal_id)

    monkeypatch.setattr("knowledge_api.services.eval_run.select_newest_query_log", fail_fourth)

    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel()

        with pytest.raises(RunAbortedError) as raised:
            await answers(engine, passes, model, repeats=1)

        error = raised.value
        second = passes[1].case.id
        # The driver's message can quote a statement's values: only the type is kept.
        assert str(error) == f"{second}: the run stopped (OperationalError)"
        assert "secret" not in str(error)
        run = error.run
        assert not run.complete
        assert [(ask.case_id, ask.aborted) for ask in run.asks] == [
            (passes[0].case.id, False),
            (second, True),
        ]
        assert run.asks[1].charge is not None
        assert run.spent == pytest.approx(sum(ask.charge.cost for ask in run.asks if ask.charge))
        assert [result.case.id for result in run.results] == [passes[0].case.id]
        assert model.calls == 2

    run_with_engine(settings, body)


def test_a_case_whose_caller_has_no_principal_stops_the_pass(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await loaded(engine)

        with pytest.raises(HarnessError, match="no principal for its caller"):
            await retrieval_pass(engine, FakeEmbedder(), GOLDEN, {}, k=K)

    run_with_engine(settings, body)


def test_repeats_below_one_are_refused(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        passes = await loaded(engine)
        model = QuotingModel()

        with pytest.raises(ValueError, match="repeats"):
            await answers(engine, passes, model, repeats=0)
        assert model.calls == 0

    run_with_engine(settings, body)
