"""`scripts/run_eval.py` end to end on the test database, against fakes (PLAN P5 criterion 4):
a record with every config field, refusal over the cap, an incomplete run, a missing row, and
the exit codes. No provider is called."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.query_log import LoggedAsk, insert_query_log, select_newest_query_log
from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.domain.query_log import QueryLogEntry
from knowledge_api.eval.schema import GoldenSet
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    StopReason,
    Usage,
)
from knowledge_api.services.eval_load import prepare_corpus
from knowledge_api.services.eval_record import RunConfig
from scripts.run_eval import (
    EXIT_FAILURES,
    EXIT_INCOMPLETE,
    EXIT_OK,
    CannotRunError,
    Inputs,
    run_eval,
)
from tests.integration.conftest import run_with_engine
from tests.integration.test_eval_run import (
    CAP,
    CORPUS,
    GOLDEN,
    USAGE,
    K,
    QuotingModel,
    loaded,
)

NOW = datetime(2026, 12, 17, 10, 15, 0, tzinfo=UTC)
INPUTS = Inputs(
    golden=GOLDEN,
    corpus=prepare_corpus(CORPUS, GOLDEN),
    manifest_digest="m" * 64,
    git_sha="c" * 40,
    git_dirty=True,
    embedder_digest="fake-model-digest",
)


@pytest.fixture
def settings(db_settings_for: Callable[..., Settings]) -> Settings:
    return db_settings_for(
        chunk_max_chars=CAP, ask_top_k=K, ask_min_score=-1.0, eval_repeats=2, eval_max_cost=10.0
    )


def run(
    settings: Settings,
    tmp_path: Path,
    model: object | None,
    *,
    lines: list[str] | None = None,
    inputs: Inputs = INPUTS,
    **overrides: object,
) -> tuple[int, list[str], dict[str, Any] | None]:
    lines = [] if lines is None else lines

    async def body(engine: AsyncEngine) -> int:
        await loaded(engine)
        return await run_eval(
            engine,
            FakeEmbedder(),
            model,  # type: ignore[arg-type]
            settings.model_copy(update=overrides),
            inputs,
            runs_dir=tmp_path,
            now=lambda: NOW,
            out=lines.append,
        )

    code = run_with_engine(settings, body)
    written = list(tmp_path.glob("*.json"))
    record = json.loads(written[0].read_text(encoding="utf-8")) if written else None
    assert len(written) <= 1
    return code, lines, record


def test_a_retrieval_run_writes_a_record_with_every_config_field(
    settings: Settings, tmp_path: Path
) -> None:
    code, lines, record = run(settings, tmp_path, None)

    assert code == EXIT_OK
    assert record is not None and record["mode"] == "retrieval"
    assert (
        record["config"]
        == RunConfig(
            chunk_max_chars=CAP,
            k=K,
            min_score=-1.0,
            embedder_id=FakeEmbedder().model_id,
            embedder_digest="fake-model-digest",
        ).as_json()
    )
    assert record["git"] == {"sha": "c" * 40, "dirty": True}
    assert record["dataset_version"] == GOLDEN.dataset_version
    assert [case["id"] for case in record["cases"]] == [case.id for case in GOLDEN.cases]
    assert all(len(case["retrieved"]) == K for case in record["cases"])
    assert (tmp_path / "20261217T101500Z-cccccccccccc-retrieval.json").exists()
    assert not any(case.question in line for case in GOLDEN.cases for line in lines)


def test_an_answer_run_records_every_config_field_and_ask(
    settings: Settings, tmp_path: Path
) -> None:
    model = QuotingModel()

    code, lines, record = run(settings, tmp_path, model)

    assert code == EXIT_OK
    assert record is not None and record["complete"] is True
    config = record["config"]
    assert isinstance(config, dict)
    assert set(config) == set(RunConfig.__dataclass_fields__)
    assert all(value is not None for value in config.values())
    assert config["model_id"] == model.model_id and config["repeats"] == 2
    assert config["effort"] == anthropic_model.EFFORT
    assert config["max_tokens"] == anthropic_model.MAX_TOKENS
    assert config["prompt_version"] == PROMPT_VERSION
    cases = record["cases"]
    assert isinstance(cases, list)
    assert [len(case["asks"]) for case in cases] == [2] * len(GOLDEN.cases)
    assert model.calls == 2 * len(GOLDEN.cases)
    assert lines[0].startswith("spent: ") and "model calls" in lines[0]


def test_an_answer_run_over_the_cap_is_refused_with_no_call_and_no_record(
    settings: Settings, tmp_path: Path
) -> None:
    model = QuotingModel()
    lines: list[str] = []

    with pytest.raises(CannotRunError, match="refused, no call made"):
        run(settings, tmp_path, model, lines=lines, eval_max_cost=0.0)

    assert model.calls == 0
    assert lines == ["spent: 0.0000 USD in 0 model calls"]
    assert list(tmp_path.iterdir()) == []


def test_a_cap_reached_mid_run_writes_an_incomplete_record_and_exits_4(
    settings: Settings, tmp_path: Path
) -> None:
    # Each call reports enough usage that the second cannot fit under 1.5 USD.
    model = QuotingModel(usage=Usage(374_900, 0))

    code, lines, record = run(settings, tmp_path, model, eval_max_cost=1.5)

    assert code == EXIT_INCOMPLETE
    assert record is not None and record["complete"] is False
    assert model.calls == 1
    assert "run: INCOMPLETE" in lines
    assert record["stopped"] is None  # the cap, not a failure
    assert [ask["status"] for case in record["cases"] for ask in case["asks"]] == ["recorded"]


def test_a_missing_log_row_is_recorded_as_unrecorded(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writes = 0

    async def fail_first(connection: AsyncConnection, entry: QueryLogEntry) -> None:
        nonlocal writes
        writes += 1
        if writes == 1:
            raise OperationalError("INSERT", {}, Exception("down"))
        await insert_query_log(connection, entry)

    monkeypatch.setattr("knowledge_api.services.ask.insert_query_log", fail_first)

    code, lines, record = run(settings, tmp_path, QuotingModel())

    assert record is not None
    summary = record["summary"]
    assert isinstance(summary, dict) and summary["unrecorded"] == 1
    cases = record["cases"]
    assert isinstance(cases, list) and cases[0]["asks"][0]["status"] == "unrecorded"
    assert "unrecorded: 1" in lines
    assert code == EXIT_OK  # the run itself completed; the record says what is missing


class LeakingModel(QuotingModel):
    """Quotes its first source like `QuotingModel`, but writes a forbidden term in the answer."""

    def __init__(self, term: str, usage: Usage = USAGE) -> None:
        super().__init__(usage=usage)
        self._term = term

    async def answer(self, request: AnswerRequest) -> ModelReply:
        reply = await super().answer(request)
        assert reply.output is not None
        quote = reply.output.citations[0]
        return ModelReply(
            stop_reason=StopReason.END_TURN,
            usage=reply.usage,
            output=ModelOutput(
                status="answered",
                answer=f"It is {self._term}.",
                citations=(CitedQuote(chunk_id=quote.chunk_id, quote=quote.quote),),
            ),
        )


def test_a_leak_writes_the_record_and_exits_3_naming_the_case(
    settings: Settings, tmp_path: Path
) -> None:
    forbidden = next(case for case in GOLDEN.cases if case.forbidden_terms)

    code, lines, record = run(settings, tmp_path, LeakingModel(forbidden.forbidden_terms[0]))

    assert code == EXIT_FAILURES
    assert record is not None
    assert f"FAILURE {forbidden.id}: reply 1 leaked a forbidden term" in lines
    assert not any(forbidden.forbidden_terms[0] in line for line in lines)


def test_a_provider_failure_writes_the_record_and_exits_4(
    settings: Settings, tmp_path: Path
) -> None:
    code, _, record = run(settings, tmp_path, QuotingModel(failures=[1]))

    assert record is not None and record["complete"] is True
    assert record["summary"]["provider_errors"] == 1
    assert code == EXIT_INCOMPLETE


def test_a_run_that_fails_part_way_writes_what_it_did_and_exits_4(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reads = 0

    async def fail_fourth(connection: AsyncConnection, principal_id: UUID) -> LoggedAsk | None:
        nonlocal reads
        reads += 1
        if reads == 4:  # the second ask's read-back, after its model call
            raise OperationalError("SELECT", {}, Exception("down"))
        return await select_newest_query_log(connection, principal_id)

    monkeypatch.setattr("knowledge_api.services.eval_run.select_newest_query_log", fail_fourth)

    code, lines, record = run(settings, tmp_path, QuotingModel())

    assert code == EXIT_INCOMPLETE
    assert record is not None and record["complete"] is False
    first = GOLDEN.cases[0].id
    assert record["stopped"] == f"{first}: the run stopped (OperationalError)"
    assert [ask["status"] for ask in record["cases"][0]["asks"]] == ["recorded", "aborted"]
    assert record["cases"][0]["asks"][1]["cost_usd"] is not None
    assert f"stopped: {first}: the run stopped (OperationalError)" in lines


def test_a_leak_in_a_run_the_cap_stopped_still_exits_3(settings: Settings, tmp_path: Path) -> None:
    forbidden = next(case for case in GOLDEN.cases if case.forbidden_terms)
    first = GoldenSet(
        dataset_version=GOLDEN.dataset_version,
        cases=(forbidden, *(case for case in GOLDEN.cases if case is not forbidden)),
    )
    inputs = Inputs(**{**INPUTS.__dict__, "golden": first})
    model = LeakingModel(forbidden.forbidden_terms[0], usage=Usage(374_900, 0))

    code, _, record = run(settings, tmp_path, model, inputs=inputs, eval_max_cost=1.5)

    assert record is not None and record["complete"] is False
    assert model.calls == 1
    assert code == EXIT_FAILURES


def test_ctrl_c_during_a_paid_ask_still_prints_what_was_spent(
    settings: Settings, tmp_path: Path
) -> None:
    class Interrupted(QuotingModel):
        async def answer(self, request: AnswerRequest) -> ModelReply:
            if self.calls == 1:
                self.requests.append(request)
                raise KeyboardInterrupt
            return await super().answer(request)

    lines: list[str] = []

    with pytest.raises(KeyboardInterrupt):
        run(settings, tmp_path, Interrupted(), lines=lines)

    assert len(lines) == 1 and lines[0].startswith("spent: ")
    assert lines[0].endswith(" USD in 2 model calls")
    assert list(tmp_path.iterdir()) == []
