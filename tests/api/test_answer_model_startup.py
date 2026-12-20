"""Which answer model the served app starts with (`ANSWER_MODEL`), how it is composed for each
caller, and what it closes on shutdown (PLAN P6 S5, criteria 2 and 5).

No provider is called: the adapter is built with a placeholder key and never asked.
"""

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.domain.cost import period_start
from knowledge_api.domain.principal import Principal
from knowledge_api.main import AnswerModelNotAvailableError, create_app_from_settings
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.anthropic_model import AnthropicAnswerModel
from knowledge_api.providers.fakes import AbstainingAnswerModel
from knowledge_api.providers.local_embedder import ModelNotAvailableError
from knowledge_api.providers.retrying import RetryingAnswerModel
from knowledge_api.services.budget import DB_TIME_MARGIN_S, BudgetedAnswerModel
from tests.api.helpers import NO_DATABASE
from tests.unit.test_anthropic_model import without_credentials

PLACEHOLDER_KEY = "test-key-not-real"  # gitleaks:allow


def settings(**values: Any) -> Settings:
    return Settings(_env_file=None, database_url=NO_DATABASE, **values)


def caller() -> Principal:
    return Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))


def start(settings: Settings, inspect: Callable[[Any], Any] = lambda app: None) -> Any:
    """Run the app's lifespan: start, `inspect(app)` while it runs, shut down."""
    app = create_app_from_settings(settings)

    async def scenario() -> Any:
        async with app.router.lifespan_context(app):
            return inspect(app)

    return asyncio.run(scenario())


@pytest.fixture
def credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    without_credentials(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_API_KEY", PLACEHOLDER_KEY)


def test_by_default_every_caller_gets_the_abstaining_fake_without_a_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        models = start(
            settings(), lambda app: [app.state.ask._model_for(caller()) for _ in range(2)]
        )

    assert [type(model) for model in models] == [AbstainingAnswerModel] * 2
    assert "answering with the abstaining fake model" in caplog.text


@pytest.mark.usefixtures("credentials")
def test_the_real_model_is_retry_around_budget_around_one_adapter_per_caller(
    caplog: pytest.LogCaptureFixture,
) -> None:
    alice, bob = caller(), caller()

    def inspect(app: Any) -> tuple[Any, Any]:
        return app.state.ask._model_for(alice), app.state.ask._model_for(bob)

    with caplog.at_level(logging.INFO, logger="knowledge_api"):
        for_alice, for_bob = start(
            settings(answer_model="anthropic", ask_max_attempts=2, ask_deadline_s=50), inspect
        )

    for model, who in ((for_alice, alice), (for_bob, bob)):
        assert type(model) is RetryingAnswerModel
        assert (model._max_attempts, model._deadline_s) == (2, 50)
        # One attempt: the adapter's own limit and the reserve and settlement around it.
        assert model._attempt_s == anthropic_model.TIMEOUT_S + DB_TIME_MARGIN_S
        budgeted = model._inner
        assert type(budgeted) is BudgetedAnswerModel
        assert (budgeted._tenant_id, budgeted._principal_id) == (who.tenant_id, who.id)
        assert budgeted._max_tokens == anthropic_model.MAX_TOKENS
        assert type(budgeted._inner) is AnthropicAnswerModel
    # One adapter (one HTTP client) shared by every caller.
    assert for_alice._inner._inner is for_bob._inner._inner
    assert "answering with claude-opus-5-5: up to 2 attempts within 50 s" in caplog.text
    assert PLACEHOLDER_KEY not in caplog.text


def test_without_credentials_the_real_model_stops_the_start_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Criterion 5. Checked before the local model loads: a missing model would fail otherwise.
    without_credentials(monkeypatch, tmp_path)

    with pytest.raises(AnswerModelNotAvailableError) as raised:
        start(settings(answer_model="anthropic", embedder="local", model_cache_dir=tmp_path))

    assert str(raised.value) == (
        "ANSWER_MODEL=anthropic needs credentials: ant auth login, or ANTHROPIC_API_KEY"
    )
    assert raised.value.__suppress_context__


@pytest.mark.usefixtures("credentials")
@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"ask_deadline_s": 34.9}, "ASK_DEADLINE_S must be at least the model's per-attempt"),
        ({"ask_deadline_s": 29}, "ASK_DEADLINE_S must be at least the model's per-attempt"),
    ],
    ids=["below-one-attempt-with-margin", "below-the-adapter-timeout"],
)
def test_a_deadline_shorter_than_one_attempt_stops_the_start_without_its_value(
    values: dict[str, Any], message: str
) -> None:
    # Criterion 2: one attempt is the adapter's 30 s plus the 5 s database margin.
    with pytest.raises(ValueError, match=message) as raised:
        start(settings(answer_model="anthropic", **values))

    assert str(values["ask_deadline_s"]) not in str(raised.value)


@pytest.mark.usefixtures("credentials")
def test_a_deadline_of_exactly_one_attempt_starts() -> None:
    model = start(
        settings(answer_model="anthropic", ask_deadline_s=35),
        lambda app: app.state.ask._model_for(caller()),
    )

    assert model._deadline_s == 35


@pytest.mark.usefixtures("credentials")
def test_shutdown_drains_settlements_before_the_engine_and_closes_the_adapter_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    class Engine:
        async def dispose(self) -> None:
            order.append("dispose engine")

    async def drain() -> int:
        order.append("drain settlements")
        return 0

    async def aclose(self: AnthropicAnswerModel) -> None:
        order.append("close adapter")

    monkeypatch.setattr(main, "make_engine", lambda settings: Engine())
    monkeypatch.setattr(main, "drain_settlements", drain)
    monkeypatch.setattr(AnthropicAnswerModel, "aclose", aclose)

    start(settings(answer_model="anthropic"))

    assert order == ["drain settlements", "dispose engine", "close adapter"]


@pytest.mark.usefixtures("credentials")
def test_a_start_that_fails_after_the_adapter_was_built_closes_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    closed: list[bool] = []

    async def aclose(self: AnthropicAnswerModel) -> None:
        closed.append(True)

    monkeypatch.setattr(AnthropicAnswerModel, "aclose", aclose)

    with pytest.raises(ModelNotAvailableError):
        start(settings(answer_model="anthropic", embedder="local", model_cache_dir=tmp_path))

    assert closed == [True]


def test_the_fake_model_does_not_drain_or_build_an_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_adapter(*args: object, **kwargs: object) -> None:
        raise AssertionError("the adapter was built")

    async def no_drain() -> int:
        raise AssertionError("drained")

    monkeypatch.setattr(anthropic_model, "AnthropicAnswerModel", no_adapter)
    monkeypatch.setattr(main, "drain_settlements", no_drain)

    start(settings())


@pytest.mark.usefixtures("credentials")
def test_the_budget_reads_the_clock_at_every_call_in_utc(monkeypatch: pytest.MonkeyPatch) -> None:
    # A clock read once at startup would reserve against last month's row from the 1st on.
    times = iter(
        [datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC), datetime(2026, 12, 1, tzinfo=UTC)]
    )
    asked: list[object] = []

    class Clock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> "Clock":
            asked.append(tz)
            return next(times)  # type: ignore[return-value]

    monkeypatch.setattr(main, "datetime", Clock)

    model = start(
        settings(answer_model="anthropic"), lambda app: app.state.ask._model_for(caller())
    )
    clock = model._inner._clock

    assert [period_start(clock()), period_start(clock())] == [date(2026, 11, 1), date(2026, 12, 1)]
    assert asked == [UTC, UTC]
