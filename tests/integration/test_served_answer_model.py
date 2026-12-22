"""The model the served app answers with, end to end (PLAN P6 S5): retry around budget around the
real adapter, over PostgreSQL, through the ask service.

The adapter answers from a mock transport: no provider is called.
"""

import asyncio
import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import anthropic
import httpx
import httpx2
import pytest
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api import main
from knowledge_api.config import Settings
from knowledge_api.data.budgets import upsert_limit
from knowledge_api.domain.answers import Answered
from knowledge_api.domain.cost import period_start
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.anthropic_model import AnthropicAnswerModel
from knowledge_api.services import budget as budget_service
from knowledge_api.services.ask import AskService
from knowledge_api.services.provisioning import issue_key, set_budget
from tests.api.helpers import assert_is_envelope
from tests.integration.api_helpers import captured_log_text, capturing_all_logs
from tests.integration.conftest import run_with_engine
from tests.integration.test_ask import QUESTION_CANARY, QUOTE, VISIBLE, FixedEmbedder, store
from tests.integration.test_ask_api import QUOTE as API_QUOTE
from tests.integration.test_ask_api import RESTART, ask, upload
from tests.integration.test_schema import make_tenant
from tests.migration_helpers import migrate
from tests.unit.test_anthropic_model import message

PLACEHOLDER_KEY = "test-key-not-real"  # gitleaks:allow
ANSWER = {
    "status": "answered",
    "answer": "At two in the morning.",
    "citations": [{"chunk_id": "S1", "quote": QUOTE}],
}
# 300 input and 40 output tokens at 4 and 20 micro-USD each.
REPLY_COST = 300 * 4 + 40 * 20


def scripted(responses: list[tuple[int, Any]]) -> tuple[AnthropicAnswerModel, list[Any]]:
    """The real adapter, answering each request with the next scripted response."""
    seen: list[Any] = []
    queue = list(responses)

    async def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        status, body = queue.pop(0)
        # `retry-after: 0`: the retry wrapper waits what the provider asks, so the test is quick.
        return httpx2.Response(
            status, json=body, headers={"request-id": "req_test", "retry-after": "0"}
        )

    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicAnswerModel(api_key=PLACEHOLDER_KEY, http_client=client), seen


OVERLOADED = {"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
RATE_LIMITED = {"type": "error", "error": {"type": "rate_limit_error", "message": "x"}}
REPLY = message(content=[{"type": "text", "text": json.dumps(ANSWER)}])


async def tenant_and_caller(engine: AsyncEngine, limit: int | None) -> tuple[Principal, Any]:
    await migrate(engine, "down", "base")
    await migrate(engine, "up", "head")
    async with engine.begin() as connection:
        acme = await make_tenant(connection, "acme")
        visible = await store(connection, acme, VISIBLE, [acme.group_id])
        if limit is not None:
            this_month = period_start(datetime.now(UTC))
            await upsert_limit(connection, acme.id, this_month, limit, release=False)
    caller = Principal(
        id=acme.principal_id, tenant_id=acme.id, group_ids=frozenset({acme.group_id})
    )
    return caller, visible


def test_a_rate_limit_and_an_overload_are_retried_and_each_attempt_is_charged_on_its_own(
    db_settings_for: Callable[..., Settings],
) -> None:
    adapter, seen = scripted([(429, RATE_LIMITED), (529, OVERLOADED), (200, REPLY)])
    settings = db_settings_for(answer_model="anthropic", ask_max_attempts=3)

    async def body(engine: AsyncEngine) -> tuple[Any, ...]:
        caller, visible = await tenant_and_caller(engine, 1_000_000)
        service = AskService(
            engine, FixedEmbedder(), main._model_for(settings, engine, adapter), min_score=0.5
        )
        try:
            result = await service.ask(caller, QUESTION_CANARY, 5)
        finally:
            await adapter.aclose()
        async with engine.connect() as connection:
            budget = (
                await connection.execute(
                    text(
                        "SELECT limit_micro_usd, reserved_micro_usd, spent_micro_usd "
                        "FROM tenant_budgets"
                    )
                )
            ).one()
            ledger = (
                (
                    await connection.execute(
                        text("SELECT cost_micro_usd FROM usage_ledger ORDER BY created_at, id")
                    )
                )
                .scalars()
                .all()
            )
            log = (
                await connection.execute(
                    text("SELECT outcome, input_tokens, output_tokens FROM query_log")
                )
            ).one()
        return result, visible, tuple(budget), list(ledger), tuple(log)

    result, visible, budget, ledger, log = run_with_engine(settings, body)

    assert isinstance(result, Answered)
    assert [citation.chunk_id for citation in result.citations] == [visible]
    assert len(seen) == 3
    # A status the provider answered with costs nothing; the reply costs its usage.
    assert ledger == [0, 0, REPLY_COST]
    assert budget == (1_000_000, 0, REPLY_COST)
    assert log == ("answered", 300, 40)


def test_a_tenant_without_a_budget_is_refused_before_any_request_is_sent(
    db_settings_for: Callable[..., Settings],
) -> None:
    adapter, seen = scripted([(200, REPLY)])
    settings = db_settings_for(answer_model="anthropic")

    async def body(engine: AsyncEngine) -> tuple[ErrorCode, list[Any]]:
        caller, _visible = await tenant_and_caller(engine, None)
        service = AskService(
            engine, FixedEmbedder(), main._model_for(settings, engine, adapter), min_score=0.5
        )
        try:
            with pytest.raises(DomainError) as raised:
                await service.ask(caller, QUESTION_CANARY, 5)
        finally:
            await adapter.aclose()
        async with engine.connect() as connection:
            outcomes = (
                (await connection.execute(text("SELECT outcome FROM query_log"))).scalars().all()
            )
        return raised.value.code, list(outcomes)

    code, outcomes = run_with_engine(settings, body)

    assert code is ErrorCode.BUDGET_EXCEEDED
    assert seen == []
    assert outcomes == ["budget_exceeded"]


def test_the_served_app_answers_through_retry_and_budget_from_its_own_startup(
    db_settings_for: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The lifespan builds the adapter and composes it; here the adapter it builds answers from
    # the mock transport, so `/ask` runs through exactly what `make run` serves.
    reply = message(
        content=[
            {
                "type": "text",
                "text": json.dumps(
                    {
                        "status": "answered",
                        "answer": "Restart the worker.",
                        "citations": [{"chunk_id": "S1", "quote": API_QUOTE}],
                    }
                ),
            }
        ]
    )
    adapter, seen = scripted([(429, RATE_LIMITED), (200, reply)])
    monkeypatch.setattr(anthropic_model, "AnthropicAnswerModel", lambda: adapter)
    settings = db_settings_for(answer_model="anthropic")

    async def prepare(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")

    run_with_engine(settings, prepare)
    app = main.create_app_from_settings(settings)

    async def scenario() -> tuple[httpx.Response, list[Any], tuple[Any, ...]]:
        async with app.router.lifespan_context(app):
            engine = app.state.ask._engine
            key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
            await set_budget(
                engine,
                tenant="acme",
                limit_micro_usd=1_000_000,
                release=False,
                now=datetime.now(UTC),
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await upload(client, key)
                response = await ask(client, key, RESTART.text)
            async with engine.connect() as connection:
                ledger = (
                    (await connection.execute(text("SELECT cost_micro_usd FROM usage_ledger")))
                    .scalars()
                    .all()
                )
                budget = (
                    await connection.execute(
                        text("SELECT reserved_micro_usd, spent_micro_usd FROM tenant_budgets")
                    )
                ).one()
        return response, sorted(ledger), tuple(budget)

    response, ledger, budget = asyncio.run(scenario())

    assert response.status_code == 200
    assert response.json()["status"] == "answered"
    assert len(seen) == 2
    assert ledger == [0, REPLY_COST]
    assert budget == (0, REPLY_COST)


DATABASE_CANARY = "CANARY-reserve-database-message-7c31"


class _DriverError(Exception):
    def __init__(self) -> None:
        super().__init__(DATABASE_CANARY)
        self.sqlstate = "08006"


def lost_connection() -> BaseException:
    return OperationalError(f"UPDATE '{DATABASE_CANARY}'", {"v": DATABASE_CANARY}, _DriverError())


@pytest.mark.parametrize(
    ("make_error", "described"),
    [
        (lost_connection, "sqlalchemy.exc.OperationalError:08006"),
        (lambda: ConnectionRefusedError(DATABASE_CANARY), "ConnectionRefusedError"),
        # Not the retry deadline's own: it must not become a 504 `provider_timeout`.
        (lambda: TimeoutError(DATABASE_CANARY), "TimeoutError"),
    ],
    ids=["lost-connection", "refused", "connect-timeout"],
)
def test_a_database_lost_while_reserving_answers_503_not_ready_without_calling_the_provider(
    db_settings_for: Callable[..., Settings],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    app_logger_restored: None,
    make_error: Callable[[], BaseException],
    described: str,
) -> None:
    # Authentication and retrieval have read the database; the reservation is the first write.
    adapter, seen = scripted([(200, REPLY)])
    monkeypatch.setattr(anthropic_model, "AnthropicAnswerModel", lambda: adapter)
    settings = db_settings_for(answer_model="anthropic", log_level="DEBUG", ask_min_score=-1.0)

    async def prepare(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")

    run_with_engine(settings, prepare)

    async def failing_reserve(*args: Any, **kwargs: Any) -> bool:
        raise make_error()

    async def scenario(app: Any) -> tuple[httpx.Response, list[str], str]:
        async with app.router.lifespan_context(app):
            engine = app.state.ask._engine
            key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
            await set_budget(
                engine,
                tenant="acme",
                limit_micro_usd=1_000_000,
                release=False,
                now=datetime.now(UTC),
            )
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await upload(client, key)
                monkeypatch.setattr(budget_service, "reserve_budget", failing_reserve)
                response = await ask(client, key, RESTART.text + " " + QUESTION_CANARY)
            async with engine.connect() as connection:
                logged = (
                    (await connection.execute(text("SELECT outcome FROM query_log")))
                    .scalars()
                    .all()
                )
        return response, list(logged), key

    with capturing_all_logs(caplog):
        app = main.create_app_from_settings(settings)
        response, outcomes, key = asyncio.run(scenario(app))

    assert response.status_code == 503
    assert_is_envelope(response, ErrorCode.NOT_READY)
    assert seen == []
    # A database failure is not a recorded outcome: no row, as before P6-C6.
    assert outcomes == []
    log = captured_log_text(caplog)
    assert f"reserving for an answer call did not complete ({described}); " in log
    assert f"database unreachable ({described})" in log
    assert "POST /ask 503" in log
    for secret in (DATABASE_CANARY, QUESTION_CANARY, key, PLACEHOLDER_KEY):
        assert secret not in log, secret
        assert secret not in response.text, secret
