"""`scripts/measure.py` on the test database: the served app over the committed corpus, with the
fake embedder, and for paid runs the real adapter on a mock transport. No provider is called."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.budgets import reserve_budget, settle_budget, upsert_limit
from knowledge_api.data.engine import make_engine
from knowledge_api.domain.cost import Reservation, period_start
from knowledge_api.eval.loading import LoadError
from knowledge_api.main import AnswerModelNotAvailableError
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.errors import ProviderUnavailableError
from knowledge_api.services import measurement
from knowledge_api.services.auth import Authenticator
from knowledge_api.services.measurement import temporary_keys
from knowledge_api.services.provisioning import issue_key, provision_principal
from scripts import measure as script
from scripts.measure import EXIT_INCOMPLETE, EXIT_OK, measure
from tests.integration.conftest import run_with_engine
from tests.integration.test_eval_run import CAP, GOLDEN, K, loaded
from tests.integration.test_eval_script import INPUTS
from tests.integration.test_served_answer_model import RATE_LIMITED, REPLY, REPLY_COST, scripted
from tests.migration_helpers import migrate

CASES = len(GOLDEN.cases)
CAP_USD = 2_000_000
REJECTED = {"type": "error", "error": {"type": "invalid_request_error", "message": "x"}}

pytestmark = pytest.mark.usefixtures("app_logger_restored")


@pytest.fixture
def settings(db_settings_for: Callable[..., Settings]) -> Settings:
    return db_settings_for(chunk_max_chars=CAP, ask_top_k=K, ask_min_score=-1.0)


def run(settings: Settings, cap: int | None = None, *, load: bool = True) -> tuple[int, list[str]]:
    lines: list[str] = []

    async def body(engine: AsyncEngine) -> int:
        if load:
            await loaded(engine)
        return await measure(settings, INPUTS, cap, out=lines.append)

    return run_with_engine(settings, body), lines


def paid(settings: Settings) -> Settings:
    return settings.model_copy(update={"answer_model": "anthropic"})


def provider(monkeypatch: pytest.MonkeyPatch, responses: list[tuple[int, Any]]) -> list[Any]:
    """The app's adapter answers with `responses`, in order; returns the requests it sent."""
    adapter, seen = scripted(responses)
    monkeypatch.setattr(anthropic_model, "AnthropicAnswerModel", lambda: adapter)
    return seen


def rows(settings: Settings, query: str) -> list[tuple[Any, ...]]:
    async def body(engine: AsyncEngine) -> list[tuple[Any, ...]]:
        async with engine.connect() as connection:
            return [tuple(row) for row in await connection.execute(text(query))]

    return run_with_engine(settings, body)


def test_a_free_run_times_every_question_on_both_endpoints(
    settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    code, lines = run(settings)

    assert code == EXIT_OK and lines[-1] == "verdict: complete"
    assert lines[0].startswith("measure free ")
    for endpoint in ("/search", "/ask"):
        [found] = [line for line in lines if line.startswith(f"{endpoint}: n ")]
        assert found.startswith(f"{endpoint}: n {CASES} | p50 ")
        assert f"{endpoint}: failed 0" in lines
        for case in GOLDEN.cases:
            assert any(line.startswith(f"  {endpoint} {case.id}: 200 ") for line in lines)
    assert f"/ask: outcomes | insufficient_evidence {CASES}" in lines
    assert not any("cost" in line for line in lines)
    # Through the app: each ask was recorded. The keys are gone, and nothing was paid.
    assert rows(settings, "SELECT count(*) FROM query_log") == [(CASES,)]
    assert rows(settings, "SELECT count(*) FROM api_keys") == [(0,)]
    assert rows(settings, "SELECT count(*) FROM tenant_budgets") == [(0,)]
    printed = capsys.readouterr()
    shown = "\n".join([*lines, printed.out, printed.err])
    assert "kapi_" not in shown
    assert not any(case.question in shown for case in GOLDEN.cases)


def test_a_paid_run_costs_what_the_ledger_says_with_nothing_left_reserved(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One attempt is rate-limited and retried: an attempt more than there are questions.
    seen = provider(monkeypatch, [(429, RATE_LIMITED), *[(200, REPLY)] * CASES])

    code, lines = run(paid(settings), CAP_USD)

    assert code == EXIT_OK, lines
    assert len(seen) == CASES + 1
    assert lines[0].startswith("measure paid ")
    total = CASES * REPLY_COST
    assert (
        f"cost: ledger 0.{total:06d} USD in {CASES + 1} attempts | "
        f"budgets spent 0.{total:06d} USD | still reserved 0.000000 USD"
    ) in lines
    # Per question, not per attempt.
    assert f"cost per question: mean 0.{REPLY_COST:06d} USD, n {CASES}" in lines
    assert "cost check: ok" in lines
    [(limit, reserved, spent)] = rows(
        settings,
        "SELECT sum(limit_micro_usd), sum(reserved_micro_usd), sum(spent_micro_usd) "
        "FROM tenant_budgets",
    )
    assert limit <= CAP_USD and (reserved, spent) == (0, total)


def test_the_cap_is_what_this_run_may_add_to_what_the_month_already_holds(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    period = period_start(datetime.now(UTC))
    lines: list[str] = []

    async def body(engine: AsyncEngine) -> int:
        passes = await loaded(engine)
        tenants = {item.principal.tenant_id for item in passes}
        async with engine.begin() as connection:
            for tenant_id in tenants:
                await upsert_limit(connection, tenant_id, period, 5000, release=False)
                # 600 spent by an earlier run, and 400 left held by one that died.
                assert await reserve_budget(connection, Reservation(tenant_id, period, 600))
                await settle_budget(connection, Reservation(tenant_id, period, 600), 600)
                assert await reserve_budget(connection, Reservation(tenant_id, period, 400))
        return await measure(paid(settings), INPUTS, CAP_USD, out=lines.append)

    code = run_with_engine(settings, body)

    assert code == EXIT_OK, lines
    assert "cost check: ok" in lines
    [(tenants, limit)] = rows(settings, "SELECT count(*), sum(limit_micro_usd) FROM tenant_budgets")
    assert CAP_USD - tenants <= limit - 1000 * tenants <= CAP_USD


@pytest.mark.parametrize(
    ("responses", "cap", "failed"),
    [
        ([(400, REJECTED), *[(200, REPLY)] * (CASES - 1)], CAP_USD, "502 provider_error 1"),
        # A cap below one worst case: the budget refuses every question, and none is sent.
        ([], 10, f"429 budget_exceeded {CASES}"),
    ],
    ids=["provider-error", "budget-used-up"],
)
def test_a_failure_is_counted_beside_the_percentiles_and_makes_the_run_incomplete(
    settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
    responses: list[tuple[int, Any]],
    cap: int,
    failed: str,
) -> None:
    seen = provider(monkeypatch, responses)

    code, lines = run(paid(settings), cap)

    count = int(failed.rsplit(" ", 1)[1])
    assert code == EXIT_INCOMPLETE and lines[-1] == "verdict: INCOMPLETE"
    assert f"/ask: failed {count} | {failed}" in lines
    assert any(line.startswith(f"/ask: n {CASES - count}") for line in lines)
    assert len(seen) == len(responses)
    assert "cost check: ok" in lines


def test_a_database_that_is_not_loaded_is_refused_before_the_app_starts(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = provider(monkeypatch, [])

    async def empty(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")

    run_with_engine(settings, empty)

    with pytest.raises(LoadError, match="run `make eval-load`"):
        run(paid(settings), CAP_USD, load=False)
    assert seen == []


def test_without_credentials_no_budget_is_granted_and_no_key_is_left(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_credentials() -> None:
        raise ProviderUnavailableError

    monkeypatch.setattr(anthropic_model, "AnthropicAnswerModel", no_credentials)

    with pytest.raises(AnswerModelNotAvailableError):
        run(paid(settings), CAP_USD)
    assert rows(settings, "SELECT count(*) FROM tenant_budgets") == [(0,)]
    assert rows(settings, "SELECT count(*) FROM api_keys") == [(0,)]


def test_a_run_cut_short_still_reports_its_cost_and_removes_its_keys(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    send = script._send
    asked = 0

    async def fails_on_the_second_ask(*args: Any) -> Any:
        nonlocal asked
        asked += args[1] == "/ask"
        if asked == 2:
            raise ConnectionResetError("text that must not be printed")
        return await send(*args)

    monkeypatch.setattr(script, "_send", fails_on_the_second_ask)

    code, lines = run(paid(settings), CAP_USD)

    assert code == EXIT_INCOMPLETE
    assert "stopped part way: ConnectionResetError" in lines
    assert not any("mean" in line for line in lines)
    assert any(line.startswith(f"cost: ledger 0.{REPLY_COST:06d} USD in 1 ") for line in lines)
    assert rows(settings, "SELECT count(*) FROM api_keys") == [(0,)]


def test_a_database_changed_during_the_run_makes_it_incomplete(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    send_all = script.send_all

    async def then_a_document_goes(app: Any, *args: Any) -> None:
        await send_all(app, *args)
        engine = make_engine(settings)
        try:
            async with engine.begin() as connection:
                await connection.execute(
                    text("DELETE FROM documents WHERE id = (SELECT id FROM documents LIMIT 1)")
                )
        finally:
            await engine.dispose()

    monkeypatch.setattr(script, "send_all", then_a_document_goes)

    code, lines = run(settings)

    assert code == EXIT_INCOMPLETE
    [failed] = [line for line in lines if line.startswith("check after the run failed: ")]
    assert "not stored" in failed


# Kept out of the `raise` lines: a printed frame quotes the source line, never the message.
SECRET_TEXT = "text that must not be printed"


def refuse(monkeypatch: pytest.MonkeyPatch, owner: Any, name: str, error: BaseException) -> None:
    async def fails(*args: Any) -> None:
        raise error

    monkeypatch.setattr(owner, name, fails)


@pytest.mark.parametrize("kind", [ConnectionRefusedError, ValueError])
def test_a_cost_that_cannot_be_read_is_said_to_be_unknown(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, kind: type[Exception]
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    refuse(monkeypatch, script, "read_account", kind(SECRET_TEXT))

    code, lines = run(paid(settings), CAP_USD)

    assert code == EXIT_INCOMPLETE and lines[-1] == "verdict: INCOMPLETE"
    [cost] = [line for line in lines if line.startswith("cost")]
    assert cost.startswith(f"cost: NOT READ ({kind.__name__})")
    assert f"{period_start(datetime.now(UTC)):%Y-%m}" in cost
    assert SECRET_TEXT not in "\n".join(lines)


def test_keys_that_cannot_be_deleted_are_reported_and_hide_no_other_error(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    refuse(monkeypatch, measurement, "delete_key", ConnectionResetError(SECRET_TEXT))

    code, lines = run(settings)

    left = "temporary API keys NOT deleted (ConnectionResetError)"
    assert code == EXIT_INCOMPLETE and any(left in line for line in lines)

    refuse(monkeypatch, script, "send_all", RuntimeError(SECRET_TEXT))

    code, lines = run(settings)

    # An error of no expected type: named, located by its frames, and never quoted.
    assert code == EXIT_INCOMPLETE and lines[-1] == "verdict: INCOMPLETE"
    assert any(left in line for line in lines)
    assert "stopped part way: RuntimeError" in lines
    assert any("in fails" in line for line in lines)
    assert SECRET_TEXT not in "\n".join(lines)


def test_a_failure_before_the_first_request_is_not_a_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = provider(monkeypatch, [])
    refuse(monkeypatch, script, "grant_budgets", ConnectionRefusedError())

    # Raised, not reported: `main` turns it into "cannot run", exit 2.
    with pytest.raises(ConnectionRefusedError):
        run(paid(settings), CAP_USD)
    assert seen == []


def test_a_failed_cost_check_makes_the_run_incomplete(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    monkeypatch.setattr(script, "cost_report", lambda *args: ([], False))

    code, lines = run(paid(settings), CAP_USD)

    assert code == EXIT_INCOMPLETE and lines[-1] == "verdict: INCOMPLETE"


def test_ctrl_c_during_a_paid_run_still_prints_what_it_cost(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    send = script._send
    lines: list[str] = []
    asked = 0

    async def interrupted_on_the_second_ask(*args: Any) -> Any:
        nonlocal asked
        asked += args[1] == "/ask"
        if asked == 2:
            # What asyncio does to the run on Ctrl-C.
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
            await asyncio.sleep(0)
        return await send(*args)

    monkeypatch.setattr(script, "_send", interrupted_on_the_second_ask)

    async def body(engine: AsyncEngine) -> None:
        await loaded(engine)
        await measure(paid(settings), INPUTS, CAP_USD, out=lines.append)

    with pytest.raises(asyncio.CancelledError):
        run_with_engine(settings, body)

    assert any(line.startswith(f"cost: ledger 0.{REPLY_COST:06d} USD in 1 ") for line in lines)
    assert rows(settings, "SELECT count(*) FROM api_keys") == [(0,)]


def test_a_temporary_key_is_its_own_callers_and_only_those_keys_are_deleted(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        kept = await issue_key(engine, tenant="acme", principal="alice", groups=[])
        # In one group and not in `all`, which `issue_key` would add.
        principals = {
            name: await provision_principal(engine, tenant="acme", principal=name, groups=[group])
            for name, group in (("bob", "oncall"), ("carol", "security"))
        }
        authenticator = Authenticator(engine)

        async with temporary_keys(engine, principals, lambda error: None) as keys:
            for name, principal in principals.items():
                assert await authenticator.authenticate(f"Bearer {keys[name]}") == principal

        await authenticator.authenticate(f"Bearer {kept}")

    run_with_engine(settings, body)

    assert rows(settings, "SELECT count(*) FROM api_keys") == [(1,)]


def breaks_at(prefix: str, lines: list[str]) -> Callable[[str], None]:
    """Output that takes lines until one starts with `prefix`, and fails from then on."""
    broken = False

    def out(line: str) -> None:
        nonlocal broken
        broken = broken or line.startswith(prefix)
        if broken:
            raise BrokenPipeError(SECRET_TEXT)
        lines.append(line)

    return out


def run_printing_to(settings: Settings, out: Callable[[str], None]) -> None:
    async def body(engine: AsyncEngine) -> None:
        await loaded(engine)
        await measure(paid(settings), INPUTS, CAP_USD, out=out)

    run_with_engine(settings, body)


@pytest.mark.parametrize("fails_from", ["cost: ", "verdict: "])
def test_output_that_breaks_after_the_requests_is_never_cannot_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch, fails_from: str
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    lines: list[str] = []

    # Not an `OSError`, which `main` takes for a database that was out of reach at the start.
    with pytest.raises(script.ReportNotPrintedError, match="BrokenPipeError") as stopped:
        run_printing_to(settings, breaks_at(fails_from, lines))

    # The cost is the first thing printed after the requests, or else it is in the error.
    printed, unprinted = "\n".join(lines), str(stopped.value)
    assert "cost: ledger " in (unprinted if fails_from == "cost: " else printed)
    assert SECRET_TEXT not in unprinted
    assert rows(settings, "SELECT count(*) FROM api_keys") == [(0,)]


def test_broken_output_hides_neither_the_cost_nor_the_error_before_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [])
    refuse(monkeypatch, script, "send_all", RuntimeError(SECRET_TEXT))
    refuse(monkeypatch, measurement, "delete_key", ConnectionResetError(SECRET_TEXT))

    with pytest.raises(script.ReportNotPrintedError) as stopped:
        run_printing_to(settings, breaks_at("cost: ", []))

    unprinted = str(stopped.value)
    assert unprinted.startswith("BrokenPipeError while handling RuntimeError\ncost: ledger ")
    assert "temporary API keys NOT deleted (ConnectionResetError)" in unprinted
    assert SECRET_TEXT not in unprinted


def test_output_that_breaks_before_the_first_request_is_cannot_run(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = provider(monkeypatch, [])

    with pytest.raises(BrokenPipeError):
        run_printing_to(settings, breaks_at("measure paid ", []))

    assert seen == []
    assert rows(settings, "SELECT count(*) FROM tenant_budgets") == [(0,)]


def test_ctrl_c_while_the_cost_is_read_says_that_it_is_unknown(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider(monkeypatch, [(200, REPLY)] * CASES)
    refuse(monkeypatch, script, "read_account", asyncio.CancelledError())
    lines: list[str] = []

    with pytest.raises(asyncio.CancelledError):
        run_printing_to(settings, lines.append)

    assert lines[-1].startswith("cost: NOT READ (asyncio.exceptions.CancelledError)")
