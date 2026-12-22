"""The budget script's paths that need no database: arguments, failures, what it prints."""

from datetime import UTC, date, datetime
from uuid import uuid4

import pytest

from knowledge_api.config import Settings
from knowledge_api.data.budgets import BudgetRow
from knowledge_api.services.provisioning import UnknownTenantError
from scripts import set_budget
from tests.api.helpers import NO_DATABASE

SETTINGS = Settings(_env_file=None, database_url=NO_DATABASE)
NOW = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)
CANARY = "CANARY-limit-4b1c"
ROW = BudgetRow(
    tenant_id=uuid4(),
    period_start=date(2026, 12, 1),
    limit_micro_usd=5_000_000,
    reserved_micro_usd=40_120,
    spent_micro_usd=1_234_567,
)


class Engine:
    def __init__(self, fail_dispose: bool = False) -> None:
        self.closed = 0
        self._fail_dispose = fail_dispose

    async def dispose(self) -> None:
        self.closed += 1
        if self._fail_dispose:
            raise OSError("connection reset by CANARY")


def run(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    outcome: BudgetRow | BaseException = ROW,
    engine: Engine | None = None,
) -> tuple[int, list[dict[str, object]], Engine]:
    calls: list[dict[str, object]] = []
    used = engine if engine is not None else Engine()

    async def fake_set_budget(engine: object, **kwargs: object) -> BudgetRow:
        calls.append(kwargs)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(set_budget, "make_engine", lambda settings: used)
    monkeypatch.setattr(set_budget, "set_budget", fake_set_budget)
    return set_budget.main(argv, SETTINGS, clock=lambda: NOW), calls, used


def test_the_limit_is_set_in_micro_usd_and_the_row_printed_in_usd(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, calls, engine = run(monkeypatch, ["--tenant", "acme", "--limit-usd", "5"])
    printed = capsys.readouterr()

    assert exit_code == 0
    assert calls == [{"tenant": "acme", "limit_micro_usd": 5_000_000, "release": False, "now": NOW}]
    assert printed.out == (
        "tenant acme | period 2026-12 (UTC) | limit 5.000000 USD | "
        "reserved 0.040120 USD | spent 1.234567 USD\n"
    )
    assert printed.err == ""
    assert engine.closed == 1


def test_release_is_passed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    _, calls, _ = run(monkeypatch, ["--tenant", "acme", "--limit-usd", "1.5", "--release"])

    assert calls[0]["release"] is True
    assert calls[0]["limit_micro_usd"] == 1_500_000


@pytest.mark.parametrize("amount", ["-1", "0.0000001", "nan", "1e1000000", CANARY])
def test_an_invalid_amount_is_a_usage_error_before_the_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], amount: str
) -> None:
    exit_code, calls, engine = run(monkeypatch, ["--tenant", "acme", "--limit-usd", amount])
    printed = capsys.readouterr()

    assert exit_code == 2
    assert (calls, engine.closed) == ([], 0)
    assert printed.out == ""
    assert printed.err.startswith("error: the amount")
    assert CANARY not in printed.err


def test_an_unknown_tenant_is_a_usage_error_that_does_not_quote_the_name(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, _, engine = run(
        monkeypatch, ["--tenant", "canary-tenant", "--limit-usd", "5"], UnknownTenantError()
    )
    printed = capsys.readouterr()

    assert exit_code == 2
    assert engine.closed == 1
    assert printed.out == ""
    assert printed.err == "error: no tenant has this name; create it with `make seed` first\n"


def test_a_name_that_is_not_a_slug_is_a_usage_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # The real service, which checks the name before it opens a connection.
    monkeypatch.setattr(set_budget, "make_engine", lambda settings: Engine())

    exit_code = set_budget.main(["--tenant", "Not A Slug", "--limit-usd", "5"], SETTINGS)
    printed = capsys.readouterr()

    assert exit_code == 2
    assert printed.err.startswith("error: names must be")
    assert "Not A Slug" not in printed.err


def test_an_unreachable_database_is_reported_in_one_line_without_details(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = set_budget.main(["--tenant", "acme", "--limit-usd", "5"], SETTINGS)
    printed = capsys.readouterr()

    assert exit_code == 1
    assert printed.out == ""
    assert printed.err.startswith("error: database failure (")
    assert printed.err.endswith("; the change may not have been stored, run the command again\n")
    assert printed.err.count("\n") == 1
    for detail in ("Traceback", "127.0.0.1", "nobody", "no_database_test"):
        assert detail not in printed.err


def test_a_failure_to_close_the_database_does_not_report_the_limit_as_failed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, _, _ = run(
        monkeypatch, ["--tenant", "acme", "--limit-usd", "5"], engine=Engine(fail_dispose=True)
    )
    printed = capsys.readouterr()

    assert exit_code == 0
    assert printed.out.startswith("tenant acme | ")
    assert printed.err == "warning: closing the database failed (OSError)\n"


def test_the_database_is_closed_when_setting_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    exit_code, _, engine = run(
        monkeypatch, ["--tenant", "acme", "--limit-usd", "5"], ConnectionResetError(CANARY)
    )
    printed = capsys.readouterr()

    assert exit_code == 1
    assert engine.closed == 1
    assert printed.err == (
        "error: database failure (ConnectionResetError); "
        "the change may not have been stored, run the command again\n"
    )
