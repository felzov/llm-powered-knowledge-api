"""`scripts/measure.py` without a database: percentiles, failed requests, the cap, the bill."""

import asyncio
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import pytest
from pydantic import SecretStr

from knowledge_api.config import Settings
from knowledge_api.eval.loading import LoadError
from knowledge_api.services.measurement import Account
from scripts import measure
from scripts.measure import (
    EXIT_CANNOT_RUN,
    EXIT_INCOMPLETE,
    Sample,
    cost_report,
    percentile,
    share_out,
    summary,
)
from scripts.run_eval import CannotRunError

ROOT = Path(__file__).resolve().parents[2]
BANKING, PLATFORM = UUID(int=1), UUID(int=2)


@pytest.mark.parametrize(
    ("values", "percent", "expected"),
    [
        (range(1, 47), 50, 23),
        (range(1, 47), 95, 44),  # 0.95 x 46 = 43.7: the 44th of 46
        (range(1, 101), 95, 95),
        ([3, 1, 2], 50, 2),
        ([7], 95, 7),
    ],
)
def test_a_percentile_is_a_measured_value_by_nearest_rank(
    values: Sequence[float], percent: int, expected: float
) -> None:
    assert percentile(values, percent) == expected


def test_a_failed_request_is_counted_and_not_in_the_percentiles() -> None:
    samples = [
        Sample("a", "/ask", 200, "answered", 2000.0),
        Sample("b", "/ask", 200, "insufficient_evidence", 1000.0),
        Sample("c", "/ask", 429, "budget_exceeded", 1.0),
        Sample("d", "/ask", 503, "provider_unavailable", 60_000.0),
        Sample("a", "/search", 200, "5 results", 10.0),
    ]

    assert summary(samples, "/ask") == [
        "/ask: n 2 | p50 1000.0 ms | p95 2000.0 ms | max 2000.0 ms",
        "/ask: failed 2 | 429 budget_exceeded 1 | 503 provider_unavailable 1",
        "/ask: outcomes | answered 1 | insufficient_evidence 1",
    ]


def test_with_nothing_answered_there_are_no_percentiles() -> None:
    lines = summary([Sample("a", "/search", 500, "internal_error", 5.0)], "/search")

    assert lines == ["/search: n 0", "/search: failed 1 | 500 internal_error 1"]


def test_the_cap_is_shared_by_worst_case_and_never_passed() -> None:
    shares = share_out(2_000_000, {BANKING: 1, PLATFORM: 2})

    assert shares == {BANKING: 666_666, PLATFORM: 1_333_333}


def test_a_run_that_would_never_call_the_model_is_refused() -> None:
    with pytest.raises(CannotRunError, match="ASK_MIN_SCORE"):
        share_out(2_000_000, {BANKING: 0})


@pytest.mark.parametrize(
    ("after", "agree"),
    [
        (Account(5, 130, 4, 130), True),
        (Account(5, 130, 4, 129), False),  # the ledger lacks a cost
        (Account(9, 130, 4, 130), False),  # a reservation was left held
    ],
)
def test_the_bill_is_what_the_run_added_and_must_agree(after: Account, agree: bool) -> None:
    lines, agreed = cost_report(Account(5, 100, 1, 100), after, asked=3)

    assert agreed is agree
    assert ("cost check: ok" in lines) is agree
    assert lines[0].startswith(f"cost: ledger 0.0000{after.ledger_micro_usd - 100} USD in 3 ")


def test_an_unfinished_run_has_no_mean_cost() -> None:
    # The interrupted question is in the ledger and not among the answered ones.
    lines, _ = cost_report(Account(), Account(0, 130, 2, 130), asked=None)

    assert not any("mean" in line for line in lines)


@pytest.mark.parametrize(
    "argv",
    [
        ["paid"],
        ["paid", "--cap-usd", ""],
        ["paid", "--cap-usd", "0"],
        ["free", "--cap-usd", "2"],
    ],
)
def test_a_paid_run_without_a_usable_cap_stops_before_anything_is_read(
    argv: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(*args: object) -> None:
        raise AssertionError("read the inputs")

    monkeypatch.setattr(measure, "read_inputs", unreachable)

    with pytest.raises(SystemExit) as stopped:
        measure.main(argv, Settings(_env_file=None))

    assert stopped.value.code == EXIT_CANNOT_RUN


def stub_run(monkeypatch: pytest.MonkeyPatch, result: int | Exception) -> list[Any]:
    """`main` without a run: `measure` records its arguments, then returns or raises `result`."""
    calls: list[Any] = []

    async def run(settings: Settings, inputs: object, cap: int | None) -> int:
        calls.append((settings, cap))
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(measure, "read_inputs", lambda settings: None)
    monkeypatch.setattr(measure, "measure", run)
    return calls


@pytest.mark.parametrize(
    ("argv", "model", "cap"),
    [(["free"], "fake", None), (["paid", "--cap-usd", "2"], "anthropic", 2_000_000)],
)
def test_a_run_gets_its_modes_model_and_cap_on_the_eval_database(
    argv: list[str], model: str, cap: int | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = stub_run(monkeypatch, EXIT_INCOMPLETE)
    # The other way round in the settings, so that neither is left to chance: a free run with
    # `ANSWER_MODEL=anthropic` in `.env` must not pay.
    settings = Settings(
        _env_file=None,
        answer_model="fake" if model == "anthropic" else "anthropic",
        embedder="fake",
        database_url=SecretStr("postgresql+asyncpg://u:p@127.0.0.1:5435/knowledge_api"),
    )

    assert measure.main(argv, settings) == EXIT_INCOMPLETE

    [(chosen, given_cap)] = calls
    assert (chosen.answer_model, chosen.embedder, given_cap) == (model, "local", cap)
    assert chosen.database_url.get_secret_value().endswith("/knowledge_api_eval")


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (LoadError("run `make eval-load`"), "cannot run: run `make eval-load`\n"),
        (ConnectionRefusedError("host and port"), "ConnectionRefusedError"),
    ],
)
def test_a_run_that_cannot_start_exits_2_and_says_why(
    error: Exception,
    said: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    stub_run(monkeypatch, error)

    assert measure.main(["free"], Settings(_env_file=None)) == EXIT_CANNOT_RUN

    shown = capsys.readouterr().err
    assert said in shown and "host and port" not in shown


def test_a_report_that_cannot_be_printed_after_the_start_is_not_cannot_run(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stub_run(monkeypatch, measure.ReportNotPrintedError("BrokenPipeError"))

    assert measure.main(["free"], Settings(_env_file=None)) == EXIT_INCOMPLETE

    shown = capsys.readouterr().err
    assert "BrokenPipeError" in shown and "usage_ledger" in shown and "cannot run" not in shown


# The real `main` and the real standard output, with only the run replaced.
_WITH_A_CLOSED_PIPE = """
from scripts import measure
async def run(settings, inputs, cap):
    try:
        measure._print("a line")
    except OSError:
        if {sent}:
            raise measure.ReportNotPrintedError("BrokenPipeError") from None
        raise
measure.read_inputs = lambda settings: None
measure.measure = run
measure.run_as_script(["free"])
"""


@pytest.mark.parametrize(("sent", "code"), [(True, EXIT_INCOMPLETE), (False, EXIT_CANNOT_RUN)])
def test_a_closed_pipe_does_not_replace_the_exit_code(
    sent: bool, code: int, tmp_path: Path
) -> None:
    # Python flushes standard output again as it exits and would end with 120.
    reader, writer = os.pipe()
    os.close(reader)
    try:
        ended = subprocess.run(
            [sys.executable, "-c", _WITH_A_CLOSED_PIPE.format(sent=sent)],
            stdout=writer,
            stderr=subprocess.PIPE,
            text=True,
            cwd=tmp_path,  # no `.env` here
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            timeout=60,
            check=False,
        )
    finally:
        os.close(writer)

    assert ended.returncode == code, ended.stderr
    assert "Exception ignored" not in ended.stderr


def test_a_paid_run_refuses_a_deadline_the_app_would_not_start_with(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls = stub_run(monkeypatch, 0)
    settings = Settings(_env_file=None, ask_deadline_s=20)

    assert measure.main(["paid", "--cap-usd", "2"], settings) == EXIT_CANNOT_RUN

    assert calls == []
    assert capsys.readouterr().err.startswith("cannot run: ASK_DEADLINE_S must be at least")


def test_an_invalid_setting_is_named_without_its_value(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def invalid() -> Settings:
        return Settings(_env_file=None, ask_deadline_s=-987)

    monkeypatch.setattr(measure, "Settings", invalid)

    assert measure.main(["free"]) == EXIT_CANNOT_RUN

    assert capsys.readouterr().err == "cannot run: settings not valid (ask_deadline_s)\n"


@pytest.mark.parametrize(
    ("status", "reply", "outcome"),
    [
        (200, {"status": "answered", "text": "words of the answer"}, "answered"),
        (429, {"error": {"code": "budget_exceeded", "message": "x"}}, "budget_exceeded"),
    ],
)
def test_a_sample_holds_milliseconds_and_a_code_never_the_answer(
    status: int, reply: dict[str, Any], outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = SimpleNamespace(perf_counter=iter([1.0, 1.25]).__next__)
    monkeypatch.setattr(measure, "time", clock)
    transport = httpx.MockTransport(lambda request: httpx.Response(status, json=reply))

    async def send() -> Sample:
        async with httpx.AsyncClient(transport=transport, base_url="http://measure") as client:
            return await measure._send(client, "/ask", {"question": "q"}, "a", "key")

    assert asyncio.run(send()) == Sample("a", "/ask", status, outcome, 250.0)
