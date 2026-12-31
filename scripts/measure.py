"""Time `/search` and `/ask` for the golden questions: `make measure`, `make measure-paid`.

Needs `make model`, `make eval-db` and `make eval-load`. The app `make run` serves is started in
this process on the eval database with the local embedder, and each golden question is sent as its
caller would send it, with an API key: first all to `/search`, then all to `/ask`, one request at a
time. A time holds everything the app does for the request: authentication, embedding, retrieval,
and for `/ask` the answer model and `query_log`, in a paid run also each attempt's reservation and
settlement, the call to the provider over the network, and the waits between attempts. It leaves
out the network between client and app and the HTTP server, and says nothing about concurrent
requests.

The first request does not find a cold database: the check before the run reads every chunk row,
then one uncounted `/search` goes first, and a paid run has also retrieved for every question, to
price it. `/ask` comes after `/search`. So compare neither the two endpoints nor the two modes'
`/search` closely.

- `free`: `/ask` answers with the fake that always abstains. No cost.
- `paid`: the real model, behind the app's own retries and tenant budgets. `--cap-usd` is shared
  out as budgets by each tenant's worst case, so the budget refuses what could pass the cap; like
  any budget it can be passed by a reply that costs more than its worst case. The cost printed is
  what `usage_ledger` was charged, not the provider's bill: an attempt whose usage is unknown (a
  timeout, a lost connection) is charged its worst case.

Only 200s are in the percentiles (nearest rank). Every other answer is counted beside them and
makes the run incomplete, so a refusal that took 3 ms never makes `/ask` look fast. An abstention
is a 200; the outcomes are listed.

The database is checked before and after (`verify_eval_database`). The run leaves `query_log` rows,
and for a paid run `usage_ledger` rows and this month's budgets; its API keys are deleted.

Prints case ids, codes and numbers, never a question or an answer. Exit 0: complete. 4: a request
failed, or the run stopped part way, or the budgets, the ledger or the database are not as they
should be afterwards, or the report could not be printed. 2: it could not start; nothing was spent.
1 is left to Python. Ctrl-C prints what it cost and what was measured, then ends without a verdict.
If the output is gone by then (`| tee` ends on Ctrl-C too), the cost goes to standard error; to keep
a record, send the output to a file.
"""

import argparse
import asyncio
import math
import os
import platform
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Final, NoReturn
from uuid import UUID

import httpx
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error
from knowledge_api.domain.cost import (
    InvalidAmountError,
    TokenPrices,
    format_usd,
    parse_usd,
    period_start,
    worst_case_micro_usd,
)
from knowledge_api.domain.errors import DomainError
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.eval.loading import Caller, LoadError
from knowledge_api.eval.schema import GoldenCase, GoldenSet, GoldenSetError
from knowledge_api.main import (
    ATTEMPT_TIMEOUT_S,
    AnswerModelNotAvailableError,
    create_app_from_settings,
)
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.local_embedder import ModelNotAvailableError
from knowledge_api.providers.retrying import check_limits
from knowledge_api.services.eval_load import verify_eval_database
from knowledge_api.services.eval_run import CasePass, HarnessError, retrieval_pass
from knowledge_api.services.measurement import (
    Account,
    grant_budgets,
    read_account,
    temporary_keys,
)
from scripts.eval_db import eval_settings
from scripts.reindex import configured_model_id, make_embedder
from scripts.run_eval import CannotRunError, Inputs, database_failure, read_inputs

EXIT_OK: Final = 0
EXIT_CANNOT_RUN: Final = 2
EXIT_INCOMPLETE: Final = 4
FREE: Final = "free"
PAID: Final = "paid"
_PRICES: Final = TokenPrices.from_usd_per_mtok(
    anthropic_model.PRICE_IN_PER_MTOK, anthropic_model.PRICE_OUT_PER_MTOK
)


@dataclass(frozen=True, slots=True)
class Sample:
    """One request: what it answered (`outcome` is a code or a count, never text) and its time."""

    case_id: str
    endpoint: str
    status: int
    outcome: str
    ms: float


def percentile(values: Sequence[float], percent: int) -> float:
    """Nearest rank: the smallest value with at least `percent` % of the values at or below it."""
    return sorted(values)[math.ceil(len(values) * percent / 100) - 1]


def summary(samples: Sequence[Sample], endpoint: str) -> list[str]:
    mine = [sample for sample in samples if sample.endpoint == endpoint]
    times = [sample.ms for sample in mine if sample.status == 200]
    failed = Counter(f"{s.status} {s.outcome}" for s in mine if s.status != 200)
    line = f"{endpoint}: n {len(times)}"
    if times:
        line += (
            f" | p50 {percentile(times, 50):.1f} ms | p95 {percentile(times, 95):.1f} ms"
            f" | max {max(times):.1f} ms"
        )
    lines = [line, f"{endpoint}: failed {failed.total()}{_counts(failed)}"]
    if endpoint == "/ask":
        outcomes = Counter(sample.outcome for sample in mine if sample.status == 200)
        lines.append(f"{endpoint}: outcomes{_counts(outcomes)}")
    return lines


def _counts(counter: Counter[str]) -> str:
    return "".join(f" | {name} {count}" for name, count in sorted(counter.items()))


# --- the requests ---


async def send_all(
    app: FastAPI, golden: GoldenSet, keys: Mapping[Caller, str], samples: list[Sample]
) -> None:
    """Every question to `/search`, then to `/ask`. `samples` fills as they are answered."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://measure", timeout=None
    ) as client:
        # Not counted: opens the pool's first connection and fills PostgreSQL's cache a little.
        first = golden.cases[0]
        await _send(client, "/search", {"query": first.question}, first.id, keys[_caller(first)])
        for endpoint, field in (("/search", "query"), ("/ask", "question")):
            for case in golden.cases:
                body = {field: case.question}
                samples.append(await _send(client, endpoint, body, case.id, keys[_caller(case)]))


async def _send(
    client: httpx.AsyncClient, endpoint: str, body: dict[str, str], case_id: str, key: str
) -> Sample:
    started = time.perf_counter()
    response = await client.post(endpoint, json=body, headers={"Authorization": f"Bearer {key}"})
    ms = (time.perf_counter() - started) * 1000
    reply = response.json()
    if response.status_code != 200:
        outcome = reply["error"]["code"]
    elif endpoint == "/search":
        outcome = f"{len(reply['results'])} results"
    else:
        outcome = reply.get("reason", reply["status"])
    return Sample(case_id, endpoint, response.status_code, outcome, ms)


def _caller(case: GoldenCase) -> Caller:
    return (case.caller.tenant, tuple(sorted(case.caller.groups)))


# --- the paid run's money ---


async def worst_cases(
    engine: AsyncEngine,
    settings: Settings,
    golden: GoldenSet,
    principals: Mapping[Caller, Principal],
) -> dict[UUID, int]:
    """Each tenant's worst case in micro-USD: every question that reaches the model, once."""
    embedder = make_embedder(settings)
    try:
        passes = await retrieval_pass(engine, embedder, golden, principals, k=settings.ask_top_k)
    finally:
        close = getattr(embedder, "close", None)
        if callable(close):
            close()
    totals = {item.principal.tenant_id: 0 for item in passes}
    for item in passes:
        if item.reaches_model(settings.ask_min_score):
            totals[item.principal.tenant_id] += _worst_case(item)
    return totals


def _worst_case(item: CasePass) -> int:
    request = item.request()
    sources = [(source.id, source.text) for source in request.sources]
    return worst_case_micro_usd(_PRICES, request.question, sources, anthropic_model.MAX_TOKENS)


def share_out(cap: int, worst: Mapping[UUID, int]) -> dict[UUID, int]:
    """`cap` divided in proportion to each tenant's worst case; rounded down, never over it."""
    total = sum(worst.values())
    if not total:
        raise CannotRunError("no question reaches the model: check ASK_MIN_SCORE")
    return {tenant_id: cap * part // total for tenant_id, part in worst.items()}


def cost_report(before: Account, after: Account, asked: int | None) -> tuple[list[str], bool]:
    """What the run cost, and whether budgets and ledger agree on it with nothing left held.

    `asked` is the number of questions, or None if not all were answered: then there is no mean,
    because the ledger also holds what the failed or interrupted ones cost.
    """
    spent = after.spent_micro_usd - before.spent_micro_usd
    ledger = after.ledger_micro_usd - before.ledger_micro_usd
    held = after.reserved_micro_usd - before.reserved_micro_usd
    attempts = after.attempts - before.attempts
    agree = spent == ledger and held == 0
    lines = [
        f"cost: ledger {format_usd(ledger)} USD in {attempts} attempts | "
        f"budgets spent {format_usd(spent)} USD | still reserved {format_usd(held)} USD",
        f"cost check: {'ok' if agree else 'FAILED: budgets and ledger disagree, or some is held'}",
    ]
    if asked is not None:
        lines.insert(1, f"cost per question: mean {format_usd(ledger // asked)} USD, n {asked}")
    return lines, agree


def cost_not_read(error: BaseException, period: date) -> str:
    return (
        f"cost: NOT READ ({describe_error(error)}); paid calls may have been made: "
        f"see usage_ledger for {period:%Y-%m}"
    )


# --- the run ---


class ReportNotPrintedError(Exception):
    """Requests were sent, then printing failed.

    The message holds the type of what failed, the type of the error being handled at the time, if
    any, and the lines that were not printed, the cost usually first.

    Not an `OSError`, though a closed pipe or a full disk is one: `main` takes those for a
    database that was out of reach, and says that nothing was spent.
    """


def _print(line: str) -> None:
    # Flushed, so that a failure shows here and not only when Python exits.
    print(line, flush=True)


async def measure(
    settings: Settings,
    inputs: Inputs,
    cap: int | None,
    *,
    out: Callable[[str], None] = _print,
) -> int:
    """One run on `settings`' database; `cap` in micro-USD for a paid run, None for a free one.

    Raises if it cannot start. From the first request on, a failure is reported and returned.
    """
    engine = make_engine(settings)
    try:
        return await _measure(engine, settings, inputs, cap, out)
    finally:
        await engine.dispose()


async def _measure(
    engine: AsyncEngine,
    settings: Settings,
    inputs: Inputs,
    cap: int | None,
    out: Callable[[str], None],
) -> int:
    started_at = datetime.now(UTC)
    sending = complete = finished = keys_left = False

    unprinted: list[str] = []  # why printing first failed, then each line lost since

    def say(line: str) -> None:
        try:
            out(line)
        except OSError as error:
            if not sending:
                raise
            if not unprinted:
                handled = error.__context__
                during = "" if handled is None else f" while handling {describe_error(handled)}"
                unprinted.append(f"{describe_error(error)}{during}")
            unprinted.append(line)
            raise ReportNotPrintedError("\n".join(unprinted)) from None

    async def verified() -> dict[Caller, Principal]:
        return await verify_eval_database(
            engine,
            inputs.corpus,
            chunk_max_chars=settings.chunk_max_chars,
            model_id=configured_model_id(settings),
        )

    principals = await verified()
    for line in header(settings, inputs, started_at):
        say(line)
    shares: dict[UUID, int] = {}
    if cap is not None:
        worst = await worst_cases(engine, settings, inputs.golden, principals)
        shares = share_out(cap, worst)
        say(
            f"cap {format_usd(cap)} USD | worst case of one attempt per question "
            f"{format_usd(sum(worst.values()))} USD"
        )

    period = period_start(started_at)
    samples: list[Sample] = []
    before: Account | None = None

    def report_keys_left(error: Exception) -> None:
        nonlocal keys_left
        keys_left = True
        say(f"{len(principals)} temporary API keys NOT deleted ({describe_error(error)})")

    try:
        async with temporary_keys(engine, principals, report_keys_left) as keys:
            try:
                # Leaving the app waits for its settlements, so the bill is read after it.
                app = create_app_from_settings(settings)
                async with app.router.lifespan_context(app):
                    if shares:
                        before = await grant_budgets(engine, shares, period)
                    sending = True
                    await send_all(app, inputs.golden, keys, samples)
            finally:
                # However it ended, Ctrl-C included: what it cost, then what was measured.
                complete = _all_answered(samples, inputs.golden)
                if before is not None:
                    # Reported here, so it never takes the place of the error that ended the run.
                    try:
                        after = await read_account(engine, shares, period)
                    except asyncio.CancelledError as error:
                        say(cost_not_read(error, period))
                        raise
                    except Exception as error:
                        lines, agree = [cost_not_read(error, period)], False
                    else:
                        asked = len(inputs.golden.cases) if complete else None
                        lines, agree = cost_report(before, after, asked)
                    complete = complete and agree
                    for line in lines:
                        say(line)
                if sending:
                    _report(samples, say)
        finished = True
        await verified()
    except ReportNotPrintedError:
        raise
    except Exception as error:
        # Any type: once requests were sent, money may be spent, and "cannot run" would be wrong.
        if not sending:
            raise
        reason = str(error) if isinstance(error, LoadError) else describe_error(error)
        say(f"{'check after the run failed' if finished else 'stopped part way'}: {reason}")
        if not isinstance(error, (LoadError, OSError, SQLAlchemyError)):
            # A bug: where it happened. Frames are code locations, without the message.
            say("".join(traceback.format_tb(error.__traceback__)).rstrip())
        complete = False
    complete = complete and not keys_left
    say(f"verdict: {'complete' if complete else 'INCOMPLETE'}")
    return EXIT_OK if complete else EXIT_INCOMPLETE


def header(settings: Settings, inputs: Inputs, started_at: datetime) -> list[str]:
    real = settings.answer_model == "anthropic"
    model = (
        f"{anthropic_model.MODEL_ID} | effort {anthropic_model.EFFORT} | "
        f"max_tokens {anthropic_model.MAX_TOKENS} | prompt {PROMPT_VERSION}"
        if real
        else "fake, always abstains"
    )
    return [
        f"measure {PAID if real else FREE} {started_at:%Y-%m-%d %H:%M} UTC",
        f"code {inputs.git_sha[:12]}{' (with uncommitted changes)' if inputs.git_dirty else ''} | "
        f"python {platform.python_version()} | {platform.platform()}",
        "in-process, one request at a time: no HTTP server, no network between client and app",
        f"golden set v{inputs.golden.dataset_version}, {len(inputs.golden.cases)} questions | "
        f"corpus {len(inputs.corpus.manifest.entries)} documents",
        f"embedder {configured_model_id(settings)} | answer model {model}",
        f"settings: ASK_TOP_K={settings.ask_top_k} ASK_MIN_SCORE={settings.ask_min_score:g} "
        f"CHUNK_MAX_CHARS={settings.chunk_max_chars} ASK_MAX_ATTEMPTS={settings.ask_max_attempts} "
        f"ASK_DEADLINE_S={settings.ask_deadline_s:g}",
    ]


def _all_answered(samples: Sequence[Sample], golden: GoldenSet) -> bool:
    """Whether each question got a 200 from each endpoint."""
    return len(samples) == 2 * len(golden.cases) and all(s.status == 200 for s in samples)


def _report(samples: Sequence[Sample], say: Callable[[str], None]) -> None:
    for sample in samples:
        say(
            f"  {sample.endpoint} {sample.case_id}: {sample.status} {sample.outcome} "
            f"{sample.ms:.1f} ms"
        )
    for endpoint in ("/search", "/ask"):
        for line in summary(samples, endpoint):
            say(line)


# --- entry point ---


def _arguments(argv: Sequence[str] | None) -> tuple[str, int | None]:
    parser = argparse.ArgumentParser(
        prog="measure", description="Time /search and /ask for the golden questions."
    )
    parser.add_argument("mode", choices=[FREE, PAID])
    parser.add_argument("--cap-usd", help="the most a paid run may spend, e.g. 2")
    arguments = parser.parse_args(argv)
    if (arguments.mode == PAID) != (arguments.cap_usd is not None):
        parser.error("`paid` needs --cap-usd, and only `paid` takes it")
    if arguments.cap_usd is None:
        return arguments.mode, None
    try:
        cap = parse_usd(arguments.cap_usd)
    except InvalidAmountError as error:
        parser.error(f"--cap-usd: {error}")
    if not cap:
        parser.error("--cap-usd must be more than 0")
    return arguments.mode, cap


def run_settings(settings: Settings, mode: str) -> Settings:
    """`settings` on the eval database, with the local embedder and the mode's answer model."""
    return eval_settings(settings).model_copy(
        update={
            "embedder": "local",
            "answer_model": "anthropic" if mode == PAID else "fake",
            # The app's own warnings go to standard error; its line per request would drown them.
            "log_level": "WARNING",
        }
    )


def check_retry_limits(settings: Settings) -> None:
    """The app's own startup check, made before any work so that it ends as "cannot run"."""
    try:
        check_limits(
            max_attempts=settings.ask_max_attempts,
            deadline_s=settings.ask_deadline_s,
            attempt_timeout_s=ATTEMPT_TIMEOUT_S,
        )
    except ValueError as error:
        raise CannotRunError(str(error)) from None


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    mode, cap = _arguments(argv)
    try:
        resolved = settings if settings is not None else Settings()
    except ValidationError as error:
        # Field names only: the settings hide the values they were given.
        names = sorted({str(problem["loc"][0]) for problem in error.errors() if problem["loc"]})
        print(f"cannot run: settings not valid ({', '.join(names)})", file=sys.stderr)
        return EXIT_CANNOT_RUN
    try:
        chosen = run_settings(resolved, mode)
        if mode == PAID:
            check_retry_limits(chosen)
        return asyncio.run(measure(chosen, read_inputs(chosen), cap))
    except ReportNotPrintedError as error:
        print(
            f"the report could not be printed: {error}\n"
            "Requests were sent; what a paid run cost is in usage_ledger",
            file=sys.stderr,
        )
        return EXIT_INCOMPLETE
    except (
        AnswerModelNotAvailableError,
        CannotRunError,
        GoldenSetError,
        HarnessError,
        LoadError,
        ModelNotAvailableError,
    ) as error:
        print(f"cannot run: {error}", file=sys.stderr)
    except DomainError as error:
        print(f"cannot run: the retrieval pass failed ({error.code.value})", file=sys.stderr)
    except (OSError, SQLAlchemyError) as error:
        print(database_failure(error), file=sys.stderr)
    return EXIT_CANNOT_RUN


def run_as_script(argv: Sequence[str] | None = None) -> NoReturn:
    code = main(argv)
    try:
        sys.stdout.flush()
    except OSError:
        # What could not be printed is still buffered. Python would flush it again as it exits,
        # fail, and exit 120 instead of `code`.
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
    sys.exit(code)


if __name__ == "__main__":
    run_as_script()
