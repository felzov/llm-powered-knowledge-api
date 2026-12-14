"""`make ask-smoke` with a scripted fake model: what it prints and how it exits. No real call."""

import asyncio
import logging
from pathlib import Path

import pytest

from knowledge_api.domain.citations import CitedQuote
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import ModelOutput, ModelReply, StopReason, Usage
from scripts.ask_smoke import QUESTION, SOURCES, cost_usd, main, smoke
from tests.unit.test_anthropic_model import without_credentials

USAGE = Usage(input_tokens=2000, output_tokens=300)
GOOD_QUOTE = "first pause the queue with `make pause-ingest`"


def answered(*quotes: tuple[str, str], status: str = "answered") -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=USAGE,
        output=ModelOutput(
            status=status,  # type: ignore[arg-type]
            answer="Pause the queue, wait for the batch, then restart."
            if status == "answered"
            else "",
            citations=tuple(CitedQuote(chunk_id=s, quote=q) for s, q in quotes),
        ),
    )


def run(script: list[ModelReply | ProviderError]) -> tuple[int, list[str], FakeAnswerModel]:
    model = FakeAnswerModel(script)
    lines: list[str] = []
    code = asyncio.run(smoke(model, out=lines.append))
    return code, lines, model


def test_an_answer_with_verified_citations_exits_zero() -> None:
    code, lines, model = run([answered(("S1", GOOD_QUOTE))])

    assert code == 0
    assert lines[-1] == "verdict: answered, every citation verified"
    assert "  cites S1, quote 46 chars, verified" in lines
    assert "citations 1: verified 1, rejected 0" in lines
    # One call, with the script's own two sources and question.
    (request,) = model.requests
    assert (request.question, request.sources) == (QUESTION, SOURCES)


@pytest.mark.parametrize(
    "reply",
    [
        answered(("S1", GOOD_QUOTE), ("S2", "words that are in no source at all")),
        answered(("S1", "words that are in no source at all")),
        answered(),
        answered(status="insufficient_evidence"),
        ModelReply(stop_reason=StopReason.MAX_TOKENS, usage=USAGE, output=None),
        ModelReply(stop_reason=StopReason.REFUSAL, usage=USAGE, output=None),
    ],
    ids=["one-rejected", "all-rejected", "no-citations", "abstained", "truncated", "refused"],
)
def test_any_other_reply_exits_three(reply: ModelReply) -> None:
    code, lines, _ = run([reply])

    assert code == 3
    assert lines[-1].startswith("verdict: ")
    assert "every citation verified" not in lines[-1]


def test_a_reply_outside_the_schema_exits_three_with_its_cost() -> None:
    code, lines, _ = run([ModelOutputError(usage=USAGE)])

    assert code == 3
    assert "cost 0.0140 USD" in lines
    assert lines[-1] == "verdict: not an answer (invalid_model_output; the log line above says why)"


@pytest.mark.parametrize("error", [ProviderTimeoutError(), ProviderUnavailableError()])
def test_a_failed_call_exits_two(error: ProviderError) -> None:
    code, lines, _ = run([error])

    assert code == 2
    assert f"call failed: {type(error).__name__} ({error})" in lines


def test_the_cost_is_at_list_price() -> None:
    # 4 and 20 USD per million input and output tokens.
    assert cost_usd(1_000_000, 0) == 4.0
    assert cost_usd(0, 1_000_000) == 20.0
    assert cost_usd(2000, 300) == pytest.approx(0.014)


def test_the_good_quote_is_in_the_first_source() -> None:
    # The fixture above must stay a real quote, or the zero-exit test proves nothing.
    assert GOOD_QUOTE in SOURCES[0].text


def test_without_credentials_main_exits_two_and_prints_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # No call is made: the adapter refuses to be built, and the reason is on stdout for the record.
    without_credentials(monkeypatch, tmp_path)
    handlers = list(logging.getLogger("knowledge_api").handlers)

    code = asyncio.run(main())

    printed = capsys.readouterr().out.splitlines()
    assert code == 2
    assert "log: answer model has no credentials (ant auth login or ANTHROPIC_API_KEY)" in printed
    assert printed[-1] == "verdict: no reply (check `ant auth status` or ANTHROPIC_API_KEY)"
    # The stdout handler is taken off again.
    assert logging.getLogger("knowledge_api").handlers == handlers
