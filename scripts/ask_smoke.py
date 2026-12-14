"""One real answer through the Anthropic adapter: `make ask-smoke` (PLAN P4-D6).

The tests prove the adapter against a mock transport; this checks it against the API once:
that the request is accepted as built (schema, effort, cap), and that the reply comes back
through the same reading the app uses (stop reason, one text block, `ModelOutput`), with
quotes the project's verifier accepts. One question, answerable from the first of two sources.
Both sources are written here for the purpose: no real document is sent.

It costs money: one call, about 0.02 USD at list price (the phase 1 spike's calls of this size
cost 0.020-0.021 USD). Run by Max only, never by tests or CI. Credentials are the SDK's own:
`ant auth login`, or `ANTHROPIC_API_KEY` in the environment; the script never reads `.env`.
Record a run with `set -o pipefail; make -s ask-smoke | tee docs/measurements/ask-smoke.txt`
(`pipefail` keeps the script's exit code; without it the pipe exits with `tee`'s). The adapter's
warnings (an error status, a refusal category, why a reply was not an answer) are printed to
stdout as `log:` lines, so the record holds the reason as well as the verdict.

It proves the plumbing on one easy question, nothing about answer quality (phase 5).

Exit: 0 when the answer came back with at least one verified citation and none rejected;
3 when the call worked but the reply was anything else (the lines above say what); 2 when the
call failed or could not be made (no credentials, no connection, an error status, a timeout).
1 is left to Python.
"""

import asyncio
import logging
import platform
import sys
import time
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from typing import Final

from knowledge_api.domain.citations import verify_quotes
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.anthropic_model import AnthropicAnswerModel
from knowledge_api.providers.errors import ModelOutputError, ProviderError, ProviderTimeoutError
from knowledge_api.providers.protocols import AnswerModel, AnswerRequest, SourceChunk, StopReason

# List prices in USD per million tokens for claude-opus-5-5 (cached 2026-11-03, as in ADR 0001).
# An estimate: the invoice is the record.
PRICE_IN: Final = 4.0
PRICE_OUT: Final = 20.0

QUESTION: Final = "How do I restart the ingest worker without losing queued jobs?"
SOURCES: Final = (
    SourceChunk(
        id="S1",
        text=(
            "To restart the ingest worker, first pause the queue with `make pause-ingest` so no "
            "new jobs are taken. Wait until the worker reports that its current batch is done, "
            "then stop it and start it again. Jobs that were queued while it was paused stay in "
            "the queue and are processed once the worker is back."
        ),
    ),
    SourceChunk(
        id="S2",
        text=(
            "API keys for the reporting service are rotated every ninety days. The old key keeps "
            "working for one day after a new one is issued, so clients can switch without errors."
        ),
    ),
)


def cost_usd(input_tokens: int, output_tokens: int) -> float:
    return (input_tokens * PRICE_IN + output_tokens * PRICE_OUT) / 1_000_000


async def smoke(model: AnswerModel, out: Callable[[str], None] = print) -> int:
    """Ask `QUESTION` once and print what came back. Returns the exit code."""
    out(f"ask_smoke {datetime.now(UTC):%Y-%m-%d %H:%M} UTC")
    out(
        f"model {model.model_id} | prompt {PROMPT_VERSION} | effort {anthropic_model.EFFORT} | "
        f"max_tokens {anthropic_model.MAX_TOKENS} | timeout {anthropic_model.TIMEOUT_S} s"
    )
    out(f"anthropic {version('anthropic')} | python {platform.python_version()}")
    out(f"question: {QUESTION}")

    started = time.perf_counter()
    try:
        reply = await model.answer(AnswerRequest(question=QUESTION, sources=SOURCES))
    except ModelOutputError as error:
        out(f"latency {time.perf_counter() - started:.1f} s")
        out(f"reply could not be used as an answer | usage {error.usage}")
        out(f"cost {cost_usd(error.usage.input_tokens, error.usage.output_tokens):.4f} USD")
        out("verdict: not an answer (invalid_model_output; the log line above says why)")
        return 3
    except ProviderTimeoutError as error:
        out(f"latency {time.perf_counter() - started:.1f} s")
        out(f"call failed: {type(error).__name__} ({error})")
        out(f"verdict: no reply within {anthropic_model.TIMEOUT_S} s")
        return 2
    except ProviderError as error:
        out(f"latency {time.perf_counter() - started:.1f} s")
        out(f"call failed: {type(error).__name__} ({error})")
        out("verdict: no reply (the log line above gives the status or the error type)")
        return 2
    out(f"latency {time.perf_counter() - started:.1f} s")
    usage = reply.usage
    out(
        f"stop_reason {reply.stop_reason} | tokens in {usage.input_tokens} out "
        f"{usage.output_tokens} | cost {cost_usd(usage.input_tokens, usage.output_tokens):.4f} USD"
    )
    if reply.stop_reason is not StopReason.END_TURN or reply.output is None:
        out(f"verdict: not an answer ({reply.stop_reason})")
        return 3

    output = reply.output
    out(f"status {output.status}")
    out(f"answer: {output.answer}")
    sent = {source.id: source.text for source in SOURCES}
    for citation in output.citations:
        rejected = verify_quotes([citation], sent).rejected
        result = f"rejected ({rejected[0]})" if rejected else "verified"
        out(f"  cites {citation.chunk_id}, quote {len(citation.quote)} chars, {result}")
    checked = verify_quotes(output.citations, sent)
    out(
        f"citations {len(output.citations)}: verified {len(checked.verified)}, "
        f"rejected {len(checked.rejected)}"
    )
    if output.status == "answered" and checked.verified and not checked.rejected:
        out("verdict: answered, every citation verified")
        return 0
    out("verdict: the call worked, but not as an answer with only verified citations")
    return 3


async def main() -> int:
    # The adapter's warnings go to stdout with the rest, so a recorded run keeps them.
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("log: %(message)s"))
    app_logger = logging.getLogger("knowledge_api")
    app_logger.addHandler(handler)
    app_logger.setLevel(logging.WARNING)
    try:
        try:
            model = AnthropicAnswerModel()
        except ProviderError as error:
            print(f"cannot call the model: {type(error).__name__} ({error})")
            print("verdict: no reply (check `ant auth status` or ANTHROPIC_API_KEY)")
            return 2
        try:
            return await smoke(model)
        finally:
            await model.aclose()
    finally:
        app_logger.removeHandler(handler)


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
