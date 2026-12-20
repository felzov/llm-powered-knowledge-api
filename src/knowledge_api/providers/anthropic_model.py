"""The real `AnswerModel`: one Messages API call to Claude, through the official SDK (ADR 0001 C).

One request per question: the system rules and the fenced sources and question from
`domain/prompt.py`, an answer schema the reply must fill (structured output), effort `low` and a
token cap. No `tools`, no `thinking` (it cannot be switched off on this model; effort is the
control), no `temperature` (refused by the API). What comes back is read in this order:

1. `stop_reason`, before anything is parsed: a reply cut off at the token cap is broken JSON with
   HTTP 200. `max_tokens` and `refusal` are replies without an answer (`ModelReply` with no
   output); `end_turn` is the only one with an answer; every other value the SDK knows
   (`stop_sequence`, `tool_use`, `pause_turn`, `model_context_window_exceeded`) is a reply this
   request cannot produce, so it is `ModelOutputError`, which the service turns into an
   abstention.
2. The content: exactly one text block (thinking blocks are skipped), parsed into `ModelOutput`.
   Anything else is `ModelOutputError`. Both carry the billed usage.

A value the pinned SDK does not know yet (a new stop reason, content block type or refusal
category) never gets that far: replies are validated strictly, so it is `ProviderReplyError`,
and its usage is lost (budgets charge it its worst case). The fields that failed are logged by
path, without their values.

Failures are mapped once, here, to `ProviderError` (`errors.py`, ADR 0005): a status worth
another attempt (408, 409, 429, 5xx) or no connection is `ProviderUnavailableError`, with the
wait the provider asked for; any other status is `ProviderRejectedError`; a 200 that is not a
readable message is `ProviderReplyError`; a timeout is `ProviderTimeoutError`. Always
`from None`: an SDK exception's text can hold part of the request, and a chained one would be
printed with any traceback. The SDK's own retries are off (`max_retries=0`, the wrapper in
phase 6 decides), and one deadline bounds the whole call, connection and slow replies included,
because the SDK's timeout applies to each network step and its default is 10 minutes.

The SDK logs every request in full at DEBUG ("Request options", the prompt included) whenever
its `anthropic` logger has DEBUG on: with `ANTHROPIC_LOG=debug`, or when the root logger is at
DEBUG. Importing this module sets that logger to WARNING, which also overrides `ANTHROPIC_LOG`
(the SDK reads it when it is imported, before this module), and puts a filter on the logger
that writes those lines, which drops them even when that logger is given a level of its own.
Replies are validated strictly (`_strict_response_validation`): without it the SDK hands back
whatever a proxy answered (an HTML page) instead of a `Message`, and the adapter would fail with
a 500.

Missing credentials are found when the adapter is built, not on the first call: the SDK would
raise a plain `TypeError` while building that call's request, outside its own error types.

The SDK's OpenTelemetry spans are switched off in code (`open_telemetry=False`): a client left
without the option reads `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE`, and in `content` mode
the spans carry the prompt, so an environment variable alone could export document text.

The app uses it only with `ANSWER_MODEL=anthropic`, inside retries and the caller's tenant
budget (`main.py`, ADR 0005); `scripts/ask_smoke.py` and the eval build it on their own.
"""

import asyncio
import logging
import math
from collections.abc import Mapping
from typing import Any, Final

import anthropic
from anthropic.types import Message
from pydantic import ValidationError

from knowledge_api.domain.prompt import build_prompt
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    StopReason,
    Usage,
)

logger = logging.getLogger(__name__)


class _DropRequestBodies(logging.Filter):
    """Drops the SDK's "Request options" lines, which hold the whole request body."""

    def filter(self, record: logging.LogRecord) -> bool:
        return not str(record.msg).startswith("Request options")


# Above DEBUG: the SDK's debug lines carry the request body (see the module docstring). The
# filter holds even if `anthropic._base_client`, the logger that writes them, gets a level.
logging.getLogger("anthropic").setLevel(logging.WARNING)
logging.getLogger("anthropic._base_client").addFilter(_DropRequestBodies())

MODEL_ID: Final = "claude-opus-5-5"
# ADR 0001 rule 7, provisional until the eval (phase 5): the spike's largest reply was 479 output
# tokens at every effort, and effort made no difference on its question.
MAX_TOKENS: Final = 2000
EFFORT: Final = "low"
# One call, connection to last byte. An assumption: the spike's calls took 1.3-5.6 s.
TIMEOUT_S: Final = 30.0
# List prices of MODEL_ID in USD per million tokens (cached 2026-11-03, as in ADR 0001), for
# estimates and caps (`make ask-smoke`, the eval). An estimate: the invoice is the record.
PRICE_IN_PER_MTOK: Final = 4.0
PRICE_OUT_PER_MTOK: Final = 20.0

# Written by hand, not generated from `ModelOutput`: pydantic's schema carries titles and the
# classes' docstrings, which the spike measured at 208 more input tokens per call. A unit test
# holds the two equal.
ANSWER_SCHEMA: Final[dict[str, Any]] = {
    "type": "object",
    "properties": {
        "status": {"type": "string", "enum": ["answered", "insufficient_evidence"]},
        "answer": {"type": "string"},
        "citations": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"chunk_id": {"type": "string"}, "quote": {"type": "string"}},
                "required": ["chunk_id", "quote"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["status", "answer", "citations"],
    "additionalProperties": False,
}

# Content blocks a reply may carry next to its one text block: thinking is always on for this
# model, and its blocks come back empty unless asked for.
_SKIPPED_BLOCKS: Final = frozenset({"thinking", "redacted_thinking"})


class AnthropicAnswerModel:
    """`AnswerModel` over the Messages API. Close it with `aclose()` when done."""

    model_id = MODEL_ID

    def __init__(
        self,
        *,
        api_key: str | None = None,
        timeout_s: float = TIMEOUT_S,
        http_client: anthropic.DefaultAsyncHttpxClient | None = None,
    ) -> None:
        # No `api_key`: the SDK finds the credentials itself (`ANTHROPIC_API_KEY`, or the profile
        # `ant auth login` stores). `http_client` is for tests, which answer from a mock transport.
        if timeout_s <= 0:
            raise ValueError("the timeout must be positive")
        self._timeout_s = timeout_s
        try:
            self._client = anthropic.AsyncAnthropic(
                api_key=api_key,
                timeout=timeout_s,
                max_retries=0,
                open_telemetry=False,
                http_client=http_client,
                _strict_response_validation=True,
            )
        except anthropic.AnthropicError as error:
            # A profile that is named (`ANTHROPIC_PROFILE`) but cannot be read.
            logger.warning("answer model has no usable credentials: %s", type(error).__name__)
            raise ProviderUnavailableError() from None
        client = self._client
        if client.api_key is None and client.auth_token is None and client.credentials is None:
            logger.warning("answer model has no credentials (ant auth login or ANTHROPIC_API_KEY)")
            raise ProviderUnavailableError()

    async def aclose(self) -> None:
        await self._client.close()

    async def answer(self, request: AnswerRequest) -> ModelReply:
        prompt = build_prompt(
            request.question, [(source.id, source.text) for source in request.sources]
        )
        try:
            async with asyncio.timeout(self._timeout_s):
                message = await self._client.messages.create(
                    model=MODEL_ID,
                    max_tokens=MAX_TOKENS,
                    system=prompt.system,
                    messages=[{"role": "user", "content": prompt.user}],
                    output_config={
                        "effort": EFFORT,
                        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
                    },
                )
        # The deadline first, then the SDK's own timeout, which is a kind of connection error.
        except TimeoutError:
            logger.warning("answer model call timed out (deadline %.1f s)", self._timeout_s)
            raise ProviderTimeoutError() from None
        except anthropic.APITimeoutError:
            logger.warning("answer model call timed out (SDK timeout %.1f s)", self._timeout_s)
            raise ProviderTimeoutError() from None
        except anthropic.APIStatusError as error:
            # The status and the request id say what happened; the body is never logged.
            raise _status_error(error) from None
        except anthropic.APIResponseValidationError as error:
            # A reply the pinned SDK cannot read as a `Message`: a value it does not know yet, or
            # missing fields. Where it failed, never what it said.
            logger.warning("answer model reply is not a valid message: %s", _failed_fields(error))
            raise ProviderReplyError() from None
        except anthropic.AnthropicError as error:
            # No connection, or an SDK error of a kind not listed above. The request may have
            # reached the provider before the connection went, so it may have been billed.
            logger.warning("answer model call failed: %s", type(error).__name__)
            raise ProviderUnavailableError(maybe_billed=True) from None
        except ValueError as error:
            # A 200 whose body is not JSON (a proxy page, an empty or cut-off body): the SDK
            # parses it outside its own error types.
            logger.warning("answer model reply is not JSON: %s", type(error).__name__)
            raise ProviderReplyError() from None
        return _reply(message)


# Statuses worth another attempt, as the SDK's own retry rule has them: request timeout, lock
# conflict, rate limit, and every 5xx (529 is "overloaded"). Any other status is a refusal of
# this request that would come back the same.
_RETRYABLE_STATUSES: Final = frozenset({408, 409, 429})


def _status_error(error: anthropic.APIStatusError) -> ProviderError:
    status = error.status_code
    if status in _RETRYABLE_STATUSES or status >= 500:
        retry_after = _retry_after(error.response.headers)
        logger.warning(
            "answer model call failed: %s status=%d request_id=%s retry_after=%s",
            type(error).__name__,
            status,
            error.request_id,
            retry_after,
        )
        return ProviderUnavailableError(retry_after=retry_after)
    # ERROR, not WARNING: a refused request is usually this server's fault (a key, a model id, a
    # request shape the API does not accept), and every later request will be refused too.
    logger.error(
        "answer model rejected the request: %s status=%d request_id=%s",
        type(error).__name__,
        status,
        error.request_id,
    )
    return ProviderRejectedError()


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """The wait the provider asked for, in seconds: `retry-after-ms`, else `retry-after`.

    Only a number counts; an HTTP date, a negative, infinite or unreadable value is None (no
    hint), so a header can never make the wrapper wait for ever or fail.
    """
    for name, scale in (("retry-after-ms", 1000.0), ("retry-after", 1.0)):
        value = headers.get(name)
        if value is None:
            continue
        try:
            seconds = float(value) / scale
        except ValueError:
            continue
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    return None


def _failed_fields(error: anthropic.APIResponseValidationError) -> str:
    cause = error.__cause__
    if not isinstance(cause, ValidationError):
        return "unknown"
    return ", ".join(
        f"{'.'.join(str(part) for part in item['loc'])} ({item['type']})"
        for item in cause.errors(include_input=False, include_url=False)
    )


def _reply(message: Message) -> ModelReply:
    try:
        usage = Usage(
            input_tokens=message.usage.input_tokens, output_tokens=message.usage.output_tokens
        )
    except ValueError:
        logger.warning("answer model reply reports negative token counts")
        raise ProviderReplyError() from None
    stop_reason = message.stop_reason
    if stop_reason == "max_tokens":
        return ModelReply(stop_reason=StopReason.MAX_TOKENS, usage=usage, output=None)
    if stop_reason == "refusal":
        category = message.stop_details.category if message.stop_details else None
        logger.warning("answer model refused (category=%s)", category)
        return ModelReply(stop_reason=StopReason.REFUSAL, usage=usage, output=None)
    if stop_reason != "end_turn":
        logger.warning("answer model stopped for an unexpected reason: %s", stop_reason)
        raise ModelOutputError(usage=usage)
    return ModelReply(stop_reason=StopReason.END_TURN, usage=usage, output=_output(message, usage))


def _output(message: Message, usage: Usage) -> ModelOutput:
    kept = [block for block in message.content if block.type not in _SKIPPED_BLOCKS]
    if len(kept) != 1 or kept[0].type != "text":
        logger.warning(
            "answer model reply has unexpected content: %s", [block.type for block in kept]
        )
        raise ModelOutputError(usage=usage)
    try:
        return ModelOutput.model_validate_json(kept[0].text)
    except ValidationError:
        # The error is not logged: with input hidden it says little, and the text is the model's.
        logger.warning("answer model reply does not match the answer schema")
        raise ModelOutputError(usage=usage) from None
