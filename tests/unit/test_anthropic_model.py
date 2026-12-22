"""The Anthropic adapter against a mock transport: what it sends, and how each reply is read.

No network: every response comes from `httpx2.MockTransport` (the SDK runs on `httpx2`, not
`httpx`). These tests prove the request and the mapping, never answer quality.
"""

import asyncio
import json
import logging
import traceback
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import anthropic
import httpx2
import pytest

from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.prompt import SYSTEM_PROMPT
from knowledge_api.providers.anthropic_model import (
    ANSWER_SCHEMA,
    EFFORT,
    MAX_TOKENS,
    MODEL_ID,
    TIMEOUT_S,
    AnthropicAnswerModel,
)
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.protocols import (
    AnswerModel,
    AnswerRequest,
    ModelOutput,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)

# Checked by mypy, not at runtime: the adapter must satisfy the Protocol.
_MODEL: AnswerModel = AnthropicAnswerModel(api_key="test-key-not-real")

QUESTION_CANARY = "CANARY-adapter-question-61d4"
DOCUMENT_CANARY = "CANARY-adapter-document-0b9f"
REQUEST = AnswerRequest(
    question=f"When does the worker restart? {QUESTION_CANARY}",
    sources=(
        SourceChunk(id="S1", text=f"Stop the worker, then start it again. {DOCUMENT_CANARY}"),
        SourceChunk(id="S2", text="Keys rotate every ninety days."),
    ),
)
ANSWER = {
    "status": "answered",
    "answer": "Stop it, then start it again.",
    "citations": [{"chunk_id": "S1", "quote": "Stop the worker, then start it again"}],
}
USAGE = {"input_tokens": 300, "output_tokens": 40}
JSON_TYPE = {"content-type": "application/json"}

Handler = Callable[[httpx2.Request], Coroutine[None, None, httpx2.Response]]


def message(
    *,
    stop_reason: str | None = "end_turn",
    content: list[dict[str, Any]] | None = None,
    **fields: Any,
) -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": MODEL_ID,
        "content": [{"type": "text", "text": json.dumps(ANSWER)}] if content is None else content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": USAGE,
        **fields,
    }


def replying(
    status: int, body: Any, headers: dict[str, str] | None = None
) -> tuple[Handler, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    async def handler(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return httpx2.Response(
            status, json=body, headers={"request-id": "req_test", **(headers or {})}
        )

    return handler, seen


def raising(error: Exception) -> Handler:
    async def handler(request: httpx2.Request) -> httpx2.Response:
        raise error

    return handler


def model_with(handler: Handler, *, timeout_s: float = TIMEOUT_S) -> AnthropicAnswerModel:
    client = anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler))
    return AnthropicAnswerModel(
        api_key="test-key-not-real", timeout_s=timeout_s, http_client=client
    )


def ask(model: AnthropicAnswerModel, request: AnswerRequest = REQUEST) -> ModelReply:
    async def run() -> ModelReply:
        try:
            return await model.answer(request)
        finally:
            await model.aclose()

    return asyncio.run(run())


def failure(handler: Handler, **options: Any) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        ask(model_with(handler, **options))
    return caught.value


# --- the request ---


def test_the_request_carries_the_cap_effort_schema_and_nothing_else() -> None:
    handler, seen = replying(200, message())

    ask(model_with(handler))

    (request,) = seen
    assert request.url.path == "/v1/messages"
    body = json.loads(request.content)
    # The whole body, so a `tools`, `thinking`, `temperature` or anything else added fails here.
    assert set(body) == {"model", "max_tokens", "system", "messages", "output_config"}
    assert (body["model"], body["max_tokens"]) == ("claude-opus-5-5", 2000)
    assert body["output_config"] == {
        "effort": "low",
        "format": {"type": "json_schema", "schema": ANSWER_SCHEMA},
    }
    assert body["system"] == SYSTEM_PROMPT
    (user,) = body["messages"]
    assert user["role"] == "user"
    # The fenced prompt from `domain/prompt.py`: both sources, ids S1 and S2, then the question.
    assert user["content"].startswith("Tags in this message use: ")
    assert 'id="S1"' in user["content"] and 'id="S2"' in user["content"]
    assert DOCUMENT_CANARY in user["content"] and QUESTION_CANARY in user["content"]
    assert (MAX_TOKENS, EFFORT) == (2000, "low")


def test_each_request_carries_the_timeout() -> None:
    handler, seen = replying(200, message())

    ask(model_with(handler, timeout_s=12.5))

    # The SDK's per-step timeout, as the transport receives it (the deadline is tested below).
    assert seen[0].extensions["timeout"] == {
        "connect": 12.5,
        "read": 12.5,
        "write": 12.5,
        "pool": 12.5,
    }
    assert TIMEOUT_S == 30.0


def test_the_client_is_built_without_retries_tracing_or_lax_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pinned on the SDK's public constructor. `open_telemetry=False` makes the client ignore
    # `ANTHROPIC_OPEN_TELEMETRY_TRACES_CONTENT_MODE=content`, in which its spans carry the prompt.
    built: list[dict[str, Any]] = []
    real = anthropic.AsyncAnthropic

    def spy(**options: Any) -> anthropic.AsyncAnthropic:
        built.append(options)
        return real(**options)

    monkeypatch.setattr(anthropic, "AsyncAnthropic", spy)

    AnthropicAnswerModel(api_key="test-key-not-real", timeout_s=12.5)

    (options,) = built
    assert options["max_retries"] == 0
    assert options["timeout"] == 12.5
    assert options["open_telemetry"] is False
    assert options["_strict_response_validation"] is True


def test_a_failed_attempt_is_made_once() -> None:
    handler, seen = replying(529, {"type": "error", "error": {"type": "overloaded_error"}})

    failure(handler)

    assert len(seen) == 1


def without_credentials(monkeypatch: pytest.MonkeyPatch, home: Path) -> None:
    # Nothing the SDK could find: no key or token in the environment, no profile on disk.
    for name in (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_PROFILE",
        "ANTHROPIC_CONFIG_DIR",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))


def test_no_credentials_fail_when_the_adapter_is_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # Left to the call, the SDK raises a plain `TypeError` while building the request: a 500.
    without_credentials(monkeypatch, tmp_path)

    with (
        caplog.at_level(logging.WARNING, logger="knowledge_api"),
        pytest.raises(ProviderUnavailableError),
    ):
        AnthropicAnswerModel()

    assert "no credentials" in caplog.text


def test_a_named_profile_that_cannot_be_read_fails_when_the_adapter_is_built(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    without_credentials(monkeypatch, tmp_path)
    monkeypatch.setenv("ANTHROPIC_PROFILE", "no-such-profile")

    with pytest.raises(ProviderUnavailableError) as caught:
        AnthropicAnswerModel()

    assert caught.value.__suppress_context__


@pytest.mark.parametrize("timeout_s", [0.0, -1.0])
def test_a_timeout_must_be_positive(timeout_s: float) -> None:
    with pytest.raises(ValueError):
        AnthropicAnswerModel(api_key="test-key-not-real", timeout_s=timeout_s)


def test_the_hand_written_schema_is_the_answer_models_schema() -> None:
    # What the model is asked for must be what `ModelOutput` accepts: pydantic's schema, with
    # the reference inlined and the titles and descriptions it adds removed.
    generated = ModelOutput.model_json_schema()
    definitions = generated.pop("$defs")

    def plain(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return plain(definitions[node["$ref"].rsplit("/", 1)[-1]])
            return {k: plain(v) for k, v in node.items() if k not in {"title", "description"}}
        if isinstance(node, list):
            return [plain(item) for item in node]
        return node

    assert plain(generated) == ANSWER_SCHEMA


# --- reading the reply ---


def test_an_answer_is_parsed_with_its_usage() -> None:
    handler, _ = replying(200, message())

    reply = ask(model_with(handler))

    assert reply.stop_reason is StopReason.END_TURN
    assert reply.usage == Usage(input_tokens=300, output_tokens=40)
    assert reply.output == ModelOutput(
        status="answered",
        answer="Stop it, then start it again.",
        citations=(CitedQuote(chunk_id="S1", quote="Stop the worker, then start it again"),),
    )


def test_thinking_blocks_next_to_the_text_are_skipped() -> None:
    content = [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": json.dumps(ANSWER)},
    ]
    handler, _ = replying(200, message(content=content))

    assert ask(model_with(handler)).output is not None


def test_cut_off_at_the_cap_is_truncated_and_not_parsed() -> None:
    # A cut-off reply is broken JSON with HTTP 200: it must not be read as an answer.
    content = [{"type": "text", "text": '{"status": "answered", "answer": "Stop'}]
    handler, _ = replying(200, message(stop_reason="max_tokens", content=content))

    reply = ask(model_with(handler))

    assert (reply.stop_reason, reply.output) == (StopReason.MAX_TOKENS, None)
    assert reply.usage.output_tokens == 40


def test_a_refusal_has_no_output_and_its_category_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    details = {"type": "refusal", "category": "cyber", "explanation": None}
    handler, _ = replying(200, message(stop_reason="refusal", content=[], stop_details=details))

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        reply = ask(model_with(handler))

    assert (reply.stop_reason, reply.output) == (StopReason.REFUSAL, None)
    assert "refused (category=cyber)" in caplog.text


@pytest.mark.parametrize(
    "fields",
    [{}, {"stop_details": None}, {"stop_details": {"type": "refusal", "category": None}}],
    ids=["no-details", "null-details", "no-category"],
)
def test_a_refusal_without_a_category_is_still_a_refusal(fields: dict[str, Any]) -> None:
    handler, _ = replying(200, message(stop_reason="refusal", content=[], **fields))

    assert ask(model_with(handler)).stop_reason is StopReason.REFUSAL


def test_a_refusals_explanation_is_never_logged(caplog: pytest.LogCaptureFixture) -> None:
    # Free text from the model, which may quote a source.
    details = {"type": "refusal", "category": "cyber", "explanation": DOCUMENT_CANARY}
    handler, _ = replying(200, message(stop_reason="refusal", content=[], stop_details=details))

    with caplog.at_level(logging.DEBUG):
        ask(model_with(handler))

    assert DOCUMENT_CANARY not in caplog.text


@pytest.mark.parametrize(
    "stop_reason",
    ["stop_sequence", "tool_use", "pause_turn", "model_context_window_exceeded", None],
)
def test_any_other_stop_reason_is_invalid_output_with_its_usage(stop_reason: str | None) -> None:
    handler, _ = replying(200, message(stop_reason=stop_reason))

    error = failure(handler)

    assert isinstance(error, ModelOutputError)
    assert error.usage == Usage(input_tokens=300, output_tokens=40)


@pytest.mark.parametrize(
    "content",
    [
        [],
        [{"type": "text", "text": json.dumps(ANSWER)}] * 2,
        [{"type": "tool_use", "id": "toolu_1", "name": "x", "input": {}}],
        [{"type": "text", "text": "not json"}],
        [{"type": "text", "text": json.dumps({**ANSWER, "extra": 1})}],
        [{"type": "text", "text": json.dumps({**ANSWER, "status": "maybe"})}],
        [{"type": "text", "text": json.dumps({**ANSWER, "answer": " "})}],
        [{"type": "text", "text": json.dumps({"status": "answered", "answer": "x"})}],
    ],
    ids=[
        "no-block",
        "two-text-blocks",
        "tool-use-block",
        "not-json",
        "extra-field",
        "unknown-status",
        "blank-answer",
        "no-citations-field",
    ],
)
def test_an_end_turn_reply_that_is_not_one_valid_answer_is_invalid_output(
    content: list[dict[str, Any]],
) -> None:
    handler, _ = replying(200, message(content=content))

    error = failure(handler)

    assert isinstance(error, ModelOutputError)
    assert error.usage.input_tokens == 300


# --- failures ---


ERROR_BODY = {"type": "error", "error": {"type": "some_error", "message": "m"}}


@pytest.mark.parametrize("status", [408, 409, 429, 500, 502, 503, 504, 529])
def test_a_status_worth_another_attempt_is_unavailable(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    handler, seen = replying(status, ERROR_BODY)

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        error = failure(handler)

    assert type(error) is ProviderUnavailableError
    assert error.retry_after is None
    # The provider answered with a status: nothing was produced, so nothing is charged.
    assert error.maybe_billed is False
    # One attempt: the SDK's own retries are off, retrying is the wrapper's job.
    assert len(seen) == 1
    assert f"status={status} request_id=req_test" in caplog.text
    assert [r.levelno for r in caplog.records] == [logging.WARNING]


@pytest.mark.parametrize("status", [400, 401, 402, 403, 404, 413, 422, 451])
def test_any_other_error_status_is_a_rejection_logged_as_an_error(
    status: int, caplog: pytest.LogCaptureFixture
) -> None:
    handler, seen = replying(status, ERROR_BODY)

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        error = failure(handler)

    assert type(error) is ProviderRejectedError
    assert len(seen) == 1
    assert f"status={status} request_id=req_test" in caplog.text
    assert [r.levelno for r in caplog.records] == [logging.ERROR]


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after": "7"}, 7.0),
        ({"retry-after": "0.5"}, 0.5),
        ({"retry-after": "0"}, 0.0),
        ({"retry-after-ms": "1500"}, 1.5),
        # The millisecond header is the more precise one, so it wins.
        ({"retry-after-ms": "250", "retry-after": "9"}, 0.25),
        # An unreadable millisecond header does not hide a readable one.
        ({"retry-after-ms": "soon", "retry-after": "3"}, 3.0),
        ({"retry-after-ms": "-5", "retry-after": "3"}, 3.0),
        ({"retry-after-ms": "inf", "retry-after": "3"}, 3.0),
    ],
)
@pytest.mark.parametrize("status", [429, 503, 529])
def test_the_wait_the_provider_asks_for_is_carried(
    status: int, headers: dict[str, str], expected: float
) -> None:
    handler, _ = replying(status, ERROR_BODY, headers)

    error = failure(handler)

    assert isinstance(error, ProviderUnavailableError)
    assert error.retry_after == expected


@pytest.mark.parametrize(
    "value",
    ["Wed, 21 Oct 2026 07:28:00 GMT", "-1", "inf", "nan", "soon", ""],
    ids=["http-date", "negative", "inf", "nan", "word", "empty"],
)
def test_a_wait_that_is_not_a_plain_number_of_seconds_is_no_hint(value: str) -> None:
    # Never a reason to wait for ever, to wait a negative time, or to fail the mapping.
    handler, _ = replying(503, ERROR_BODY, {"retry-after": value})

    error = failure(handler)

    assert isinstance(error, ProviderUnavailableError)
    assert error.retry_after is None


def test_a_rejection_carries_no_wait_even_if_one_was_sent() -> None:
    handler, _ = replying(400, ERROR_BODY, {"retry-after": "5"})

    error = failure(handler)

    assert type(error) is ProviderRejectedError
    assert not hasattr(error, "retry_after")


@pytest.mark.parametrize(
    "fault",
    [httpx2.ConnectError("refused"), httpx2.RemoteProtocolError("closed mid-reply")],
    ids=["no-connection", "connection-lost"],
)
def test_a_failed_or_lost_connection_is_unavailable_and_may_have_been_billed(
    fault: Exception,
) -> None:
    # The request may have reached the provider before the connection went (ADR 0005).
    error = failure(raising(fault))

    assert type(error) is ProviderUnavailableError
    assert error.maybe_billed is True


def test_the_sdks_timeout_is_a_timeout_not_a_connection_error() -> None:
    # `APITimeoutError` is a subclass of `APIConnectionError`: caught first, or it becomes a 503.
    error = failure(raising(httpx2.ReadTimeout("slow")))

    assert type(error) is ProviderTimeoutError


def test_the_deadline_bounds_a_reply_that_never_finishes() -> None:
    # The mock transport ignores the SDK's per-step timeouts, as a server that sends a byte now
    # and then would; only the adapter's own deadline stops the call.
    async def slow(request: httpx2.Request) -> httpx2.Response:
        await asyncio.sleep(5)
        return httpx2.Response(200, json=message())

    error = failure(slow, timeout_s=0.05)

    assert type(error) is ProviderTimeoutError


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, content=b"<html>proxy error</html>"),
        httpx2.Response(200, json={"type": "message"}),
        httpx2.Response(200, json=message(usage={"input_tokens": "many"})),
        httpx2.Response(200, json=message(usage={"input_tokens": -1, "output_tokens": 5})),
        httpx2.Response(200, content=b"<html>bad gateway</html>", headers=JSON_TYPE),
        httpx2.Response(200, content=b"", headers=JSON_TYPE),
        httpx2.Response(200, content=b'{"id": "msg_', headers=JSON_TYPE),
    ],
    ids=[
        "html",
        "json-without-fields",
        "wrong-field-type",
        "negative-usage",
        "html-labelled-json",
        "empty-labelled-json",
        "cut-off-json",
    ],
)
def test_a_reply_that_is_not_a_message_is_a_reply_error(response: httpx2.Response) -> None:
    calls = 0

    async def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal calls
        calls += 1
        return response

    error = failure(handler)

    assert type(error) is ProviderReplyError
    assert calls == 1
    assert error.__suppress_context__


@pytest.mark.parametrize(
    ("fields", "path"),
    [
        ({"stop_reason": "brand_new_reason"}, "stop_reason"),
        ({"content": [{"type": "brand_new_block"}]}, "content.0"),
        (
            {"stop_reason": "refusal", "stop_details": {"type": "refusal", "category": "new"}},
            "stop_details",
        ),
    ],
    ids=["stop-reason", "block-type", "refusal-category"],
)
def test_a_value_the_pinned_sdk_does_not_know_is_a_reply_error_named_by_path(
    fields: dict[str, Any], path: str, caplog: pytest.LogCaptureFixture
) -> None:
    # A known limit (ADR 0003 rule 10): strict validation fails before the stop reason is read,
    # so the reply is not `invalid_model_output` and its usage is lost (ADR 0005: charged its
    # worst case, not retried).
    handler, _ = replying(200, message(**fields))

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        error = failure(handler)

    assert type(error) is ProviderReplyError
    assert f"not a valid message: {path}" in caplog.text


def test_the_sdks_debug_log_is_off_because_it_holds_the_request(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Root at DEBUG, as `LOG_LEVEL`-style setups or `ANTHROPIC_LOG=debug` would make it.
    handler, _ = replying(200, message())

    with caplog.at_level(logging.DEBUG):
        ask(model_with(handler))

    assert logging.getLogger("anthropic").level == logging.WARNING
    assert not [r for r in caplog.records if r.name.startswith("anthropic")]
    assert QUESTION_CANARY not in caplog.text and DOCUMENT_CANARY not in caplog.text


def test_the_request_body_stays_out_even_with_the_sdks_logger_at_debug(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A logging config that names the SDK's logger directly overrides the parent's WARNING.
    handler, _ = replying(200, message())

    with caplog.at_level(logging.DEBUG, logger="anthropic._base_client"):
        ask(model_with(handler))

    # The SDK did log at DEBUG, so the check below is not empty, but not the request body.
    assert [r for r in caplog.records if r.name == "anthropic._base_client"]
    assert "Request options" not in caplog.text
    assert QUESTION_CANARY not in caplog.text and DOCUMENT_CANARY not in caplog.text


@pytest.mark.parametrize(
    "handler",
    [
        replying(400, {"type": "error", "error": {"type": "x", "message": QUESTION_CANARY}})[0],
        replying(500, {"echo": f"{QUESTION_CANARY} {DOCUMENT_CANARY}"})[0],
        raising(httpx2.ConnectError(f"refused {DOCUMENT_CANARY}")),
        raising(httpx2.ReadTimeout(f"slow {QUESTION_CANARY}")),
        replying(200, message(content=[{"type": "text", "text": f"{DOCUMENT_CANARY} no json"}]))[0],
    ],
    ids=["400-echo", "500-echo", "connect", "timeout", "bad-output"],
)
def test_no_prompt_or_error_text_reaches_the_error_its_traceback_or_the_log(
    handler: Handler, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.DEBUG):
        error = failure(handler)

    # `from None`: the SDK exception, whose text can hold the request, is not the cause, and the
    # context is suppressed, so a traceback does not print it. (It stays on `__context__`.)
    assert error.__cause__ is None and error.__suppress_context__
    printed = "".join(traceback.format_exception(error))
    for canary in (QUESTION_CANARY, DOCUMENT_CANARY):
        assert canary not in printed
        assert canary not in caplog.text
