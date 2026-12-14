import asyncio
import math
import traceback

import pytest
from pydantic import ValidationError

from knowledge_api.domain.citations import CitedQuote
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import AbstainingAnswerModel, FakeAnswerModel, FakeEmbedder
from knowledge_api.providers.protocols import (
    AnswerModel,
    AnswerRequest,
    Embedder,
    ModelOutput,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)

# Checked by mypy, not at runtime: assigning a fake to the Protocol type fails `make typecheck`
# if a method or property is missing or has the wrong signature.
_EMBEDDER: Embedder = FakeEmbedder()
_ANSWER_MODEL: AnswerModel = FakeAnswerModel([])
_ABSTAINING: AnswerModel = AbstainingAnswerModel()

USAGE = Usage(input_tokens=100, output_tokens=20)
REQUEST = AnswerRequest(
    question="How long does a job wait?",
    sources=(SourceChunk(id="c1", text="full jitter"),),
)
OTHER_REQUEST = AnswerRequest(question="Which failures are retried?", sources=())
SENTINEL = "SENTINEL-MODEL-TEXT"


def answered_reply() -> ModelReply:
    output = ModelOutput(
        status="answered",
        answer="With full jitter.",
        citations=(CitedQuote(chunk_id="c1", quote="full jitter"),),
    )
    return ModelReply(stop_reason=StopReason.END_TURN, usage=USAGE, output=output)


# --- FakeEmbedder ---


def test_embedder_returns_one_unit_vector_per_text_in_order() -> None:
    embedder = FakeEmbedder(dimension=16)

    vectors = asyncio.run(embedder.embed_documents(["a", "b", "a"]))

    assert len(vectors) == 3
    assert all(len(v) == 16 for v in vectors)
    assert all(math.isclose(math.hypot(*v), 1.0) for v in vectors)
    assert vectors[0] == vectors[2]
    assert vectors[0] != vectors[1]


def test_embedder_is_deterministic_across_instances_and_methods() -> None:
    first = asyncio.run(FakeEmbedder().embed_documents(["same text"]))[0]
    second = asyncio.run(FakeEmbedder().embed_query("same text"))

    assert first == second


def test_embedder_vector_is_pinned() -> None:
    # A literal, so a change of algorithm (or a switch to the per-process `hash()`) fails here
    # instead of silently changing vectors stored by integration fixtures.
    vector = asyncio.run(FakeEmbedder(dimension=4).embed_query("q"))

    assert [round(x, 6) for x in vector] == [-0.232852, 0.399388, 0.37128, -0.805245]


def test_embedder_dimension_larger_than_one_hash() -> None:
    # 100 floats need 400 bytes: more than one SHA-256 digest (32 bytes).
    vector = asyncio.run(FakeEmbedder(dimension=100).embed_query("q"))

    assert len(vector) == 100
    assert len(set(vector)) == 100


def test_embedder_counts_calls_and_texts() -> None:
    embedder = FakeEmbedder()

    asyncio.run(embedder.embed_documents(["a", "b"]))
    asyncio.run(embedder.embed_query("q"))

    assert embedder.calls == 2
    assert embedder.texts_embedded == 3


def test_embedder_replays_faults_in_order_then_succeeds() -> None:
    embedder = FakeEmbedder(faults=[ProviderUnavailableError(), ProviderTimeoutError()])

    with pytest.raises(ProviderUnavailableError):
        asyncio.run(embedder.embed_documents(["a"]))
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(embedder.embed_query("q"))
    vector = asyncio.run(embedder.embed_query("q"))

    assert len(vector) == embedder.dimension
    assert embedder.calls == 3
    # A failed call embedded nothing.
    assert embedder.texts_embedded == 1


@pytest.mark.parametrize("dimension", [0, -1])
def test_embedder_rejects_dimension_below_one(dimension: int) -> None:
    with pytest.raises(ValueError, match="dimension"):
        FakeEmbedder(dimension=dimension)


# --- FakeAnswerModel ---


def test_answer_model_replays_script_and_records_requests() -> None:
    reply = answered_reply()
    refusal = ModelReply(stop_reason=StopReason.REFUSAL, usage=USAGE, output=None)
    cut_off = ModelReply(stop_reason=StopReason.MAX_TOKENS, usage=USAGE, output=None)
    model = FakeAnswerModel([reply, refusal, cut_off])

    assert asyncio.run(model.answer(REQUEST)) == reply
    assert asyncio.run(model.answer(OTHER_REQUEST)) == refusal
    assert asyncio.run(model.answer(REQUEST)) == cut_off
    assert model.requests == [REQUEST, OTHER_REQUEST, REQUEST]
    assert model.calls == 3


@pytest.mark.parametrize(
    "error",
    [ProviderTimeoutError(), ProviderUnavailableError(), ModelOutputError(usage=USAGE)],
    ids=["timeout", "unavailable", "invalid-output"],
)
def test_answer_model_raises_scripted_errors(error: ProviderError) -> None:
    model = FakeAnswerModel([error])

    with pytest.raises(type(error)):
        asyncio.run(model.answer(REQUEST))
    assert model.calls == 1


def test_answer_model_continues_after_a_scripted_error() -> None:
    # The shape the phase 6 retry tests need: a failed attempt, then a good one.
    reply = answered_reply()
    model = FakeAnswerModel([ProviderTimeoutError(), reply])

    with pytest.raises(ProviderTimeoutError):
        asyncio.run(model.answer(REQUEST))
    assert asyncio.run(model.answer(REQUEST)) == reply
    assert model.calls == 2


def test_answer_model_fails_loudly_when_script_runs_out() -> None:
    model = FakeAnswerModel([])

    with pytest.raises(AssertionError, match="script exhausted"):
        asyncio.run(model.answer(REQUEST))
    assert model.calls == 1


# --- reply and output contracts ---


@pytest.mark.parametrize(
    ("stop_reason", "has_output"),
    [
        (StopReason.END_TURN, False),
        (StopReason.REFUSAL, True),
        (StopReason.MAX_TOKENS, True),
    ],
    ids=["end-turn-without-output", "refusal-with-output", "max-tokens-with-output"],
)
def test_reply_has_output_exactly_on_end_turn(stop_reason: StopReason, has_output: bool) -> None:
    output = answered_reply().output if has_output else None

    with pytest.raises(ValueError, match="end_turn"):
        ModelReply(stop_reason=stop_reason, usage=USAGE, output=output)


def test_reply_converts_a_plain_string_stop_reason() -> None:
    # The SDK gives a str. "end_turn" the string must be held to the same rule as the enum.
    reply = ModelReply(stop_reason="end_turn", usage=USAGE, output=answered_reply().output)  # type: ignore[arg-type]

    assert reply.stop_reason is StopReason.END_TURN
    with pytest.raises(ValueError, match="end_turn"):
        ModelReply(stop_reason="end_turn", usage=USAGE, output=None)  # type: ignore[arg-type]


def test_reply_rejects_an_unknown_stop_reason() -> None:
    with pytest.raises(ValueError):
        ModelReply(stop_reason="pause_turn", usage=USAGE, output=None)  # type: ignore[arg-type]


@pytest.mark.parametrize(("input_tokens", "output_tokens"), [(-1, 0), (0, -1)])
def test_usage_rejects_negative_counts(input_tokens: int, output_tokens: int) -> None:
    with pytest.raises(ValueError, match="negative"):
        Usage(input_tokens=input_tokens, output_tokens=output_tokens)


def test_model_output_parses_the_answer_schema() -> None:
    output = ModelOutput.model_validate_json(
        '{"status": "insufficient_evidence", "answer": "", "citations": []}'
    )

    assert output.status == "insufficient_evidence"
    assert output.citations == ()


@pytest.mark.parametrize(
    "payload",
    [
        '{"status": "maybe", "answer": "", "citations": []}',
        '{"status": "answered", "answer": "x"}',
        '{"status": "answered", "answer": "x", "citations": [{"chunk_id": "c1"}]}',
        '{"status": "answered", "answer": "x", "citations": [], "tool": "rm"}',
        '{"status": "answered", "answer": "x", "citations": [{"chunk_id": "c1", "quote": "q", '
        '"note": "n"}]}',
        '{"status": "answered", "answer": "", "citations": []}',
        '{"status": "answered", "answer": " \\n", "citations": []}',
    ],
    ids=[
        "unknown-status",
        "no-citations-field",
        "citation-without-quote",
        "extra-field",
        "extra-field-in-citation",
        "answered-without-text",
        "answered-with-blank-text",
    ],
)
def test_model_output_rejects_other_shapes(payload: str) -> None:
    with pytest.raises(ValidationError):
        ModelOutput.model_validate_json(payload)


def test_abstaining_output_may_have_empty_text_and_no_citations() -> None:
    output = ModelOutput(status="insufficient_evidence", answer="", citations=())

    assert output.status == "insufficient_evidence"


@pytest.mark.parametrize(
    "payload",
    [
        f'{{"status": "{SENTINEL}", "answer": "", "citations": []}}',
        # A citation that is a string, not an object: the rejected value is the sentinel.
        f'{{"status": "answered", "answer": "x", "citations": ["{SENTINEL}"]}}',
    ],
    ids=["field-value", "nested-citation"],
)
def test_model_output_errors_do_not_echo_the_reply(payload: str) -> None:
    with pytest.raises(ValidationError) as caught:
        ModelOutput.model_validate_json(payload)

    assert SENTINEL not in str(caught.value)


def test_provider_errors_have_fixed_messages() -> None:
    assert str(ProviderTimeoutError()) == "provider call timed out"
    assert str(ProviderUnavailableError()) == "provider unavailable"
    assert str(ModelOutputError(usage=USAGE)) == "model output did not match the answer schema"


def test_model_output_error_carries_the_billed_usage() -> None:
    assert ModelOutputError(usage=USAGE).usage == USAGE


def _sdk_error() -> RuntimeError:
    return RuntimeError(SENTINEL)  # stands in for an SDK error quoting the prompt


def _format(error: BaseException) -> str:
    return "".join(traceback.format_exception(error))


# The rule adapters follow (errors.py): `from None`. These pin why, with the two forms it rules
# out, so the reason survives in the tests and not only in a docstring.


def test_error_raised_from_none_does_not_show_the_sdk_error() -> None:
    with pytest.raises(ProviderUnavailableError) as caught:
        try:
            raise _sdk_error()
        except RuntimeError:
            raise ProviderUnavailableError() from None

    assert SENTINEL not in _format(caught.value)


def test_error_raised_from_the_sdk_error_shows_it() -> None:
    with pytest.raises(ProviderUnavailableError) as caught:
        try:
            raise _sdk_error()
        except RuntimeError as exc:
            raise ProviderUnavailableError() from exc

    assert SENTINEL in _format(caught.value)


def test_the_abstaining_model_never_answers_and_uses_no_tokens() -> None:
    reply = asyncio.run(AbstainingAnswerModel().answer(REQUEST))

    assert reply.stop_reason is StopReason.END_TURN
    assert reply.output is not None
    assert (reply.output.status, reply.output.citations) == ("insufficient_evidence", ())
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (0, 0)
