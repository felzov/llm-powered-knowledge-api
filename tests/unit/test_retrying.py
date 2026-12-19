"""The retry wrapper against scripted fakes: what is retried, how long it waits, when it stops.

Most tests record the waits instead of sleeping; the deadline tests use real short sleeps, so
they prove the call ends in time on the event loop's clock (PLAN P6 criterion 1).
"""

import asyncio
import logging
import time
import traceback

import pytest

from knowledge_api.domain.citations import CitedQuote
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import (
    AnswerModel,
    AnswerRequest,
    ModelOutput,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)
from knowledge_api.providers.retrying import BACKOFF_BASE_S, BACKOFF_CAP_S, RetryingAnswerModel

QUESTION_CANARY = "CANARY-retry-question-5e21"
DOCUMENT_CANARY = "CANARY-retry-document-a73c"
REQUEST = AnswerRequest(
    question=f"Which failures are retried? {QUESTION_CANARY}",
    sources=(SourceChunk(id="S1", text=f"Only the unavailable ones. {DOCUMENT_CANARY}"),),
)
REPLY = ModelReply(
    stop_reason=StopReason.END_TURN,
    usage=Usage(input_tokens=10, output_tokens=5),
    output=ModelOutput(
        status="answered",
        answer="Only the unavailable ones.",
        citations=(CitedQuote(chunk_id="S1", quote="Only the unavailable ones"),),
    ),
)
# Real time, small: how much later than its deadline a call may end on a busy test machine.
MARGIN_S = 0.25

# Checked by mypy: the wrapper is itself an `AnswerModel`.
_MODEL: AnswerModel = RetryingAnswerModel(
    FakeAnswerModel([]), max_attempts=1, deadline_s=1.0, attempt_timeout_s=1.0
)


class Waits:
    """Records each wait instead of sleeping."""

    def __init__(self) -> None:
        self.seen: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.seen.append(seconds)


class SlowModel:
    """Takes `seconds` per call, like a reply that trickles in; fails first if told to."""

    model_id = "fake-slow-model"

    def __init__(self, seconds: float, failures: int = 0) -> None:
        self.seconds = seconds
        self.failures = failures
        self.calls = 0

    async def answer(self, request: AnswerRequest) -> ModelReply:
        self.calls += 1
        if self.calls <= self.failures:
            raise ProviderUnavailableError()
        await asyncio.sleep(self.seconds)
        return REPLY


def wrapped(
    inner: AnswerModel,
    *,
    max_attempts: int = 3,
    deadline_s: float = 60.0,
    attempt_timeout_s: float = 30.0,
    jitter: float = 1.0,
    waits: Waits | None = None,
) -> RetryingAnswerModel:
    return RetryingAnswerModel(
        inner,
        max_attempts=max_attempts,
        deadline_s=deadline_s,
        attempt_timeout_s=attempt_timeout_s,
        jitter=lambda: jitter,
        sleep=waits if waits is not None else Waits(),
    )


def ask(model: RetryingAnswerModel) -> ModelReply:
    return asyncio.run(model.answer(REQUEST))


def failure(model: RetryingAnswerModel) -> ProviderError:
    with pytest.raises(ProviderError) as caught:
        ask(model)
    return caught.value


# --- what is retried ---


def test_a_reply_on_the_first_attempt_is_returned_as_it_is() -> None:
    fake = FakeAnswerModel([REPLY])
    waits = Waits()

    assert ask(wrapped(fake, waits=waits)) is REPLY
    assert fake.calls == 1
    assert fake.requests == [REQUEST]
    assert waits.seen == []


def test_the_model_id_is_the_inner_models() -> None:
    assert wrapped(FakeAnswerModel([], model_id="inner-model")).model_id == "inner-model"


def test_an_unavailable_provider_is_asked_again_with_the_same_request() -> None:
    fake = FakeAnswerModel([ProviderUnavailableError(), ProviderUnavailableError(), REPLY])

    assert ask(wrapped(fake)) is REPLY
    assert fake.calls == 3
    assert fake.requests == [REQUEST] * 3


@pytest.mark.parametrize("attempts", [1, 2, 3, 5])
def test_it_gives_up_after_the_last_attempt_with_the_providers_error(attempts: int) -> None:
    last = ProviderUnavailableError()
    fake = FakeAnswerModel([ProviderUnavailableError()] * (attempts - 1) + [last])

    error = failure(wrapped(fake, max_attempts=attempts))

    assert error is last
    assert fake.calls == attempts


@pytest.mark.parametrize(
    "fault",
    [
        ProviderTimeoutError(),
        ProviderRejectedError(),
        ProviderReplyError(),
        ModelOutputError(usage=Usage(input_tokens=10, output_tokens=5)),
    ],
    ids=["timeout", "rejected", "unreadable-reply", "outside-schema"],
)
def test_every_other_failure_goes_up_after_one_attempt(fault: ProviderError) -> None:
    # A timeout may still be billed and running; the others would fail the same way again.
    fake = FakeAnswerModel([fault, REPLY])
    waits = Waits()

    error = failure(wrapped(fake, waits=waits))

    assert error is fault
    assert fake.calls == 1
    assert waits.seen == []


@pytest.mark.parametrize(
    "stop_reason", [StopReason.MAX_TOKENS, StopReason.REFUSAL], ids=["truncated", "refused"]
)
def test_a_reply_without_an_answer_is_not_retried(stop_reason: StopReason) -> None:
    reply = ModelReply(stop_reason=stop_reason, usage=Usage(10, 5), output=None)
    fake = FakeAnswerModel([reply, REPLY])

    assert ask(wrapped(fake)) is reply
    assert fake.calls == 1


# --- how long it waits ---


def test_the_waits_grow_by_doubling_up_to_the_cap() -> None:
    # jitter 1.0 takes the top of each range: 0.5, 1, 2, 4, then 4 again.
    fake = FakeAnswerModel([ProviderUnavailableError()] * 6 + [REPLY])
    waits = Waits()

    ask(wrapped(fake, max_attempts=7, waits=waits))

    assert waits.seen == [0.5, 1.0, 2.0, 4.0, 4.0, 4.0]
    assert (BACKOFF_BASE_S, BACKOFF_CAP_S) == (0.5, 4.0)


def test_a_late_attempt_still_waits_the_cap_and_never_overflows() -> None:
    model = wrapped(FakeAnswerModel([]))

    assert model._wait(2000, None) == BACKOFF_CAP_S


@pytest.mark.parametrize("jitter", [0.0, 0.25, 0.999])
def test_each_wait_is_a_random_share_of_its_range(jitter: float) -> None:
    fake = FakeAnswerModel([ProviderUnavailableError()] * 2 + [REPLY])
    waits = Waits()

    ask(wrapped(fake, jitter=jitter, waits=waits))

    assert waits.seen == [jitter * 0.5, jitter * 1.0]


def test_the_default_jitter_draws_a_new_wait_each_time() -> None:
    fake = FakeAnswerModel([ProviderUnavailableError()] * 30 + [REPLY])
    waits = Waits()
    model = RetryingAnswerModel(
        fake, max_attempts=31, deadline_s=600.0, attempt_timeout_s=30.0, sleep=waits
    )

    ask(model)

    later = waits.seen[3:]  # all in the capped range [0, 4)
    assert all(0 <= wait < BACKOFF_CAP_S for wait in later)
    assert len(set(later)) > 1


def test_a_wait_the_provider_asks_for_replaces_the_backoff() -> None:
    fake = FakeAnswerModel(
        [ProviderUnavailableError(retry_after=7.0), ProviderUnavailableError(), REPLY]
    )
    waits = Waits()

    assert ask(wrapped(fake, waits=waits)) is REPLY
    # The second failure named no wait, so its own backoff applies (attempt 2: up to 1 s).
    assert waits.seen == [7.0, 1.0]


def test_a_wait_the_provider_asks_for_is_really_slept() -> None:
    fake = FakeAnswerModel([ProviderUnavailableError(retry_after=0.2), REPLY])
    model = RetryingAnswerModel(fake, max_attempts=2, deadline_s=5.0, attempt_timeout_s=1.0)

    started = time.monotonic()
    assert ask(model) is REPLY

    assert 0.2 <= time.monotonic() - started < 0.2 + MARGIN_S


@pytest.mark.parametrize("retry_after", [10.0, 60.0, 1e300])
def test_a_wait_that_does_not_fit_the_deadline_ends_the_call_at_once(
    retry_after: float, caplog: pytest.LogCaptureFixture
) -> None:
    first = ProviderUnavailableError(retry_after=retry_after)
    fake = FakeAnswerModel([first, REPLY])
    waits = Waits()

    with caplog.at_level(logging.WARNING, logger="knowledge_api"):
        error = failure(wrapped(fake, deadline_s=10.0, attempt_timeout_s=5.0, waits=waits))

    # 503 now, rather than a sleep that ends in a 504.
    assert error is first
    assert fake.calls == 1
    assert waits.seen == []
    assert "do not fit" in caplog.text


def test_a_wait_that_fits_but_leaves_no_room_for_an_attempt_ends_the_call() -> None:
    # 10 s left: a 6 s wait fits, but a 6 s wait and a 5 s attempt do not. Starting the attempt
    # would let the deadline cut it: a 504 later, and maybe billed.
    first = ProviderUnavailableError(retry_after=6.0)
    fake = FakeAnswerModel([first, REPLY])
    waits = Waits()

    error = failure(wrapped(fake, deadline_s=10.0, attempt_timeout_s=5.0, waits=waits))

    assert error is first
    assert (fake.calls, waits.seen) == (1, [])


def test_a_wait_and_an_attempt_that_just_fit_are_retried() -> None:
    fake = FakeAnswerModel([ProviderUnavailableError(retry_after=4.9), REPLY])
    waits = Waits()

    assert ask(wrapped(fake, deadline_s=10.0, attempt_timeout_s=5.0, waits=waits)) is REPLY
    assert waits.seen == [4.9]


class FailsLate:
    """Takes `seconds`, then is unavailable with a short `retry_after`."""

    model_id = "fake-fails-late"

    def __init__(self, seconds: float, retry_after: float) -> None:
        self.seconds = seconds
        self.retry_after = retry_after
        self.calls = 0

    async def answer(self, request: AnswerRequest) -> ModelReply:
        self.calls += 1
        await asyncio.sleep(self.seconds)
        raise ProviderUnavailableError(retry_after=self.retry_after)


def test_the_time_already_spent_counts_against_the_next_attempt() -> None:
    # Deadline 0.5 s, attempt limit 0.2 s. The first attempt fails after 0.35 s: a 0.01 s wait
    # and a 0.2 s attempt no longer fit in the 0.15 s left, so the 503 comes at once.
    slow = FailsLate(seconds=0.35, retry_after=0.01)
    model = RetryingAnswerModel(slow, max_attempts=3, deadline_s=0.5, attempt_timeout_s=0.2)

    started = time.monotonic()
    error = failure(model)

    assert type(error) is ProviderUnavailableError
    assert slow.calls == 1
    assert time.monotonic() - started < 0.5


def test_a_wait_of_zero_is_honoured_as_zero() -> None:
    fake = FakeAnswerModel([ProviderUnavailableError(retry_after=0.0), REPLY])
    waits = Waits()

    assert ask(wrapped(fake, waits=waits)) is REPLY
    assert waits.seen == [0.0]


def test_a_backoff_that_does_not_fit_the_deadline_ends_the_call_too() -> None:
    # A real deadline of 0.3 s, and a first backoff of 0.5 s (jitter 1.0).
    first = ProviderUnavailableError()
    fake = FakeAnswerModel([first, REPLY])

    started = time.monotonic()
    error = failure(wrapped(fake, deadline_s=0.3, attempt_timeout_s=0.3))

    assert error is first
    assert fake.calls == 1
    assert time.monotonic() - started < MARGIN_S


# --- the deadline ---


def test_the_deadline_cuts_a_reply_that_never_finishes() -> None:
    slow = SlowModel(seconds=5.0)

    started = time.monotonic()
    error = failure(wrapped(slow, deadline_s=0.2, attempt_timeout_s=0.2))

    assert type(error) is ProviderTimeoutError
    assert error.__cause__ is None and error.__suppress_context__
    assert slow.calls == 1
    assert 0.2 <= time.monotonic() - started < 0.2 + MARGIN_S


def test_the_deadline_covers_the_waits_and_the_attempts_together() -> None:
    # Fails twice, then is slow: the real backoff waits (0.05 s, then 0.1 s) and the third
    # attempt share one deadline of 0.3 s. The fake overruns its own 0.1 s limit, which only
    # the deadline stops.
    slow = SlowModel(seconds=5.0, failures=2)
    model = RetryingAnswerModel(
        slow,
        max_attempts=3,
        deadline_s=0.3,
        attempt_timeout_s=0.1,
        backoff_base_s=0.05,
        jitter=lambda: 1.0,
    )

    started = time.monotonic()
    error = failure(model)

    assert type(error) is ProviderTimeoutError
    assert slow.calls == 3
    assert 0.3 <= time.monotonic() - started < 0.3 + MARGIN_S


class RaisesTimeoutError:
    """An inner model whose own dependency timed out (a database under a budget wrapper)."""

    model_id = "fake-inner-timeout"

    async def answer(self, request: AnswerRequest) -> ModelReply:
        raise TimeoutError


def test_a_timeout_from_inside_that_is_not_the_deadline_is_not_a_provider_timeout() -> None:
    # Not a 504 `provider_timeout`: the provider did not time out, something else did.
    with pytest.raises(TimeoutError) as caught:
        ask(wrapped(RaisesTimeoutError()))

    assert not isinstance(caught.value, ProviderError)


def test_cancelling_the_call_cancels_the_attempt_and_is_not_a_provider_error() -> None:
    slow = SlowModel(seconds=5.0)
    model = wrapped(slow)

    async def run() -> None:
        task = asyncio.create_task(model.answer(REQUEST))
        await asyncio.sleep(0.05)
        task.cancel()
        await task

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run())
    assert slow.calls == 1


# --- settings it is built with ---


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"max_attempts": 0}, "ASK_MAX_ATTEMPTS"),
        ({"max_attempts": -3}, "ASK_MAX_ATTEMPTS"),
        ({"deadline_s": 29.5}, "ASK_DEADLINE_S must be at least"),
        ({"deadline_s": 0.0}, "finite and positive"),
        ({"deadline_s": float("inf")}, "finite and positive"),
        ({"deadline_s": float("nan")}, "finite and positive"),
        ({"attempt_timeout_s": -1.0}, "finite and positive"),
        ({"backoff_base_s": 0.0}, "finite and positive"),
        ({"backoff_cap_s": float("inf")}, "finite and positive"),
    ],
)
def test_settings_that_cannot_work_are_refused_without_their_values(
    options: dict[str, float], message: str
) -> None:
    arguments: dict[str, float] = {
        "max_attempts": 3,
        "deadline_s": 60.0,
        "attempt_timeout_s": 30.0,
        **options,
    }

    with pytest.raises(ValueError, match=message) as caught:
        RetryingAnswerModel(FakeAnswerModel([]), **arguments)  # type: ignore[arg-type]

    for value in options.values():
        assert str(value) not in str(caught.value)


def test_a_deadline_equal_to_one_attempts_timeout_is_allowed() -> None:
    model = RetryingAnswerModel(
        FakeAnswerModel([REPLY]), max_attempts=1, deadline_s=30.0, attempt_timeout_s=30.0
    )

    assert ask(model) is REPLY


# --- what it logs ---


def test_the_log_holds_attempts_and_waits_never_text(caplog: pytest.LogCaptureFixture) -> None:
    fake = FakeAnswerModel([ProviderUnavailableError()] * 3)

    with caplog.at_level(logging.DEBUG):
        error = failure(wrapped(fake))

    messages = [r.getMessage() for r in caplog.records if r.name.startswith("knowledge_api")]
    assert messages == [
        "answer model unavailable (attempt 1 of 3); retrying in 0.50 s",
        "answer model unavailable (attempt 2 of 3); retrying in 1.00 s",
        "answer model unavailable after 3 attempts",
    ]
    printed = "".join(traceback.format_exception(error))
    for canary in (QUESTION_CANARY, DOCUMENT_CANARY):
        assert canary not in caplog.text
        assert canary not in printed
