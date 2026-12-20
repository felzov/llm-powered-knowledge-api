"""Bounded retries around any `AnswerModel` (ADR 0005, rule 2).

Only `ProviderUnavailableError` is retried: a rate limit, an overload, a 5xx or a lost
connection may pass, and nothing was produced. Everything else goes up at once:

- a timeout (`ProviderTimeoutError`): the attempt may still be running at the provider, and
  billed; a second one could pay twice for the slowest questions;
- a refused request or an unreadable reply (`ProviderRejectedError`, `ProviderReplyError`): the
  same request would fail the same way;
- a reply outside the schema (`ModelOutputError`) and every normal reply: the model answered.

The whole call, attempts and waits together, runs inside one deadline. Past it the call is
`ProviderTimeoutError` (504), whatever the attempt in flight was doing. Between attempts the
wait is full jitter: a random time between 0 and `base · 2^(n-1)`, at most `cap`, so callers
that failed together do not come back together. A wait the provider asked for (`retry_after`)
replaces it.

Another attempt starts only if the wait and one whole attempt (`attempt_timeout_s`, the inner
model's own limit) both fit in the time left. Otherwise the call ends at once with the
provider's error (503): an attempt started with less time would be cut by the deadline, end
in a 504 later, and may still be billed. With the deadline at least one attempt long, the
first attempt always has its full time, so the deadline cuts an attempt only when the inner
model overruns its own limit.

The wrapper adds no text to anything: it logs attempt numbers and waits. The clock is the event
loop's (the deadline's own); the random source and the sleep can be replaced, for tests.
"""

import asyncio
import logging
import math
import random
from collections.abc import Awaitable, Callable
from typing import Final

from knowledge_api.providers.errors import ProviderTimeoutError, ProviderUnavailableError
from knowledge_api.providers.protocols import AnswerModel, AnswerRequest, ModelReply

logger = logging.getLogger(__name__)

# Assumptions, not measurements: the first retry within half a second, none later than 4 s.
BACKOFF_BASE_S: Final = 0.5
BACKOFF_CAP_S: Final = 4.0


def check_limits(
    *,
    max_attempts: int,
    deadline_s: float,
    attempt_timeout_s: float,
    backoff_base_s: float = BACKOFF_BASE_S,
    backoff_cap_s: float = BACKOFF_CAP_S,
) -> None:
    """Refuse limits the wrapper cannot honour; the app checks them once at startup.

    `attempt_timeout_s` is the inner model's own deadline for one attempt. A whole-call deadline
    shorter than it would cut every slow first attempt short of its own limit. The messages name
    the settings, never their values.
    """
    if max_attempts < 1:
        raise ValueError("ASK_MAX_ATTEMPTS must be at least 1")
    for value in (deadline_s, attempt_timeout_s, backoff_base_s, backoff_cap_s):
        if not (math.isfinite(value) and value > 0):
            raise ValueError("deadlines and backoff times must be finite and positive")
    if deadline_s < attempt_timeout_s:
        raise ValueError("ASK_DEADLINE_S must be at least the model's per-attempt timeout")


class RetryingAnswerModel:
    """`AnswerModel` that retries the inner model's retryable failures within one deadline."""

    def __init__(
        self,
        inner: AnswerModel,
        *,
        max_attempts: int,
        deadline_s: float,
        attempt_timeout_s: float,
        backoff_base_s: float = BACKOFF_BASE_S,
        backoff_cap_s: float = BACKOFF_CAP_S,
        jitter: Callable[[], float] = random.random,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        check_limits(
            max_attempts=max_attempts,
            deadline_s=deadline_s,
            attempt_timeout_s=attempt_timeout_s,
            backoff_base_s=backoff_base_s,
            backoff_cap_s=backoff_cap_s,
        )
        self._inner = inner
        self._max_attempts = max_attempts
        self._deadline_s = deadline_s
        self._attempt_s = attempt_timeout_s
        self._base_s = backoff_base_s
        self._cap_s = backoff_cap_s
        self._jitter = jitter
        self._sleep = sleep

    @property
    def model_id(self) -> str:
        return self._inner.model_id

    async def answer(self, request: AnswerRequest) -> ModelReply:
        loop = asyncio.get_running_loop()
        deadline = asyncio.timeout(self._deadline_s)
        try:
            async with deadline:
                attempt = 1
                while True:
                    try:
                        return await self._inner.answer(request)
                    except ProviderUnavailableError as error:
                        if attempt >= self._max_attempts:
                            logger.warning(
                                "answer model unavailable after %d attempts", self._max_attempts
                            )
                            raise
                        wait = self._wait(attempt, error.retry_after)
                        ends_at = deadline.when()
                        assert ends_at is not None  # set when the deadline was created
                        left = ends_at - loop.time()
                        if wait + self._attempt_s > left:
                            # The next attempt would be cut short: a 504 later, maybe billed.
                            # The provider's own answer is the truer one.
                            logger.warning(
                                "answer model unavailable (attempt %d); a wait of %.3g s and "
                                "an attempt of %.3g s do not fit the %.3g s left, giving up",
                                attempt,
                                wait,
                                self._attempt_s,
                                left,
                            )
                            raise
                        logger.warning(
                            "answer model unavailable (attempt %d of %d); retrying in %.2f s",
                            attempt,
                            self._max_attempts,
                            wait,
                        )
                    await self._sleep(wait)
                    attempt += 1
        except TimeoutError:
            # Only this deadline is a provider timeout. Any other `TimeoutError` from inside
            # (the database under a budget wrapper, say) goes up as it is, not as a 504.
            if not deadline.expired():
                raise
            logger.warning("answer model call ran past its deadline (%.1f s)", self._deadline_s)
            raise ProviderTimeoutError() from None

    def _wait(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return retry_after
        # The exponent is bounded: 2.0 ** 1024 overflows, and the cap is reached long before.
        doubled = self._base_s * 2.0 ** min(attempt - 1, 60)
        return self._jitter() * min(self._cap_s, doubled)
