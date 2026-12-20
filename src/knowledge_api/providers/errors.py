"""Typed provider failures, raised by adapters (and fakes) instead of SDK exceptions.

Adapters map SDK exceptions to these once, at the boundary, so services never string-match an
SDK error. Messages are fixed: provider error bodies can echo the prompt, so they are not copied.
How each maps to an HTTP response or an abstention is decided in the services (ADR 0005).

Adapters raise them with `from None`: `raise ProviderUnavailableError() from None`. Raised
inside an `except` block, an exception otherwise carries the SDK exception as its context (or as
its cause, with `from exc`), and any traceback in a log (`logger.exception`, the server's default
handler) prints that exception's text too, which can include the prompt or document text. Ruff's
B904 already rejects the bare form; `from exc` is the one to refuse in review.
"""

from knowledge_api.providers.protocols import Usage


class ProviderError(Exception):
    """Base class: the provider call did not produce a usable result."""

    message = "provider call failed"

    def __init__(self) -> None:
        super().__init__(self.message)


class ProviderTimeoutError(ProviderError):
    """The attempt ran past its deadline (→ 504 `provider_timeout`).

    Never retried: the provider may still be working on the first attempt, and billing it.
    """

    message = "provider call timed out"


class ProviderUnavailableError(ProviderError):
    """Worth another attempt: rate limited, overloaded, 5xx or no connection (→ 503).

    An adapter makes one attempt (`max_retries=0`); retrying is the job of the wrapper around it
    (phase 6), which decides from this type whether another attempt is worth it. `retry_after`
    is the wait in seconds the provider asked for, if it named one; the wrapper honours it only
    when it fits the request's deadline.

    `maybe_billed` says whether the provider may have charged for the attempt (budgets, ADR
    0005): False for a status it answered with (a 429 or a 5xx produced nothing), True when the
    connection failed or was lost, since the request may have reached the provider first.
    """

    message = "provider unavailable"

    def __init__(self, *, retry_after: float | None = None, maybe_billed: bool = False) -> None:
        super().__init__()
        if retry_after is not None and not 0 <= retry_after < float("inf"):
            raise ValueError("retry_after must be a finite number of seconds, at least 0")
        self.retry_after = retry_after
        self.maybe_billed = maybe_billed


class ProviderRejectedError(ProviderError):
    """The provider refused this request (400, 401, 403, 404, 413, 422, …): never retried (→ 502).

    The same request would be refused again, and most of these are this server's fault (a key,
    a model id, a request the API does not accept), so the caller gets `provider_error`, not
    "try again later".
    """

    message = "provider rejected the request"


class ProviderReplyError(ProviderError):
    """A 200 the adapter cannot read as a message: not JSON, fields missing, a value the pinned
    SDK does not know (→ 502, never retried).

    The reply may have been billed and its usage is unknown, so budgets charge its worst case
    (phase 6). Retrying could buy the same unreadable reply again.
    """

    message = "provider reply could not be read"


class ModelOutputError(ProviderError):
    """The model replied, but not in the answer schema (→ abstain `invalid_model_output`, phase 4).

    The reply was still billed, thinking included, so it carries the usage for the ledger (phase 6).
    """

    message = "model output did not match the answer schema"

    def __init__(self, *, usage: Usage) -> None:
        super().__init__()
        self.usage = usage
