"""Typed provider failures, raised by adapters (and fakes) instead of SDK exceptions.

Adapters map SDK exceptions to these once, at the boundary, so services never string-match an
SDK error. Messages are fixed: provider error bodies can echo the prompt, so they are not copied.
How each maps to an HTTP response or an abstention is decided in the services (phases 4 and 6).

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
    """The attempt ran past its deadline (→ 504 `provider_timeout`, phase 6)."""

    message = "provider call timed out"


class ProviderUnavailableError(ProviderError):
    """Rate limited, 5xx or no connection on this attempt (→ 503 `provider_unavailable`).

    An adapter makes one attempt (`max_retries=0`); retrying is the job of the wrapper around it
    (phase 6), which decides from this type whether another attempt is worth it.
    """

    message = "provider unavailable"


class ModelOutputError(ProviderError):
    """The model replied, but not in the answer schema (→ abstain `invalid_model_output`, phase 4).

    The reply was still billed, thinking included, so it carries the usage for the ledger (phase 6).
    """

    message = "model output did not match the answer schema"

    def __init__(self, *, usage: Usage) -> None:
        super().__init__()
        self.usage = usage
