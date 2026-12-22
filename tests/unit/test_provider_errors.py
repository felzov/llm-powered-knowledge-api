"""The provider error types: fixed messages, and a wait that is always a usable number."""

import math

import pytest

from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.protocols import Usage


@pytest.mark.parametrize(
    "error",
    [
        ProviderTimeoutError(),
        ProviderUnavailableError(),
        ProviderUnavailableError(retry_after=2.5),
        ProviderRejectedError(),
        ProviderReplyError(),
        ModelOutputError(usage=Usage(input_tokens=1, output_tokens=1)),
    ],
    ids=["timeout", "unavailable", "unavailable-wait", "rejected", "reply", "model-output"],
)
def test_every_provider_error_has_its_fixed_message_only(error: ProviderError) -> None:
    assert isinstance(error, ProviderError)
    assert error.args == (type(error).message,)
    assert str(error) == type(error).message


def test_the_four_failures_are_distinct_types() -> None:
    # The services and the retry wrapper choose by type: none may be a subclass of another.
    kinds = [
        ProviderTimeoutError,
        ProviderUnavailableError,
        ProviderRejectedError,
        ProviderReplyError,
    ]
    for kind in kinds:
        assert [other for other in kinds if issubclass(kind, other)] == [kind]


@pytest.mark.parametrize("seconds", [0.0, 0.25, 30.0])
def test_unavailable_carries_the_wait_it_was_given(seconds: float) -> None:
    assert ProviderUnavailableError(retry_after=seconds).retry_after == seconds
    assert ProviderUnavailableError().retry_after is None


@pytest.mark.parametrize("seconds", [-0.1, math.inf, math.nan])
def test_unavailable_refuses_a_wait_that_is_not_a_finite_non_negative_number(
    seconds: float,
) -> None:
    with pytest.raises(ValueError, match="retry_after"):
        ProviderUnavailableError(retry_after=seconds)


def test_an_unavailable_provider_is_not_billed_unless_the_adapter_says_it_may_have_been() -> None:
    # A status the provider answered with produced nothing; a lost connection may have been
    # billed (ADR 0005, budgets). The default is the status case.
    assert ProviderUnavailableError().maybe_billed is False
    assert ProviderUnavailableError(maybe_billed=True).maybe_billed is True
