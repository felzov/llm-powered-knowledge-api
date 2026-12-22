"""The eval's cost guard (ADR 0004, rule 7): exact prices, and no call that could pass the cap."""

import asyncio

import pytest

from knowledge_api.eval.budget import (
    CHARS_PER_TOKEN,
    Budget,
    BudgetedModel,
    BudgetExceededError,
    Prices,
    estimated_input_tokens,
    worst_case_cost,
)
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import (
    AnswerRequest,
    ModelOutput,
    ModelReply,
    SourceChunk,
    StopReason,
    Usage,
)

PRICES = Prices(input_per_mtok=4.0, output_per_mtok=20.0)
REQUEST = AnswerRequest(
    question="How is it set up?", sources=(SourceChunk(id="S1", text="Run it twice."),)
)


def reply(input_tokens: int = 1000, output_tokens: int = 100) -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens),
        output=ModelOutput(status="insufficient_evidence", answer="", citations=()),
    )


def test_cost_is_tokens_at_list_price() -> None:
    assert PRICES.cost(Usage(1_000_000, 0)) == 4.0
    assert PRICES.cost(Usage(0, 1_000_000)) == 20.0
    assert PRICES.cost(Usage(1000, 100)) == pytest.approx(0.006)


def test_the_input_estimate_counts_the_prompt_at_two_characters_a_token() -> None:
    longer = AnswerRequest(
        question=REQUEST.question,
        sources=(SourceChunk(id="S1", text="Run it twice." + "x" * 200),),
    )

    assert CHARS_PER_TOKEN == 2
    assert estimated_input_tokens(longer) - estimated_input_tokens(REQUEST) == 100
    # The system prompt is in it: even a tiny request estimates hundreds of tokens.
    assert estimated_input_tokens(REQUEST) > 500


def test_the_worst_case_is_the_input_estimate_and_all_of_max_tokens() -> None:
    expected = PRICES.cost(Usage(estimated_input_tokens(REQUEST), 2000))

    assert worst_case_cost(REQUEST, PRICES, 2000) == expected


def ask(model: BudgetedModel) -> ModelReply:
    return asyncio.run(model.answer(REQUEST))


def test_a_call_within_the_cap_is_made_and_charged_what_was_reported() -> None:
    budget = Budget(cap=1.0, prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([reply(1000, 100)])

    ask(BudgetedModel(fake, budget))

    assert fake.calls == 1
    (charge,) = budget.charges
    assert charge.cost == pytest.approx(0.006)
    assert charge.estimate == budget.worst_case(REQUEST)
    assert charge.usage == Usage(1000, 100)
    assert budget.spent == pytest.approx(0.006)


def test_a_call_whose_worst_case_would_pass_the_cap_is_not_made() -> None:
    budget = Budget(cap=0.0, prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([reply()])

    with pytest.raises(BudgetExceededError):
        ask(BudgetedModel(fake, budget))

    assert fake.calls == 0
    assert budget.charges == []


def test_a_worst_case_exactly_at_the_cap_is_allowed() -> None:
    probe = Budget(cap=0.0, prices=PRICES, max_tokens=100)
    budget = Budget(cap=probe.worst_case(REQUEST), prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([reply()])

    ask(BudgetedModel(fake, budget))

    assert fake.calls == 1


def test_a_call_that_cost_more_than_its_worst_case_stops_the_next_one() -> None:
    # The estimate is an assumption; what was reported is charged, and the guard uses it.
    budget = Budget(cap=1.0, prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([reply(input_tokens=249_500, output_tokens=0), reply()])
    model = BudgetedModel(fake, budget)

    ask(model)
    assert budget.spent == pytest.approx(0.998)
    with pytest.raises(BudgetExceededError):
        ask(model)

    assert fake.calls == 1


def test_a_reply_outside_the_schema_is_charged_its_reported_usage() -> None:
    budget = Budget(cap=1.0, prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([ModelOutputError(usage=Usage(1000, 100))])

    with pytest.raises(ModelOutputError):
        ask(BudgetedModel(fake, budget))

    assert budget.spent == pytest.approx(0.006)


@pytest.mark.parametrize(
    "error",
    [
        ProviderTimeoutError(),
        ProviderUnavailableError(),
        ProviderRejectedError(),
        ProviderReplyError(),
    ],
)
def test_a_failed_call_without_usage_is_charged_its_worst_case(error: Exception) -> None:
    budget = Budget(cap=1.0, prices=PRICES, max_tokens=100)
    fake = FakeAnswerModel([error])  # type: ignore[list-item]

    with pytest.raises(type(error)):
        ask(BudgetedModel(fake, budget))

    (charge,) = budget.charges
    assert charge.usage is None
    assert charge.cost == charge.estimate == budget.worst_case(REQUEST)


def test_the_wrapped_model_keeps_its_id() -> None:
    fake = FakeAnswerModel([], model_id="some-model")

    assert BudgetedModel(fake, Budget(1.0, PRICES, 100)).model_id == "some-model"


@pytest.mark.parametrize(
    ("cap", "max_tokens"), [(-0.01, 100), (1.0, 0)], ids=["negative-cap", "no-output"]
)
def test_an_impossible_budget_is_refused(cap: float, max_tokens: int) -> None:
    with pytest.raises(ValueError):
        Budget(cap=cap, prices=PRICES, max_tokens=max_tokens)


def test_a_negative_price_is_refused() -> None:
    with pytest.raises(ValueError):
        Prices(input_per_mtok=-1.0, output_per_mtok=20.0)
