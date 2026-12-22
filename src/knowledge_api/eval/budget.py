"""What an eval run may spend on the answer model, and the guard that holds it (ADR 0004, rule 7).

A call's worst case is its input estimated from the exact prompt (characters ÷ 2, an assumption
recorded against the tokens the provider reports) plus `max_tokens` of output, at list price.
Before a run, the sum of the worst cases of every call it would make is checked against the
cap. During it, `BudgetedModel` checks each call right before it is made, from the request the
service actually built: a call whose worst case could pass the cap is not made. The worst case
is an estimate, not a bound: a call that costs more than it can take the total past the cap,
and then no later call is made.

What a call cost is what the provider reported. A call that failed without reporting usage (a
timeout, a dropped connection) may still have been billed, so it is charged its worst case: the
total can only reach the cap early, never pass it unnoticed.

The estimate and the price arithmetic are `domain/cost.py`'s, shared with the API's budgets:
costs are computed in whole micro-USD and only shown here in USD.
"""

from dataclasses import dataclass

from knowledge_api.domain import cost as domain_cost
from knowledge_api.domain.cost import CHARS_PER_TOKEN as CHARS_PER_TOKEN
from knowledge_api.domain.cost import MICRO_USD_PER_USD, TokenPrices
from knowledge_api.providers.errors import ModelOutputError
from knowledge_api.providers.protocols import AnswerModel, AnswerRequest, ModelReply, Usage


@dataclass(frozen=True, slots=True)
class Prices:
    """USD per million tokens, as recorded in a run record. Whole numbers (`domain/cost.py`)."""

    input_per_mtok: float
    output_per_mtok: float

    def __post_init__(self) -> None:
        if self.input_per_mtok < 0 or self.output_per_mtok < 0:
            raise ValueError("prices cannot be negative")
        self.per_token()

    def per_token(self) -> TokenPrices:
        return TokenPrices.from_usd_per_mtok(self.input_per_mtok, self.output_per_mtok)

    def cost(self, usage: Usage) -> float:
        micro_usd = self.per_token().cost(usage.input_tokens, usage.output_tokens)
        return micro_usd / MICRO_USD_PER_USD


def estimated_input_tokens(request: AnswerRequest) -> int:
    """The request's input tokens, estimated from the prompt the adapter would send."""
    return domain_cost.estimated_input_tokens(
        request.question, [(source.id, source.text) for source in request.sources]
    )


def worst_case_cost(request: AnswerRequest, prices: Prices, max_tokens: int) -> float:
    """The most one call with `request` is assumed to cost: the estimated input, full output."""
    return prices.cost(Usage(estimated_input_tokens(request), max_tokens))


class BudgetExceededError(Exception):
    """The next call could pass the cap, so it was not made. Carries no text."""

    def __init__(self) -> None:
        super().__init__("the next model call could pass EVAL_MAX_COST; it was not made")


@dataclass(frozen=True, slots=True)
class Charge:
    """One call: its worst case before, and what it was charged after."""

    estimate: float
    cost: float
    # None when the call failed without reporting usage; it was then charged `estimate`.
    usage: Usage | None


class Budget:
    """A cap in USD, what has been charged against it, and the price of a call."""

    def __init__(self, cap: float, prices: Prices, max_tokens: int) -> None:
        if cap < 0:
            raise ValueError("the cap cannot be negative")
        if max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        self.cap = cap
        self.prices = prices
        self.max_tokens = max_tokens
        self.charges: list[Charge] = []

    @property
    def spent(self) -> float:
        return sum(charge.cost for charge in self.charges)

    def worst_case(self, request: AnswerRequest) -> float:
        return worst_case_cost(request, self.prices, self.max_tokens)

    def allows(self, estimate: float) -> bool:
        """Whether a call of worst case `estimate` keeps the total within the cap."""
        return self.spent + estimate <= self.cap

    def charge(self, estimate: float, usage: Usage | None) -> None:
        cost = estimate if usage is None else self.prices.cost(usage)
        self.charges.append(Charge(estimate=estimate, cost=cost, usage=usage))


class BudgetedModel:
    """An `AnswerModel` that refuses a call the budget does not allow, and charges every call."""

    def __init__(self, model: AnswerModel, budget: Budget) -> None:
        self._model = model
        self._budget = budget

    @property
    def model_id(self) -> str:
        return self._model.model_id

    async def answer(self, request: AnswerRequest) -> ModelReply:
        estimate = self._budget.worst_case(request)
        if not self._budget.allows(estimate):
            raise BudgetExceededError
        try:
            reply = await self._model.answer(request)
        except ModelOutputError as error:
            # Replied outside the schema: billed, and the usage is known.
            self._budget.charge(estimate, error.usage)
            raise
        except BaseException:
            # No usage came back (timeout, connection, cancellation): assume the worst case.
            self._budget.charge(estimate, None)
            raise
        self._budget.charge(estimate, reply.usage)
        return reply
