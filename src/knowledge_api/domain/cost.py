"""What a model call costs, in whole micro-USD, and what one is assumed to cost at most (ADR 0005).

Money is an integer number of micro-USD (1 USD = 1,000,000) everywhere it is stored or compared:
a sum of floats drifts, and a budget that is checked by adding amounts in the database has to
add exactly what the code added. A list price in USD per million tokens is the same number as
micro-USD per token, so a whole-dollar price per million tokens makes every cost a whole number.

The worst case of a call is its input, estimated from the exact prompt at `CHARS_PER_TOKEN`
characters a token, plus all of `max_tokens` as output, at list price. It is an estimate, not a
bound: a reply can cost more than it, and what was reported is what is charged.

A budget period is a calendar month in UTC, named by its first day.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from decimal import Context, Decimal, Inexact, InvalidOperation
from typing import Final
from uuid import UUID

from knowledge_api.domain.prompt import build_prompt

MICRO_USD_PER_USD: Final = 1_000_000
# An assumption (ADR 0004, rule 7): English prose runs nearer 4 characters per token, so 2 leaves
# room for the answer schema and the request framing, which the prompt text does not include.
CHARS_PER_TOKEN: Final = 2
# PostgreSQL's `bigint`, the type of every amount column: a larger amount could not be stored.
MAX_MICRO_USD: Final = 2**63 - 1

# Kinds of paid call a ledger row can record. Only answer calls are budgeted (ADR 0005, rule 5);
# the column leaves room for a paid embedder. Migration 0004 checks the column against the
# same list.
ANSWER: Final = "answer"
USAGE_KINDS: Final = frozenset({ANSWER})


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


@dataclass(frozen=True, slots=True)
class TokenPrices:
    """Micro-USD per token: the same numbers as the list price in USD per million tokens."""

    input_micro_usd: int
    output_micro_usd: int

    def __post_init__(self) -> None:
        if not (_is_count(self.input_micro_usd) and _is_count(self.output_micro_usd)):
            raise ValueError("prices must be whole, non-negative numbers of micro-USD")

    @classmethod
    def from_usd_per_mtok(cls, input_per_mtok: float, output_per_mtok: float) -> "TokenPrices":
        """From list prices in USD per million tokens, which must be whole numbers."""
        prices = (input_per_mtok, output_per_mtok)
        if not all(math.isfinite(price) and float(price).is_integer() for price in prices):
            raise ValueError("a list price must be a whole number of USD per million tokens")
        return cls(int(input_per_mtok), int(output_per_mtok))

    def cost(self, input_tokens: int, output_tokens: int) -> int:
        """Micro-USD for these token counts: exact, never rounded."""
        if not (_is_count(input_tokens) and _is_count(output_tokens)):
            raise ValueError("token counts must be whole and non-negative")
        return input_tokens * self.input_micro_usd + output_tokens * self.output_micro_usd


def estimated_input_tokens(question: str, sources: Sequence[tuple[str, str]]) -> int:
    """The input tokens of the prompt `domain/prompt.py` builds for these (id, text) sources."""
    prompt = build_prompt(question, sources)
    return math.ceil((len(prompt.system) + len(prompt.user)) / CHARS_PER_TOKEN)


def worst_case_micro_usd(
    prices: TokenPrices, question: str, sources: Sequence[tuple[str, str]], max_tokens: int
) -> int:
    """The most one call is assumed to cost: the estimated input and all of `max_tokens`."""
    if not _is_count(max_tokens) or max_tokens < 1:
        raise ValueError("max_tokens must be at least 1")
    return prices.cost(estimated_input_tokens(question, sources), max_tokens)


def period_start(now: datetime) -> date:
    """The budget period `now` falls in: the first day of its calendar month in UTC."""
    if now.tzinfo is None or now.utcoffset() is None:
        # A naive time would be read in the server's local zone, and a month can then start a
        # few hours early or late depending on where the code runs.
        raise ValueError("the time must carry its time zone")
    return now.astimezone(UTC).date().replace(day=1)


class InvalidAmountError(ValueError):
    """An amount of USD that cannot be a budget. The message never quotes it."""


# The arithmetic of `parse_usd`, done so that any rounding raises instead of happening: the
# default context keeps 28 digits and rounds silently past them.
_EXACT: Final = Context(prec=40, traps=[Inexact, InvalidOperation])
_ONE_MICRO_USD: Final = Decimal(1).scaleb(-6)
_MAX_USD: Final = Decimal(MAX_MICRO_USD).scaleb(-6)


def parse_usd(value: str) -> int:
    """`"12.5"` → 12_500_000 micro-USD. Plain decimal, not negative, at most 6 decimal places.

    Refused rather than rounded: a limit an operator typed with more precision than is stored
    would otherwise silently become another limit. The size is checked before any arithmetic,
    by an exact comparison, so a huge exponent (`1e1000000`) is refused, not an overflow.
    """
    try:
        amount = Decimal(value.strip())
    except InvalidOperation:
        raise InvalidAmountError("the amount must be a number of USD, such as 5 or 12.50") from None
    if not amount.is_finite() or amount < 0:
        raise InvalidAmountError("the amount must be a finite number of USD, not negative")
    if amount > _MAX_USD:
        raise InvalidAmountError("the amount is too large to store")
    try:
        # At most 13 + 6 digits from here on, well within the context's 40.
        whole = amount.quantize(_ONE_MICRO_USD, context=_EXACT)
    except Inexact:
        raise InvalidAmountError("the amount can have at most 6 decimal places") from None
    return int(whole.scaleb(6, context=_EXACT))


def format_usd(micro_usd: int) -> str:
    """12_500_000 → `"12.500000"`: exact, for operators; never through a float."""
    sign = "-" if micro_usd < 0 else ""
    whole, fraction = divmod(abs(micro_usd), MICRO_USD_PER_USD)
    return f"{sign}{whole}.{fraction:06d}"


@dataclass(frozen=True, slots=True)
class Reservation:
    """An amount held against a tenant's budget for one period, until the call is settled."""

    tenant_id: UUID
    period_start: date
    amount_micro_usd: int

    def __post_init__(self) -> None:
        if not _is_count(self.amount_micro_usd):
            raise ValueError("a reservation is a whole, non-negative number of micro-USD")
        if self.amount_micro_usd > MAX_MICRO_USD:
            # More than a `bigint` could store: only a bug produces it (estimates are cents).
            raise ValueError("a reservation cannot be more than the largest storable amount")
        if self.period_start.day != 1:
            raise ValueError("a period starts on the first day of a month")


@dataclass(frozen=True, slots=True)
class UsageEntry:
    """One row of `usage_ledger`: one attempt of one paid call. Ids, counts and names only.

    The tokens are what the provider reported, or None when no usage came back (a timeout, an
    unreadable reply, a refused request); the cost is what was charged to the budget for it.
    """

    tenant_id: UUID
    principal_id: UUID
    period_start: date
    kind: str
    model_id: str
    input_tokens: int | None
    output_tokens: int | None
    cost_micro_usd: int

    def __post_init__(self) -> None:
        # The same rules the table enforces, checked before a connection is used.
        if self.kind not in USAGE_KINDS:
            raise ValueError("unknown usage kind")
        if not self.model_id:
            raise ValueError("a model id cannot be empty")
        if self.period_start.day != 1:
            raise ValueError("a period starts on the first day of a month")
        if (self.input_tokens is None) != (self.output_tokens is None):
            raise ValueError("token counts go together")
        if self.input_tokens is not None and not (
            _is_count(self.input_tokens) and _is_count(self.output_tokens)
        ):
            raise ValueError("token counts must be whole and non-negative")
        if not _is_count(self.cost_micro_usd):
            raise ValueError("a cost is a whole, non-negative number of micro-USD")
