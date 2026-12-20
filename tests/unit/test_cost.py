"""Cost in whole micro-USD, the worst-case estimate, budget periods and parsed amounts."""

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

import pytest

from knowledge_api.domain.cost import (
    CHARS_PER_TOKEN,
    MAX_MICRO_USD,
    InvalidAmountError,
    Reservation,
    TokenPrices,
    UsageEntry,
    estimated_input_tokens,
    format_usd,
    parse_usd,
    period_start,
    worst_case_micro_usd,
)
from knowledge_api.eval.budget import Prices, worst_case_cost
from knowledge_api.providers import anthropic_model
from knowledge_api.providers.protocols import AnswerRequest, SourceChunk

PRICES = TokenPrices(input_micro_usd=4, output_micro_usd=20)
SOURCES = [("S1", "Run it twice.")]
CANARY = "CANARY-amount-7d3e"


def test_a_list_price_per_million_tokens_is_the_same_number_of_micro_usd_per_token() -> None:
    assert TokenPrices.from_usd_per_mtok(4.0, 20.0) == PRICES
    # The model's own list prices are whole numbers, so every cost is exact.
    assert (
        TokenPrices.from_usd_per_mtok(
            anthropic_model.PRICE_IN_PER_MTOK, anthropic_model.PRICE_OUT_PER_MTOK
        )
        == PRICES
    )


def test_cost_is_exact_integer_arithmetic() -> None:
    assert PRICES.cost(1000, 100) == 6000
    assert PRICES.cost(1_000_000, 0) == 4_000_000
    # Where float USD drifts (0.1 + 0.2), whole micro-USD adds up exactly.
    assert sum(PRICES.cost(25_000, 0) for _ in range(3)) == 300_000
    assert isinstance(PRICES.cost(1, 1), int)


@pytest.mark.parametrize("prices", [(4.5, 20.0), (4.0, float("inf")), (float("nan"), 1.0)])
def test_a_list_price_that_is_not_a_whole_number_is_refused(prices: tuple[float, float]) -> None:
    with pytest.raises(ValueError, match="whole number"):
        TokenPrices.from_usd_per_mtok(*prices)


@pytest.mark.parametrize("values", [(-1, 20), (4, -1), (True, 20), (4.0, 20)])
def test_prices_must_be_whole_non_negative_numbers(values: tuple[Any, Any]) -> None:
    with pytest.raises(ValueError, match="whole"):
        TokenPrices(*values)


@pytest.mark.parametrize("counts", [(-1, 0), (0, -1), (1.5, 0), (False, 0)])
def test_token_counts_must_be_whole_and_non_negative(counts: tuple[Any, Any]) -> None:
    with pytest.raises(ValueError, match="token counts"):
        PRICES.cost(*counts)


def test_the_input_estimate_counts_the_prompt_at_two_characters_a_token() -> None:
    longer = [("S1", "Run it twice." + "x" * 200)]

    assert CHARS_PER_TOKEN == 2
    assert estimated_input_tokens("How?", longer) - estimated_input_tokens("How?", SOURCES) == 100
    # The system prompt is in it: even a tiny request estimates hundreds of tokens.
    assert estimated_input_tokens("How?", SOURCES) > 500


def test_the_worst_case_is_the_input_estimate_and_all_of_max_tokens() -> None:
    estimate = estimated_input_tokens("How?", SOURCES)

    assert worst_case_micro_usd(PRICES, "How?", SOURCES, 2000) == estimate * 4 + 2000 * 20


@pytest.mark.parametrize("max_tokens", [0, -5, True])
def test_the_worst_case_needs_a_positive_token_cap(max_tokens: Any) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        worst_case_micro_usd(PRICES, "How?", SOURCES, max_tokens)


def test_the_eval_guard_uses_the_same_estimate_shown_in_usd() -> None:
    # One formula for the API's budgets and the eval's cap (P6 design: shared with eval).
    request = AnswerRequest(question="How?", sources=(SourceChunk(id="S1", text="Run it twice."),))
    micro = worst_case_micro_usd(PRICES, "How?", SOURCES, 2000)

    assert worst_case_cost(request, Prices(4.0, 20.0), 2000) == micro / 1_000_000


def test_the_eval_guard_refuses_a_price_it_cannot_charge_exactly() -> None:
    with pytest.raises(ValueError, match="whole number"):
        Prices(input_per_mtok=0.8, output_per_mtok=4.0)


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 12, 20, 15, 30, tzinfo=UTC), date(2026, 12, 1)),
        (datetime(2026, 12, 1, 0, 0, tzinfo=UTC), date(2026, 12, 1)),
        (datetime(2026, 11, 30, 23, 59, 59, tzinfo=UTC), date(2026, 11, 1)),
        # Already December in UTC, still November where the clock is.
        (datetime(2026, 11, 30, 20, 0, tzinfo=timezone(timedelta(hours=-5))), date(2026, 12, 1)),
        # Still December in UTC, already January where the clock is.
        (datetime(2027, 1, 1, 2, 0, tzinfo=timezone(timedelta(hours=3))), date(2026, 12, 1)),
    ],
)
def test_a_period_is_the_calendar_month_in_utc(now: datetime, expected: date) -> None:
    assert period_start(now) == expected


def test_a_time_without_a_zone_is_refused() -> None:
    with pytest.raises(ValueError, match="time zone"):
        period_start(datetime(2026, 12, 20, 12, 0))


@pytest.mark.parametrize(
    ("text", "micro"),
    [
        ("5", 5_000_000),
        ("12.50", 12_500_000),
        (" 0.000001 ", 1),
        ("0", 0),
        ("1e2", 100_000_000),
        ("9223372036854.775807", MAX_MICRO_USD),
    ],
)
def test_an_amount_in_usd_becomes_whole_micro_usd(text: str, micro: int) -> None:
    assert parse_usd(text) == micro


@pytest.mark.parametrize(
    "text",
    [
        "",
        "five",
        "-1",
        "0.0000001",
        "inf",
        "NaN",
        "9223372036854.775808",
        # Past the default context's 28 digits: once rounded to a whole number, not refused.
        "1000000000000.0000000000000001",
        "1.0000000000000000000000000001",
        # A huge exponent: once a `decimal.Overflow`, which is not a ValueError.
        "1e1000000",
        "1E+999999999",
        "1,5",
        CANARY,
    ],
)
def test_an_amount_that_cannot_be_a_limit_is_refused_without_quoting_it(text: str) -> None:
    with pytest.raises(InvalidAmountError) as raised:
        parse_usd(text)

    assert CANARY not in str(raised.value)
    assert text.strip() == "" or text not in str(raised.value)


@pytest.mark.parametrize(
    ("micro", "text"),
    [(0, "0.000000"), (1, "0.000001"), (12_500_000, "12.500000"), (-3, "-0.000003")],
)
def test_an_amount_is_shown_exactly(micro: int, text: str) -> None:
    assert format_usd(micro) == text


def test_a_reservation_is_whole_micro_usd_for_a_month() -> None:
    reservation = Reservation(uuid4(), date(2026, 12, 1), 10)

    with pytest.raises(ValueError, match="first day"):
        replace(reservation, period_start=date(2026, 12, 2))
    with pytest.raises(ValueError, match="whole"):
        replace(reservation, amount_micro_usd=-1)
    # Decided 2026-12-20 (P6 S4, B): never more than a `bigint` holds; only a bug produces it.
    assert replace(reservation, amount_micro_usd=MAX_MICRO_USD).amount_micro_usd == MAX_MICRO_USD
    with pytest.raises(ValueError, match="largest storable"):
        replace(reservation, amount_micro_usd=MAX_MICRO_USD + 1)


def usage(**changes: Any) -> UsageEntry:
    entry = UsageEntry(
        tenant_id=uuid4(),
        principal_id=uuid4(),
        period_start=date(2026, 12, 1),
        kind="answer",
        model_id="fake-answer-model-v1",
        input_tokens=1000,
        output_tokens=100,
        cost_micro_usd=6000,
    )
    return replace(entry, **changes)


def test_a_usage_entry_without_reported_tokens_is_allowed() -> None:
    # A timeout: no usage came back, the worst case was charged.
    assert usage(input_tokens=None, output_tokens=None).cost_micro_usd == 6000


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"kind": "embedding"}, "kind"),
        ({"model_id": ""}, "model id"),
        ({"period_start": date(2026, 12, 2)}, "first day"),
        ({"input_tokens": None}, "go together"),
        ({"output_tokens": -1}, "whole and non-negative"),
        ({"cost_micro_usd": -1}, "cost"),
        ({"cost_micro_usd": 1.5}, "cost"),
    ],
)
def test_a_usage_entry_that_cannot_happen_is_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        usage(**changes)
