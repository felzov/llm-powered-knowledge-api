"""Set a tenant's budget for this month: `make budget TENANT=acme LIMIT_USD=5 [RELEASE=1]`.

Sets the limit of the current budget period (the calendar month in UTC) in the database named by
DATABASE_URL, creating the period's row if needed; what the period has spent is kept. Each
month needs its own row: without one, the tenant's paid requests are refused with 429.
`--release` also sets what is reserved to 0, for reservations left by a process that died
between reserving and settling: run it only while the API is stopped.

The row is printed on standard output, in USD. Errors go to standard error as one line that
names the kind of failure, never its message or the values given.
"""

import argparse
import asyncio
import sys
from collections.abc import Callable, Sequence
from datetime import UTC, datetime

from sqlalchemy.exc import SQLAlchemyError

from knowledge_api.config import Settings
from knowledge_api.data.budgets import BudgetRow
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error
from knowledge_api.domain.cost import InvalidAmountError, format_usd, parse_usd
from knowledge_api.services.provisioning import InvalidNameError, UnknownTenantError, set_budget

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Set a tenant's budget for this month (UTC).")
    parser.add_argument("--tenant", required=True, help="tenant slug; the tenant must exist")
    parser.add_argument("--limit-usd", required=True, help="the month's limit in USD, e.g. 5.00")
    parser.add_argument(
        "--release",
        action="store_true",
        help="also set reserved to 0 (only while the API is stopped)",
    )
    return parser.parse_args(argv)


async def _set(
    settings: Settings, tenant: str, limit_micro_usd: int, release: bool, now: datetime
) -> BudgetRow:
    engine = make_engine(settings)
    try:
        row = await set_budget(
            engine, tenant=tenant, limit_micro_usd=limit_micro_usd, release=release, now=now
        )
    except BaseException:
        await engine.dispose()
        raise
    try:
        await engine.dispose()
    except Exception as error:
        # The limit is committed by now: a failure to close must not report it as unchanged.
        print(f"warning: closing the database failed ({describe_error(error)})", file=sys.stderr)
    return row


def describe(row: BudgetRow, tenant: str) -> str:
    return (
        f"tenant {tenant} | period {row.period_start:%Y-%m} (UTC) | "
        f"limit {format_usd(row.limit_micro_usd)} USD | "
        f"reserved {format_usd(row.reserved_micro_usd)} USD | "
        f"spent {format_usd(row.spent_micro_usd)} USD"
    )


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    clock: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> int:
    arguments = _arguments(argv)
    try:
        limit = parse_usd(arguments.limit_usd)
    except InvalidAmountError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    try:
        row = asyncio.run(
            _set(
                settings if settings is not None else Settings(),
                arguments.tenant,
                limit,
                arguments.release,
                clock(),
            )
        )
    except (InvalidNameError, UnknownTenantError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, SQLAlchemyError) as error:
        # Not "unchanged": a connection lost during COMMIT leaves it unknown whether the change
        # was stored. Setting the same limit again gives the same row, so a repeat is safe.
        print(
            f"error: database failure ({describe_error(error)}); the change may not have been "
            "stored, run the command again",
            file=sys.stderr,
        )
        return EXIT_FAILED
    print(describe(row, arguments.tenant), flush=True)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
