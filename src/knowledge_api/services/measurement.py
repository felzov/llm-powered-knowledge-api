"""What `make measure` needs from the eval database besides the app: keys, budgets, the bill.

The measured requests go through the served app, so each eval caller needs an API key. The keys
are temporary: issued for the principals `make eval-load` made, without touching their groups
(`provisioning.issue_key` would add `all`), and deleted at the end. A process killed in between
leaves rows whose keys nobody has: the plaintext is only ever in that process's memory.

For a paid run the cap is shared out between the tenants as this month's budgets, so the guard is
the one every paid call passes (`services/budget.py`). What a tenant had spent or reserved before
is kept and added on top: the share is what this run may add.
"""

from collections.abc import AsyncIterator, Callable, Collection, Hashable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import date
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.data.api_keys import delete_key, insert_key
from knowledge_api.data.budgets import select_budget, upsert_limit
from knowledge_api.data.usage_ledger import select_usage_total
from knowledge_api.domain.api_keys import generate_key
from knowledge_api.domain.principal import Principal


@dataclass(frozen=True, slots=True)
class Account:
    """Paid use in one period: what the budget rows say, and what the ledger adds up to."""

    reserved_micro_usd: int = 0
    spent_micro_usd: int = 0
    attempts: int = 0
    ledger_micro_usd: int = 0


@asynccontextmanager
async def temporary_keys[C: Hashable](
    engine: AsyncEngine,
    principals: Mapping[C, Principal],
    not_deleted: Callable[[Exception], None],
) -> AsyncIterator[dict[C, str]]:
    """A working API key per principal, deleted on the way out.

    If the database refuses the deletion, `not_deleted` gets the error instead of the caller, so
    it never takes the place of the error that ended the body.
    """
    keys = {caller: generate_key() for caller in principals}
    async with engine.begin() as connection:
        for caller, key in keys.items():
            await insert_key(connection, principals[caller].id, key.public_id, key.key_hash)
    try:
        yield {caller: key.plaintext for caller, key in keys.items()}
    finally:
        try:
            async with engine.begin() as connection:
                for key in keys.values():
                    await delete_key(connection, key.public_id)
        except (OSError, SQLAlchemyError) as error:
            not_deleted(error)


async def grant_budgets(
    engine: AsyncEngine, shares: Mapping[UUID, int], period_start: date
) -> Account:
    """Let each tenant spend its share (micro-USD) on top of what its period already holds.

    Returns what the tenants' period held before, summed.
    """
    async with engine.begin() as connection:
        before = await _account(connection, shares, period_start)
        for tenant_id, share in shares.items():
            row = await select_budget(connection, tenant_id, period_start)
            held = 0 if row is None else row.spent_micro_usd + row.reserved_micro_usd
            await upsert_limit(connection, tenant_id, period_start, held + share, release=False)
    return before


async def read_account(
    engine: AsyncEngine, tenant_ids: Collection[UUID], period_start: date
) -> Account:
    async with engine.connect() as connection:
        return await _account(connection, tenant_ids, period_start)


async def _account(
    connection: AsyncConnection, tenant_ids: Collection[UUID], period_start: date
) -> Account:
    reserved = spent = attempts = ledger = 0
    for tenant_id in tenant_ids:
        row = await select_budget(connection, tenant_id, period_start)
        if row is not None:
            reserved += row.reserved_micro_usd
            spent += row.spent_micro_usd
        usage = await select_usage_total(connection, tenant_id, period_start)
        attempts += usage.attempts
        ledger += usage.cost_micro_usd
    return Account(reserved, spent, attempts, ledger)
