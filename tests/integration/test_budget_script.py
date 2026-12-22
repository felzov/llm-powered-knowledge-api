"""Setting a tenant's budget: the service and `make budget` against a real PostgreSQL."""

from collections.abc import Callable
from datetime import UTC, datetime
from uuid import UUID

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.api_keys import select_tenant_id
from knowledge_api.data.budgets import BudgetRow, reserve_budget, settle_budget
from knowledge_api.domain.cost import Reservation
from knowledge_api.services.provisioning import UnknownTenantError, issue_key, set_budget
from scripts import set_budget as set_budget_script
from tests.integration.conftest import run_with_engine
from tests.integration.test_budgets import PERIOD, amounts, run_fresh, stored

NOW = datetime(2026, 12, 20, 9, 0, tzinfo=UTC)


def test_the_service_sets_the_current_months_limit_of_an_existing_tenant(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[BudgetRow, UUID]:
        await issue_key(engine, tenant="acme", principal="alice", groups=[])
        row = await set_budget(
            engine, tenant="acme", limit_micro_usd=5_000_000, release=False, now=NOW
        )
        async with engine.connect() as connection:
            tenant_id = (
                await connection.execute(text("SELECT id FROM tenants WHERE slug = 'acme'"))
            ).scalar_one()
        return row, UUID(str(tenant_id))

    row, tenant_id = run_fresh(db_settings_for(), body)

    assert row == BudgetRow(tenant_id, PERIOD, 5_000_000, 0, 0)


def test_the_service_never_creates_a_tenant(db_settings_for: Callable[..., Settings]) -> None:
    async def body(engine: AsyncEngine) -> int:
        with pytest.raises(UnknownTenantError):
            await set_budget(engine, tenant="nobody", limit_micro_usd=1, release=False, now=NOW)
        async with engine.connect() as connection:
            return int(
                (await connection.execute(text("SELECT count(*) FROM tenants"))).scalar_one()
            )

    assert run_fresh(db_settings_for(), body) == 0


def test_make_budget_sets_and_prints_the_row(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    settings = db_settings_for()

    async def prepare(engine: AsyncEngine) -> None:
        await issue_key(engine, tenant="acme", principal="alice", groups=[])

    run_fresh(settings, prepare)
    capsys.readouterr()

    exit_code = set_budget_script.main(
        ["--tenant", "acme", "--limit-usd", "2.5"], settings, clock=lambda: NOW
    )
    printed = capsys.readouterr()

    assert exit_code == 0
    assert printed.out == (
        "tenant acme | period 2026-12 (UTC) | limit 2.500000 USD | "
        "reserved 0.000000 USD | spent 0.000000 USD\n"
    )
    assert printed.err == ""


def test_make_budget_release_clears_a_leaked_reservation_and_keeps_spent(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    settings = db_settings_for()

    async def leak(engine: AsyncEngine) -> UUID:
        await issue_key(engine, tenant="acme", principal="alice", groups=[])
        await set_budget(engine, tenant="acme", limit_micro_usd=100, release=False, now=NOW)
        async with engine.begin() as connection:
            tenant_id = await select_tenant_id(connection, "acme")
            assert tenant_id is not None
            spent = Reservation(tenant_id, PERIOD, 30)
            assert await reserve_budget(connection, spent)
            await settle_budget(connection, spent, 20)
            # A process that died here: reserved, never settled.
            assert await reserve_budget(connection, Reservation(tenant_id, PERIOD, 40))
        return tenant_id

    async def read(engine: AsyncEngine) -> BudgetRow:
        async with engine.connect() as connection:
            return await stored(connection, tenant_id)

    tenant_id = run_fresh(settings, leak)
    capsys.readouterr()

    exit_code = set_budget_script.main(
        ["--tenant", "acme", "--limit-usd", "0.0001", "--release"], settings, clock=lambda: NOW
    )

    assert exit_code == 0
    assert amounts(run_with_engine(settings, read)) == (100, 0, 20)
    assert capsys.readouterr().out.endswith("reserved 0.000000 USD | spent 0.000020 USD\n")
