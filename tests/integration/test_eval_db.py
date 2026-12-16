"""`make eval-db`'s steps, on a scratch database whose name ends in `_test` (P5 S2)."""

import asyncio
from collections.abc import Callable

from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.revision import EXPECTED_REVISION, select_migration_revisions
from scripts.eval_db import ensure_database, migrate_to_head

# Created and dropped by this test only; test code drops nothing whose name lacks `_test`.
SCRATCH = "knowledge_api_evaldb_scratch_test"


async def drop_scratch(settings: Settings) -> None:
    assert SCRATCH.endswith("_test")
    engine = create_async_engine(
        settings.database_url.get_secret_value(), isolation_level="AUTOCOMMIT"
    )
    try:
        async with engine.connect() as connection:
            await connection.execute(text(f'DROP DATABASE IF EXISTS "{SCRATCH}"'))
    finally:
        await engine.dispose()


def test_the_database_is_created_once_and_migrated_to_head(
    db_settings_for: Callable[..., Settings],
) -> None:
    server = db_settings_for()
    url = make_url(server.database_url.get_secret_value()).set(database=SCRATCH)
    scratch = server.model_copy(
        update={"database_url": SecretStr(url.render_as_string(hide_password=False))}
    )

    async def scenario() -> None:
        await drop_scratch(server)
        try:
            assert await ensure_database(server, SCRATCH) is True
            assert await ensure_database(server, SCRATCH) is False
            await migrate_to_head(scratch)
            await migrate_to_head(scratch)

            engine: AsyncEngine = make_engine(scratch)
            try:
                async with engine.connect() as connection:
                    assert await select_migration_revisions(connection) == [EXPECTED_REVISION]
            finally:
                await engine.dispose()
        finally:
            await drop_scratch(server)

    asyncio.run(scenario())
