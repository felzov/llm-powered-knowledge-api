"""Alembic environment: runs migrations online, on the application's own engine.

The URL and timeouts come from `Settings` (DATABASE_URL), so `make db-migrate` migrates the
database the application uses. A caller that already holds a connection (the integration tests)
passes it as `config.attributes["connection"]`; the migration then runs on it, inside its
transaction.

The application's statement timeout (`DB_STATEMENT_TIMEOUT_MS`) applies to every migration
statement too. A migration that rewrites or indexes a large table has to raise it for itself
(`SET LOCAL statement_timeout`), or the server cancels it and the whole migration rolls back.
"""

import asyncio
from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine

config = context.config


def run_migrations(connection: Connection) -> None:
    context.configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


async def run_on_own_engine() -> None:
    # The engine is async (asyncpg); Alembic's migration code is synchronous, so it runs through
    # `run_sync` on one connection.
    engine = make_engine(Settings())
    try:
        async with engine.connect() as connection:
            await connection.run_sync(run_migrations)
    finally:
        await engine.dispose()


def main() -> None:
    connection = config.attributes.get("connection")
    if connection is not None:
        # No fileConfig here: it would replace the caller's logging setup, and its default
        # `disable_existing_loggers=True` silences every logger created before it.
        run_migrations(connection)
        return
    if config.config_file_name is not None:
        fileConfig(config.config_file_name)
    asyncio.run(run_on_own_engine())


if context.is_offline_mode():
    # Offline mode prints SQL instead of running it; this project applies migrations only online.
    raise SystemExit("offline migrations (--sql) are not supported")
main()
