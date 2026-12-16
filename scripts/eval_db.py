"""Create the eval database if it is missing and migrate it: `make eval-db` (PLAN P5-D1).

The eval database, `knowledge_api_eval`, sits on the server DATABASE_URL names, with the same
user; the database DATABASE_URL names is used only to issue `CREATE DATABASE`. Running it again
creates nothing and migrates whatever is missing. Nothing here drops a database: to start over
(the loader says when), drop it by hand with `DROP_COMMAND` (`eval/loading.py`), then run this
again.

Prints the database name and what was done; a failure names the step (create or migrate) and,
for the causes known to be common, what to do. Exit 0 when the database is there and migrated;
2 when it cannot be. 1 is left to Python.
"""

import asyncio
import re
import sys
from pathlib import Path
from typing import Final

from alembic import command
from alembic.config import Config
from alembic.util.exc import CommandError
from pydantic import SecretStr
from sqlalchemy import Connection, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import create_async_engine

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error, sqlstate_of
from knowledge_api.eval.loading import DROP_COMMAND, EVAL_DATABASE, eval_database_url

ALEMBIC_INI: Final = Path(__file__).resolve().parents[1] / "alembic.ini"
EXIT_OK: Final = 0
EXIT_CANNOT_RUN: Final = 2
# Quoted into `CREATE DATABASE`, which takes no parameters: only plain names are let through.
_PLAIN_NAME: Final = re.compile(r"[a-z_][a-z0-9_]{0,62}")


async def ensure_database(settings: Settings, name: str) -> bool:
    """Create database `name` on the server of `settings`, unless it exists. True if created."""
    if _PLAIN_NAME.fullmatch(name) is None:
        raise ValueError("a database name must be lower-case letters, digits and underscores")
    # CREATE DATABASE cannot run inside a transaction.
    engine = create_async_engine(
        settings.database_url.get_secret_value(),
        isolation_level="AUTOCOMMIT",
        connect_args={"timeout": settings.db_connect_timeout_s},
        hide_parameters=True,
    )
    try:
        async with engine.connect() as connection:
            exists = await connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            )
            if exists.scalar_one_or_none() is not None:
                return False
            await connection.execute(text(f'CREATE DATABASE "{name}"'))
            return True
    finally:
        await engine.dispose()


async def migrate_to_head(settings: Settings) -> None:
    """Migrate the database of `settings` to the latest revision, in one transaction."""
    config = Config(str(ALEMBIC_INI))

    def upgrade(connection: Connection) -> None:
        # migrations/env.py runs on this connection instead of building its own engine.
        config.attributes["connection"] = connection
        command.upgrade(config, "head")

    engine = make_engine(settings)
    try:
        async with engine.begin() as connection:
            await connection.run_sync(upgrade)
    finally:
        await engine.dispose()


def eval_settings(settings: Settings) -> Settings:
    """`settings` with DATABASE_URL pointing at the eval database."""
    url = eval_database_url(settings.database_url.get_secret_value())
    return settings.model_copy(update={"database_url": SecretStr(url)})


class StepError(Exception):
    def __init__(self, step: str, cause: BaseException) -> None:
        super().__init__(step)
        self.step = step
        self.cause = cause


def failure_message(error: StepError) -> str:
    """One line: the step, the cause's kind (never its text, except Alembic's), what to do."""
    cause = error.cause
    if isinstance(cause, CommandError):
        # Alembic's own message names revisions only, e.g. one this checkout does not have.
        return (
            f"cannot migrate {EVAL_DATABASE}: {cause}; drop it (`{DROP_COMMAND}`) "
            "and run `make eval-db` again"
        )
    line = f"cannot {error.step} {EVAL_DATABASE}: {describe_error(cause)}"
    if sqlstate_of(cause) == "42501":
        line += f"; the DATABASE_URL user lacks the right to {error.step} it"
    return line


async def _run(settings: Settings) -> bool:
    try:
        created = await ensure_database(settings, EVAL_DATABASE)
    except (OSError, SQLAlchemyError) as error:
        raise StepError("create", error) from None
    try:
        await migrate_to_head(eval_settings(settings))
    except (OSError, SQLAlchemyError, CommandError) as error:
        raise StepError("migrate", error) from None
    return created


def main(settings: Settings | None = None) -> int:
    try:
        created = asyncio.run(_run(settings if settings is not None else Settings()))
    except StepError as error:
        print(failure_message(error), file=sys.stderr)
        return EXIT_CANNOT_RUN
    print(f"{EVAL_DATABASE}: {'created' if created else 'already there'}; migrated to head")
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
