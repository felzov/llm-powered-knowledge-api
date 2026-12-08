"""Running Alembic from tests, without a subprocess and without touching logging."""

from pathlib import Path

from alembic import command
from alembic.config import Config
from sqlalchemy import Connection
from sqlalchemy.ext.asyncio import AsyncEngine

ALEMBIC_INI = Path(__file__).resolve().parent.parent / "alembic.ini"


def alembic_config() -> Config:
    return Config(str(ALEMBIC_INI))


async def migrate(engine: AsyncEngine, direction: str, revision: str) -> None:
    """Upgrade or downgrade to `revision` in one committed transaction on `engine`.

    The connection is handed to migrations/env.py, which then uses it instead of building an
    engine from the environment's DATABASE_URL.
    """
    if direction not in ("up", "down"):
        raise ValueError(f"direction must be 'up' or 'down', not {direction!r}")
    config = alembic_config()

    def run(connection: Connection) -> None:
        config.attributes["connection"] = connection
        if direction == "up":
            command.upgrade(config, revision)
        else:
            command.downgrade(config, revision)

    async with engine.begin() as connection:
        await connection.run_sync(run)
