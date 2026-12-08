"""`DatabaseReadiness` and the Alembic environment against a real PostgreSQL."""

import socket
import time
from collections.abc import Callable

from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.revision import EXPECTED_REVISION, select_migration_revisions
from knowledge_api.services.readiness import (
    CAUSE_DB_TIMEOUT,
    CAUSE_MIGRATION_MISMATCH,
    CAUSE_MIGRATION_MISSING,
    DatabaseReadiness,
)
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

READY_TIMEOUT_S = 5.0
# Alembic's own definition of its version table, for a database it has not touched yet.
CREATE_VERSION_TABLE = text(
    "CREATE TABLE IF NOT EXISTS alembic_version ("
    "version_num VARCHAR(32) NOT NULL, "
    "CONSTRAINT alembic_version_pkc PRIMARY KEY (version_num))"
)
OTHER_REVISION = "0000_other"


def test_a_migrated_database_is_ready(db_settings_for: Callable[..., Settings]) -> None:
    async def body(engine: AsyncEngine) -> str | None:
        await migrate(engine, "up", "head")
        return await DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S).unready_cause()

    assert run_with_engine(db_settings_for(), body) is None


def test_migrations_run_up_down_and_up_again(db_settings_for: Callable[..., Settings]) -> None:
    async def body(engine: AsyncEngine) -> list[str]:
        await migrate(engine, "up", "head")
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.connect() as connection:
            return await select_migration_revisions(connection)

    expected = [EXPECTED_REVISION] if EXPECTED_REVISION is not None else []
    assert run_with_engine(db_settings_for(), body) == expected


def test_a_database_behind_the_expected_revision_is_not_ready(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The code expects a revision the database does not have yet: deployed before migrating.
    # First with no migration applied and the revision the code really expects, then at head
    # with a revision newer than any that exists.
    async def body(engine: AsyncEngine) -> tuple[str | None, str | None]:
        await migrate(engine, "down", "base")
        before_migrating = await DatabaseReadiness(
            engine, timeout_s=READY_TIMEOUT_S
        ).unready_cause()
        await migrate(engine, "up", "head")
        newer_code = DatabaseReadiness(
            engine, timeout_s=READY_TIMEOUT_S, expected_revision="9999_not_applied"
        )
        return before_migrating, await newer_code.unready_cause()

    assert run_with_engine(db_settings_for(), body) == (
        CAUSE_MIGRATION_MISSING,
        CAUSE_MIGRATION_MISMATCH,
    )


def test_a_database_that_was_never_migrated_has_no_revision(
    db_settings_for: Callable[..., Settings],
) -> None:
    # No version table at all, as on a fresh database: asking for its rows must not fail.
    async def body(engine: AsyncEngine) -> tuple[str | None, str | None]:
        # Down first: dropping only the version table would leave the migrated tables behind,
        # and the next upgrade would fail on them.
        await migrate(engine, "down", "base")
        async with engine.begin() as connection:
            await connection.execute(text("DROP TABLE IF EXISTS alembic_version"))
        unmigrated = DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S, expected_revision=None)
        pinned = DatabaseReadiness(
            engine, timeout_s=READY_TIMEOUT_S, expected_revision="9999_not_applied"
        )
        return await unmigrated.unready_cause(), await pinned.unready_cause()

    assert run_with_engine(db_settings_for(), body) == (None, CAUSE_MIGRATION_MISSING)


def test_a_database_that_does_not_exist_is_reported_by_its_error_code_only(
    db_settings_for: Callable[..., Settings], test_database_url: SecretStr
) -> None:
    missing = "no_such_database_canary_test"
    url = make_url(test_database_url.get_secret_value()).set(database=missing)

    async def body(engine: AsyncEngine) -> str | None:
        return await DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S).unready_cause()

    cause = run_with_engine(
        db_settings_for(database_url=url.render_as_string(hide_password=False)), body
    )

    # 3D000 is PostgreSQL's invalid_catalog_name. The server's message names the database; the
    # cause must not.
    assert cause is not None
    assert cause.endswith(":3D000")
    assert missing not in cause


def test_a_database_at_another_revision_is_not_ready(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> tuple[str | None, str | None]:
        async with engine.begin() as connection:
            await connection.execute(CREATE_VERSION_TABLE)
            await connection.execute(
                text("INSERT INTO alembic_version (version_num) VALUES (:revision)"),
                {"revision": OTHER_REVISION},
            )
        try:
            default = DatabaseReadiness(engine, timeout_s=READY_TIMEOUT_S)
            pinned = DatabaseReadiness(
                engine, timeout_s=READY_TIMEOUT_S, expected_revision="9999_not_applied"
            )
            return await default.unready_cause(), await pinned.unready_cause()
        finally:
            async with engine.begin() as connection:
                await connection.execute(
                    text("DELETE FROM alembic_version WHERE version_num = :revision"),
                    {"revision": OTHER_REVISION},
                )

    assert run_with_engine(db_settings_for(), body) == (
        CAUSE_MIGRATION_MISMATCH,
        CAUSE_MIGRATION_MISMATCH,
    )


def test_a_database_that_does_not_answer_is_given_up_after_the_ready_timeout() -> None:
    # A local socket that accepts the connection and never answers. The engine's own connect
    # timeout is far longer, so only the readiness deadline can end the wait.
    with socket.socket() as silent_server:
        silent_server.bind(("127.0.0.1", 0))
        silent_server.listen(1)
        port = silent_server.getsockname()[1]
        settings = Settings(
            _env_file=None,
            database_url=SecretStr(f"postgresql+asyncpg://app:unused@127.0.0.1:{port}/app_test"),
            db_connect_timeout_s=30.0,
        )

        async def body(engine: AsyncEngine) -> str | None:
            return await DatabaseReadiness(engine, timeout_s=0.5).unready_cause()

        started = time.monotonic()
        cause = run_with_engine(settings, body)
        elapsed = time.monotonic() - started

    assert cause == CAUSE_DB_TIMEOUT
    assert 0.4 <= elapsed < 3.0
