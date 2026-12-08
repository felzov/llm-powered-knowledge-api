"""The engine against a real PostgreSQL: its limits hold and its errors stay safe."""

import asyncio
import socket
import time
from collections.abc import Callable

import pytest
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from tests.integration.conftest import run_with_engine

CANARY = "canary-parameter-7f3a91"
BACKEND_EXIT_TIMEOUT_S = 5.0
BACKEND_IS_ALIVE = text("SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE pid = :pid)")


def test_connects_to_the_test_database(db_settings_for: Callable[..., Settings]) -> None:
    async def body(engine: AsyncEngine) -> str:
        async with engine.connect() as connection:
            return str((await connection.execute(text("SELECT current_database()"))).scalar_one())

    assert run_with_engine(db_settings_for(), body).endswith("_test")


def test_every_connection_carries_the_configured_statement_timeout(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> str:
        async with engine.connect() as connection:
            return str((await connection.execute(text("SHOW statement_timeout"))).scalar_one())

    assert run_with_engine(db_settings_for(db_statement_timeout_ms=1234), body) == "1234ms"


def test_a_statement_over_the_timeout_is_cancelled_by_the_server(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> None:
        async with engine.connect() as connection:
            await connection.execute(text("SELECT pg_sleep(5)"))

    started = time.monotonic()
    with pytest.raises(DBAPIError) as caught:
        run_with_engine(db_settings_for(db_statement_timeout_ms=200), body)
    elapsed = time.monotonic() - started

    assert "statement timeout" in str(caught.value.orig)
    # Far below the 5 s the statement asked for: the server ended it, not the sleep.
    assert elapsed < 3.0


def test_a_failing_statement_does_not_show_its_parameters(
    db_settings_for: Callable[..., Settings],
) -> None:
    # Division by zero: PostgreSQL's own message quotes no value, so the only way the canary
    # could reach the error text is SQLAlchemy's "[parameters: ...]" suffix.
    async def body(engine: AsyncEngine) -> None:
        async with engine.connect() as connection:
            await connection.execute(
                text("SELECT 1 / CAST(:zero AS integer), CAST(:canary AS text)"),
                {"zero": 0, "canary": CANARY},
            )

    with pytest.raises(DBAPIError) as caught:
        run_with_engine(db_settings_for(), body)

    assert "division by zero" in str(caught.value.orig)
    assert CANARY not in str(caught.value)


def test_connecting_gives_up_after_the_connect_timeout() -> None:
    # A local socket that completes the TCP handshake (the kernel does, for a listening socket)
    # and then never answers: only the connect timeout can end the wait. asyncpg's own default
    # is 60 s. No database is involved.
    with socket.socket() as silent_server:
        silent_server.bind(("127.0.0.1", 0))
        silent_server.listen(1)
        port = silent_server.getsockname()[1]
        settings = Settings(
            _env_file=None,
            database_url=SecretStr(f"postgresql+asyncpg://app:unused@127.0.0.1:{port}/app_test"),
            db_connect_timeout_s=0.5,
        )

        async def body(engine: AsyncEngine) -> None:
            async with engine.connect():
                pass

        started = time.monotonic()
        with pytest.raises(TimeoutError):
            run_with_engine(settings, body)
        elapsed = time.monotonic() - started

    assert 0.4 <= elapsed < 3.0


def test_a_pooled_connection_the_server_closed_is_replaced_before_use(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def body(engine: AsyncEngine) -> list[int]:
        # Two connections at once, so the second can end the first one's server process.
        async with engine.connect() as doomed, engine.connect() as other:
            pid = (await doomed.execute(text("SELECT pg_backend_pid()"))).scalar_one()
            await doomed.rollback()
            await other.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
            # The call returns before the process has gone; wait until it has, so the check
            # below never races a connection that is still alive.
            deadline = time.monotonic() + BACKEND_EXIT_TIMEOUT_S
            while (await other.execute(BACKEND_IS_ALIVE, {"pid": pid})).scalar_one():
                assert time.monotonic() < deadline, "the terminated backend did not exit"
                await asyncio.sleep(0.05)
            await other.rollback()
        # Both are back in the pool, one of them dead. Checking out both must hand over two
        # working connections: the pool pings each one first and replaces the dead one.
        async with engine.connect() as first, engine.connect() as second:
            return [
                int((await first.execute(text("SELECT 1"))).scalar_one()),
                int((await second.execute(text("SELECT 1"))).scalar_one()),
            ]

    assert run_with_engine(db_settings_for(), body) == [1, 1]


def test_a_wrong_password_is_refused_without_quoting_it(
    db_settings_for: Callable[..., Settings], test_database_url: SecretStr
) -> None:
    wrong = "wrong-password-canary-51c2"
    url = make_url(test_database_url.get_secret_value()).set(password=wrong)

    async def body(engine: AsyncEngine) -> None:
        async with engine.connect():
            pass

    with pytest.raises(DBAPIError) as caught:
        run_with_engine(
            db_settings_for(database_url=url.render_as_string(hide_password=False)), body
        )

    assert "password authentication failed" in str(caught.value.orig)
    assert wrong not in str(caught.value)
    assert wrong not in repr(caught.value)
