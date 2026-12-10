"""`make_engine` without a database: what it is configured to do before it ever connects."""

import asyncio
import logging

import pytest
from pydantic import SecretStr

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from tests.api.helpers import NO_DATABASE

PASSWORD = "canary-password-3be7"  # gitleaks:allow
ROW_CANARY = "CANARY-row-77d1"


def test_the_engine_is_async_and_hides_statement_parameters() -> None:
    # No server listens on this port: creating the engine must not connect.
    settings = Settings(
        _env_file=None,
        database_url=SecretStr(f"postgresql+asyncpg://app:{PASSWORD}@127.0.0.1:1/app"),
        db_pool_timeout_s=7.0,
    )

    engine = make_engine(settings)
    try:
        assert engine.dialect.driver == "asyncpg"
        assert engine.sync_engine.hide_parameters is True
        assert engine.pool.timeout() == 7.0  # type: ignore[attr-defined]
        assert PASSWORD not in repr(engine)
        assert PASSWORD not in str(engine.url)
    finally:
        asyncio.run(engine.dispose())


def test_making_an_engine_keeps_result_rows_out_of_the_log_whatever_its_level(
    caplog: pytest.LogCaptureFixture,
) -> None:
    settings = Settings(_env_file=None, database_url=NO_DATABASE)
    engines = [make_engine(settings), make_engine(settings)]
    logger = logging.getLogger("sqlalchemy.engine.Engine")

    try:
        # Installed once, however many engines are made.
        assert [type(f).__name__ for f in logger.filters].count("_NoResultRows") == 1
        # The engine writes to exactly this logger. With a `logging_name` it would write to a
        # child logger, which the filter does not reach.
        for engine in engines:
            assert engine.sync_engine.logger is logger
        with caplog.at_level(logging.DEBUG, logger="sqlalchemy.engine"):
            # What SQLAlchemy writes for a result, and for a statement.
            logger.debug("Row %r", (ROW_CANARY,))
            logger.debug("Col %r", ("key_hash",))
            logger.info("SELECT statement-marker")
            # A neighbour without the filter: DEBUG records are being captured.
            logging.getLogger("sqlalchemy.engine.probe").debug("control %s", ROW_CANARY)
    finally:
        for engine in engines:
            asyncio.run(engine.dispose())

    logged = {
        name: [r.getMessage() for r in caplog.records if r.name == name]
        for name in ("sqlalchemy.engine.Engine", "sqlalchemy.engine.probe")
    }
    assert logged == {
        "sqlalchemy.engine.Engine": ["SELECT statement-marker"],
        "sqlalchemy.engine.probe": [f"control {ROW_CANARY}"],
    }
