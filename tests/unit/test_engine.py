"""`make_engine` without a database: what it is configured to do before it ever connects."""

import asyncio

from pydantic import SecretStr

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine

PASSWORD = "canary-password-3be7"  # gitleaks:allow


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
