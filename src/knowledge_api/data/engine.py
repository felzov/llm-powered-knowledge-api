"""The SQLAlchemy engine: async, asyncpg, with explicit timeouts.

Creating the engine does not connect; the first connection is opened on first use. Every
connection the engine opens carries the same limits:

- `timeout` (asyncpg): how long opening a connection may take;
- `statement_timeout` (PostgreSQL): how long one statement may run before the server cancels it;
- `pool_timeout` (SQLAlchemy): how long to wait for a free connection from the pool.

The statement timeout is enforced by the server. If the network stalls so that the server's
answer never arrives, nothing here ends the wait: a client-side deadline per request is added
with the request handling that needs it.
"""

import logging

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from knowledge_api.config import Settings

# The logger every SQLAlchemy engine writes its statements and, at DEBUG, its result rows to.
_ENGINE_LOGGER = "sqlalchemy.engine.Engine"


class _NoResultRows(logging.Filter):
    """Drops what SQLAlchemy logs at DEBUG: the columns and every row of each result.

    Rows hold key hashes, titles and document text (retrieval reads chunk text, for `/search`
    and `/ask` alike), and no engine option hides them (`hide_parameters` covers statement
    parameters only). This filter is what keeps document text out of the logs at DEBUG. A
    filter on the logger works whatever level an operator sets, now or later. Statements, logged
    at INFO, pass.

    It covers the logger `make_engine`'s engines write to. An engine created elsewhere with a
    `logging_name` writes to a child logger, which a filter here does not reach: `make_engine`
    sets no such name, and a test pins that.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno > logging.DEBUG


def _never_log_result_rows() -> None:
    logger = logging.getLogger(_ENGINE_LOGGER)
    if not any(isinstance(existing, _NoResultRows) for existing in logger.filters):
        logger.addFilter(_NoResultRows())


def make_engine(settings: Settings) -> AsyncEngine:
    _never_log_result_rows()
    return create_async_engine(
        settings.database_url.get_secret_value(),
        connect_args={
            "timeout": settings.db_connect_timeout_s,
            # Sent as a startup parameter, so it holds from the first statement of every
            # connection, including ones the pool replaces after a failure.
            "server_settings": {"statement_timeout": str(settings.db_statement_timeout_ms)},
        },
        pool_timeout=settings.db_pool_timeout_s,
        # A pooled connection the server closed (restart, idle timeout) is replaced before use
        # instead of failing the caller's first statement.
        pool_pre_ping=True,
        # Statement parameters will be document text, titles and key hashes; without this
        # SQLAlchemy quotes them in every error message, and from there in logs. It does not
        # cover PostgreSQL's own error text, which can quote a rejected value, and it does not
        # cover result rows, which `_NoResultRows` above keeps out of the log instead.
        hide_parameters=True,
    )
