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

from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from knowledge_api.config import Settings


def make_engine(settings: Settings) -> AsyncEngine:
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
        # cover result rows: the `sqlalchemy.engine` logger at DEBUG (or `echo="debug"`) prints
        # every row a statement returns, and no engine option hides them. Nothing here switches
        # that level on; it must stay off wherever logs are kept.
        hide_parameters=True,
    )
