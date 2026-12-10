"""Issue an API key: `make seed TENANT=acme PRINCIPAL=alice GROUPS=staff,board`.

Creates the tenant, the groups and the principal if they do not exist, in the database named by
DATABASE_URL (run `make db-migrate` first). The key is printed once, on standard output, and
is not stored: only its hash is. Running the command again issues another key.

Errors go to standard error as one line that names the kind of failure, never its message: a
database error's text can hold the host, the user and the statement.
"""

import argparse
import asyncio
import sys
from collections.abc import Sequence

from sqlalchemy.exc import SQLAlchemyError

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error
from knowledge_api.services.provisioning import InvalidNameError, issue_key

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_USAGE = 2


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Issue an API key for a principal.")
    parser.add_argument("--tenant", required=True, help="tenant slug, created if missing")
    parser.add_argument("--principal", required=True, help="principal name, created if missing")
    parser.add_argument(
        "--groups",
        default="",
        help="comma-separated group slugs to join, besides the tenant's `all` group",
    )
    return parser.parse_args(argv)


async def _issue(settings: Settings, tenant: str, principal: str, groups: list[str]) -> str:
    engine = make_engine(settings)
    try:
        key = await issue_key(engine, tenant=tenant, principal=principal, groups=groups)
    except BaseException:
        await engine.dispose()
        raise
    try:
        await engine.dispose()
    except Exception as error:
        # The key is committed by now: a failure to close the connection must not lose it.
        print(f"warning: closing the database failed ({describe_error(error)})", file=sys.stderr)
    return key


def main(argv: Sequence[str] | None = None, settings: Settings | None = None) -> int:
    arguments = _arguments(argv)
    groups = [slug.strip() for slug in arguments.groups.split(",") if slug.strip()]
    try:
        key = asyncio.run(
            _issue(
                settings if settings is not None else Settings(),
                arguments.tenant,
                arguments.principal,
                groups,
            )
        )
    except InvalidNameError as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_USAGE
    except (OSError, SQLAlchemyError) as error:
        print(f"error: database failure ({describe_error(error)}); no key issued", file=sys.stderr)
        return EXIT_FAILED
    try:
        # The only place the key is ever written. Nothing else goes to standard output, so it
        # can be captured with `KEY=$(make -s seed ...)`.
        print(key, flush=True)
    except OSError:
        # Stored, but nobody has it. Its public id is not secret and identifies the row.
        public_id = key.split("_")[1]
        print(
            f"error: key {public_id} was stored but could not be printed; revoke it",
            file=sys.stderr,
        )
        return EXIT_FAILED
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
