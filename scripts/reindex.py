"""Give every chunk a vector for the embedding model `EMBEDDER` names: `make reindex`.

Runs on the database DATABASE_URL names, for every tenant, next to the vectors the chunks
already have for other models. To switch the app to another model: run this with the new
`EMBEDDER`, set `EMBEDDER` for the app and restart it, then run this again for what was uploaded
in between. A run embeds only what is still missing, so it can be repeated or resumed after a
failure. The local embedder costs nothing; there is no paid call.

Progress goes to standard error as it happens, the result to standard output: counts only, never
text. Exits 0 (complete: nothing left without a vector), 1 (stopped by the embedder or the
database: what was stored before it stays; the message says whether to run it again or to fix
the cause first), 2 (cannot run: no model, a setting or argument that is not valid) or 3
(incomplete: some were left out, being deleted at that moment or uploaded during the run; run it
again).
"""

import argparse
import asyncio
import logging
import sys
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Final

from pydantic import ValidationError
from sqlalchemy.exc import ArgumentError, SQLAlchemyError

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.data.errors import describe_error
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.local_embedder import ModelNotAvailableError, load_local_embedder
from knowledge_api.providers.protocols import Embedder
from knowledge_api.services import reindex as reindex_service
from knowledge_api.services.reindex import ReindexError, ReindexReport

EXIT_OK: Final = 0
EXIT_STOPPED: Final = 1
EXIT_CANNOT_RUN: Final = 2
EXIT_INCOMPLETE: Final = 3
DEFAULT_BATCH_SIZE: Final = 64
_FIX_FIRST: Final = (
    "fix the cause before running it again (for a database failure, check DATABASE_URL, "
    "`make db-migrate` and DB_STATEMENT_TIMEOUT_MS; for an embedding timeout, EMBED_TIMEOUT_S)"
)


def _arguments(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Embed every chunk without a vector for the model EMBEDDER names."
    )
    parser.add_argument(
        "--batch-size",
        type=_positive,
        default=DEFAULT_BATCH_SIZE,
        help=f"how many to embed per call and store per transaction (default {DEFAULT_BATCH_SIZE})",
    )
    return parser.parse_args(argv)


def _positive(value: str) -> int:
    if not (value.isascii() and value.isdigit()) or int(value) < 1:
        raise argparse.ArgumentTypeError("must be a whole number of at least 1")
    return int(value)


def make_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "local":
        return load_local_embedder(settings.model_cache_dir, timeout_s=settings.embed_timeout_s)
    return FakeEmbedder()


@contextmanager
def _progress_on_stderr() -> Iterator[None]:
    """Show the service's count lines as they happen; SQLAlchemy's loggers stay as they are."""
    logger = logging.getLogger(reindex_service.__name__)
    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(logging.Formatter("%(message)s"))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


async def _run(settings: Settings, embedder: Embedder, batch_size: int) -> ReindexReport:
    engine = make_engine(settings)
    try:
        return await reindex_service.reindex(engine, embedder, batch_size=batch_size)
    finally:
        await engine.dispose()


def describe(report: ReindexReport) -> str:
    line = f"model {report.model_id} | embedded {report.embedded} | stored {report.stored}"
    return line if report.left is None else f"{line} | left {report.left}"


def main(
    argv: Sequence[str] | None = None,
    settings: Settings | None = None,
    embedder: Embedder | None = None,
) -> int:
    arguments = _arguments(argv)
    try:
        resolved = settings if settings is not None else Settings()
    except ValidationError as error:
        # Field names only: the settings hide the values they were given.
        names = sorted({str(problem["loc"][0]) for problem in error.errors() if problem["loc"]})
        print(f"cannot re-index: settings not valid ({', '.join(names)})", file=sys.stderr)
        return EXIT_CANNOT_RUN
    try:
        chosen = embedder if embedder is not None else make_embedder(resolved)
    except ModelNotAvailableError as error:
        print(f"cannot re-index: {error}", file=sys.stderr)
        return EXIT_CANNOT_RUN
    try:
        with _progress_on_stderr():
            report = asyncio.run(_run(resolved, chosen, arguments.batch_size))
    except ReindexError as error:
        advice = "run it again" if error.retryable else _FIX_FIRST
        print(f"stopped: {error}; {describe(error.report)}; {advice}", file=sys.stderr)
        return EXIT_STOPPED
    except ArgumentError as error:
        # DATABASE_URL is not a URL the engine can use: running again will not help.
        print(f"cannot re-index: DATABASE_URL not valid ({describe_error(error)})", file=sys.stderr)
        return EXIT_CANNOT_RUN
    except (OSError, SQLAlchemyError) as error:
        print(
            f"stopped: database failure ({describe_error(error)}); run it again",
            file=sys.stderr,
        )
        return EXIT_STOPPED
    finally:
        close = getattr(chosen, "close", None)
        if callable(close):
            close()
    print(describe(report), flush=True)
    if report.left:
        print(f"incomplete: {report.left} still without a vector; run it again", file=sys.stderr)
        return EXIT_INCOMPLETE
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
