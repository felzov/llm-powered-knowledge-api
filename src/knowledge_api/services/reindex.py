"""Give every chunk a vector for one embedding model, next to the vectors it already has; and
remove the vectors of a model no longer used (`prune`).

`EMBEDDER=<target> make reindex` runs this for the embedder that setting names. It embeds, in
batches, the chunks of every tenant that have no vector for that model yet, and stores the
vectors beside those of other models, so the app can go on serving with the model it uses until
it is switched (one setting and a restart; retrieval never mixes models, it reads only the
vectors of the model in use). Run again, it embeds only what is still missing: a chunk uploaded
meanwhile, one a delete was removing when its batch was stored, or a batch a failed run did not
store. At the end it counts what is still missing, so a run says whether it is complete.

Each batch is read, embedded with no connection held, and stored in a transaction of its own.
A chunk deleted or replaced before its batch is stored gets no vector. Only counts are logged.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.coverage import count_chunks_missing_model
from knowledge_api.data.errors import describe_error, is_database_unreachable, sqlstate_of
from knowledge_api.data.reindex import (
    START,
    count_vectors_of_model,
    delete_vectors_of_model,
    insert_missing_vectors,
    select_chunks_missing_model,
)
from knowledge_api.data.vectors import vector_literal
from knowledge_api.providers.errors import ProviderError, ProviderTimeoutError
from knowledge_api.providers.protocols import Embedder

logger = logging.getLogger(__name__)

# PostgreSQL ended the transaction for another one's sake: serialization failure, deadlock.
_LOST_TO_ANOTHER: Final = frozenset({"40001", "40P01"})
# How many vectors one transaction of a prune deletes. An assumption, not measured.
PRUNE_BATCH_SIZE: Final = 1000


@dataclass(frozen=True, slots=True)
class ReindexReport:
    """What a run did: chunks embedded, vectors stored (fewer if chunks went meanwhile), and how
    many chunks still have no vector for the model once it ended (`None`: it stopped first)."""

    model_id: str
    embedded: int
    stored: int
    left: int | None = None


@dataclass(frozen=True, slots=True)
class PruneReport:
    """What a prune did: vectors of `model_id` deleted, and how many are left (`None`: it stopped
    first)."""

    model_id: str
    deleted: int
    left: int | None = None


class PruneRefusedError(Exception):
    """The prune would take vectors that search needs; nothing was deleted."""


class ReindexError(Exception):
    """A run stopped; its batches before that are kept, and a new run continues from there.

    `retryable`: whether a new run can get further as things are. If not, something has to be
    fixed first.
    """

    def __init__(
        self, reason: str, report: ReindexReport | PruneReport, *, retryable: bool
    ) -> None:
        super().__init__(reason)
        self.report = report
        self.retryable = retryable


class _StepError(Exception):
    """Why a step failed, named without its message; the loop adds the counts."""

    def __init__(self, reason: str, *, retryable: bool) -> None:
        super().__init__(reason)
        self.retryable = retryable


async def reindex(engine: AsyncEngine, embedder: Embedder, *, batch_size: int) -> ReindexReport:
    """Embed and store every chunk without a vector for `embedder.model_id`."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    model_id = embedder.model_id
    embedded = stored = 0
    after = START
    logger.info("re-index %s: started", model_id)
    try:
        while True:
            batch = await _read(engine, model_id, after, batch_size)
            if not batch:
                break
            chunk_ids = [chunk_id for chunk_id, _ in batch]
            vectors = await _embed(embedder, [chunk_text for _, chunk_text in batch])
            embedded += len(batch)
            stored += await _store(engine, model_id, chunk_ids, vectors)
            after = chunk_ids[-1]
            logger.info("re-index %s: %d embedded, %d stored so far", model_id, embedded, stored)
        left = await _left(engine, model_id)
    except _StepError as stop:
        report = ReindexReport(model_id, embedded, stored)
        raise ReindexError(str(stop), report, retryable=stop.retryable) from None
    logger.info("re-index %s: %d embedded, %d stored, %d left", model_id, embedded, stored, left)
    return ReindexReport(model_id, embedded, stored, left)


async def prune(engine: AsyncEngine, *, model_id: str, in_use: str) -> PruneReport:
    """Delete every vector of `model_id`, in batches, each in a transaction of its own.

    `in_use` is the model the settings name. Its own vectors are never deleted, and neither are
    another model's while some chunk has no vector for `in_use`: the chunk might then have none
    at all, or `EMBEDDER` might not be what the app runs with.
    """
    if model_id == in_use:
        raise PruneRefusedError(f"{model_id} is the model EMBEDDER names")
    deleted = 0
    try:
        missing = await _left(engine, in_use)
        if missing:
            raise PruneRefusedError(
                f"{missing} chunk(s) have no vector for {in_use}, the model EMBEDDER names: "
                "check EMBEDDER, and run `make reindex` first"
            )
        logger.info(
            "prune %s: keeping the vectors of %s, the model EMBEDDER names", model_id, in_use
        )
        while batch := await _delete_batch(engine, model_id):
            deleted += batch
            logger.info("prune %s: %d deleted so far", model_id, deleted)
        left = await _vectors_left(engine, model_id)
    except _StepError as stop:
        report = PruneReport(model_id, deleted)
        raise ReindexError(str(stop), report, retryable=stop.retryable) from None
    return PruneReport(model_id, deleted, left)


def _database_failure(error: BaseException) -> _StepError:
    # A wrong password, a missing database or table, a statement timeout: a new run would meet
    # the same failure.
    retryable = is_database_unreachable(error) or sqlstate_of(error) in _LOST_TO_ANOTHER
    return _StepError(f"database failure ({describe_error(error)})", retryable=retryable)


async def _read(
    engine: AsyncEngine, model_id: str, after: UUID, limit: int
) -> list[tuple[UUID, str]]:
    try:
        async with engine.connect() as connection:
            return await select_chunks_missing_model(
                connection, model_id=model_id, after=after, limit=limit
            )
    except (OSError, SQLAlchemyError) as error:
        raise _database_failure(error) from None


async def _store(
    engine: AsyncEngine, model_id: str, chunk_ids: Sequence[UUID], vectors: Sequence[str]
) -> int:
    try:
        async with engine.begin() as connection:
            return await insert_missing_vectors(
                connection, model_id=model_id, chunk_ids=chunk_ids, vectors=vectors
            )
    except (OSError, SQLAlchemyError) as error:
        raise _database_failure(error) from None


async def _left(engine: AsyncEngine, model_id: str) -> int:
    try:
        async with engine.connect() as connection:
            return await count_chunks_missing_model(connection, model_id=model_id)
    except (OSError, SQLAlchemyError) as error:
        raise _database_failure(error) from None


async def _delete_batch(engine: AsyncEngine, model_id: str) -> int:
    try:
        async with engine.begin() as connection:
            return await delete_vectors_of_model(
                connection, model_id=model_id, limit=PRUNE_BATCH_SIZE
            )
    except (OSError, SQLAlchemyError) as error:
        raise _database_failure(error) from None


async def _vectors_left(engine: AsyncEngine, model_id: str) -> int:
    try:
        async with engine.connect() as connection:
            return await count_vectors_of_model(connection, model_id=model_id)
    except (OSError, SQLAlchemyError) as error:
        raise _database_failure(error) from None


async def _embed(embedder: Embedder, texts: Sequence[str]) -> list[str]:
    """One stored-form vector per text, of the embedder's own size.

    Only the error's type is named: the input is document text.
    """
    try:
        vectors = await embedder.embed_documents(texts)
    except ProviderError as error:
        # After a timeout the next run starts with the same batch, under the same limit.
        retryable = not isinstance(error, ProviderTimeoutError)
        reason = f"embedding failed ({type(error).__name__})"
        raise _StepError(reason, retryable=retryable) from None
    try:
        if len(vectors) == len(texts) and all(
            len(vector) == embedder.dimension for vector in vectors
        ):
            return [vector_literal(vector) for vector in vectors]
    except (TypeError, ValueError):
        raise _StepError(
            "the embedder returned a vector that cannot be stored", retryable=False
        ) from None
    raise _StepError("the embedder returned vectors of the wrong number or size", retryable=False)
