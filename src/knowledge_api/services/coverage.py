"""Say at startup that some chunks cannot be found with the embedding model in use.

Search compares only vectors of the model in use, so after `EMBEDDER` is switched a chunk without
one is silently missing from every result. This makes that visible in the log. It changes
nothing else: `/ready` does not depend on it (PLAN P7-D6), and a count that fails is logged, not
raised.
"""

import logging

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.coverage import count_chunks_missing_model
from knowledge_api.data.errors import describe_error

logger = logging.getLogger(__name__)


async def warn_of_missing_vectors(engine: AsyncEngine, model_id: str) -> None:
    try:
        async with engine.connect() as connection:
            missing = await count_chunks_missing_model(connection, model_id=model_id)
    except Exception as error:
        # Whatever it is, it must not disturb the app this runs beside.
        logger.warning(
            "could not count which chunk(s) have no vector for %s (%s): search and ask may miss "
            "some, and this is not checked again until a restart; run `make reindex` with the "
            "same EMBEDDER to be sure",
            model_id,
            describe_error(error),
        )
        return
    if missing:
        logger.warning(
            "%d chunk(s) have no vector for %s, the embedding model in use, so search and ask "
            "do not find them: run `make reindex` with the same EMBEDDER",
            missing,
            model_id,
        )
