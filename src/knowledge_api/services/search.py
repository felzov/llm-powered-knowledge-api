"""Search: the chunks nearest to a query, among those the caller may read."""

import logging
from collections.abc import Sequence

from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.data.retrieval import retrieve_visible_chunks
from knowledge_api.data.vectors import vector_literal
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.retrieval import RetrievedChunk
from knowledge_api.providers.errors import ProviderError, ProviderTimeoutError
from knowledge_api.providers.protocols import Embedder

logger = logging.getLogger(__name__)


class SearchService:
    def __init__(self, engine: AsyncEngine, embedder: Embedder) -> None:
        self._engine = engine
        self._embedder = embedder

    async def search(self, principal: Principal, query: str, k: int) -> list[RetrievedChunk]:
        """The `k` chunks nearest to `query` that the caller may read, nearest first.

        The query is embedded before any connection is taken, so none is held while the
        embedder works. It is compared only with vectors of the same embedding model.
        """
        if not principal.group_ids:
            # Nothing is readable, so there is nothing to embed the query for.
            return []
        vector = await self._embed(query)
        async with self._engine.connect() as connection:
            return await retrieve_visible_chunks(
                connection, principal, vector, self._embedder.model_id, k
            )

    async def _embed(self, query: str) -> Sequence[float]:
        """The query's vector, checked; or a provider error code.

        Only the error's type is logged: the embedder's input is the query.
        """
        try:
            vector = await self._embedder.embed_query(query)
        except ProviderTimeoutError:
            logger.warning("embedding the query timed out")
            raise DomainError(ErrorCode.PROVIDER_TIMEOUT) from None
        except ProviderError as error:
            logger.warning("embedding the query failed (%s)", type(error).__name__)
            raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE) from None
        # A vector of another size than the model's would be compared with nothing: the search
        # would answer 200 with no results, and nobody would learn that the embedder is broken.
        # One that is not a list of finite numbers, or all zero, has no direction to compare.
        try:
            if len(vector) == self._embedder.dimension:
                vector_literal(vector)
                return vector
        except (TypeError, ValueError):
            logger.error(
                "the embedder returned a query vector that cannot be compared (%s)",
                type(vector).__name__,
            )
            raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE) from None
        # Sizes only: they say which model or adapter is wrong, and hold nothing of the query.
        logger.error(
            "the embedder returned a query vector of %d values, expected %d",
            len(vector),
            self._embedder.dimension,
        )
        raise DomainError(ErrorCode.PROVIDER_UNAVAILABLE)
