"""The search service with the data layer replaced: when the embedder and the query run.

What the query finds is tested against PostgreSQL (`tests/integration/test_retrieval.py` and
`test_search.py`); here, only what reaches it and what happens when the embedder fails.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

import pytest

from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.retrieval import RetrievedChunk
from knowledge_api.providers.errors import (
    ModelOutputError,
    ProviderError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.providers.protocols import Usage
from knowledge_api.services import search as service_module
from knowledge_api.services.search import SearchService

CANARY = "CANARY-query-81c4"
PRINCIPAL = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))
FOUND = [
    RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_version=1,
        title="Runbook",
        heading_path=("Runbook",),
        char_start=0,
        char_end=10,
        score=0.5,
    )
]


class FakeEngine:
    def __init__(self) -> None:
        self.connections = 0

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[str]:
        self.connections += 1
        yield "read"


class Retrieval:
    """Stands in for `retrieve_visible_chunks` and records each call."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(
        self,
        connection: str,
        principal: Principal,
        query_vector: Sequence[float],
        model_id: str,
        k: int,
    ) -> list[RetrievedChunk]:
        self.calls.append(
            {
                "connection": connection,
                "principal": principal,
                "vector": list(query_vector),
                "model_id": model_id,
                "k": k,
            }
        )
        return FOUND


@pytest.fixture
def retrieval(monkeypatch: pytest.MonkeyPatch) -> Retrieval:
    recorder = Retrieval()
    monkeypatch.setattr(service_module, "retrieve_visible_chunks", recorder)
    return recorder


class ReshapingEmbedder(FakeEmbedder):
    """A fake whose query vector is replaced by `vector`: an embedder that misbehaves."""

    def __init__(self, vector: Any) -> None:
        super().__init__(dimension=4)
        self._replacement = vector

    async def embed_query(self, text: str) -> list[float]:
        await super().embed_query(text)
        replacement: list[float] = self._replacement
        return replacement


def search(
    embedder: FakeEmbedder,
    principal: Principal = PRINCIPAL,
    *,
    engine: FakeEngine | None = None,
    query: str = CANARY,
    k: int = 5,
) -> list[RetrievedChunk]:
    service = SearchService(engine or FakeEngine(), embedder)  # type: ignore[arg-type]
    return asyncio.run(service.search(principal, query, k))


def test_the_query_is_embedded_and_searched_with_the_embedders_model(
    retrieval: Retrieval,
) -> None:
    embedder = FakeEmbedder(model_id="model-a")
    engine = FakeEngine()

    found = search(embedder, engine=engine, k=3)

    assert found == FOUND
    assert embedder.calls == 1
    assert engine.connections == 1
    assert retrieval.calls == [
        {
            "connection": "read",
            "principal": PRINCIPAL,
            "vector": asyncio.run(FakeEmbedder().embed_query(CANARY)),
            "model_id": "model-a",
            "k": 3,
        }
    ]


def test_a_caller_in_no_group_finds_nothing_without_an_embedding_or_a_query(
    retrieval: Retrieval,
) -> None:
    embedder = FakeEmbedder()
    engine = FakeEngine()
    nobody = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset())

    assert search(embedder, nobody, engine=engine) == []
    assert embedder.calls == 0
    assert engine.connections == 0
    assert retrieval.calls == []


@pytest.mark.parametrize(
    ("fault", "code"),
    [
        (ProviderTimeoutError(), ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), ErrorCode.PROVIDER_UNAVAILABLE),
        (ProviderError(), ErrorCode.PROVIDER_UNAVAILABLE),
        (
            ModelOutputError(usage=Usage(input_tokens=1, output_tokens=1)),
            ErrorCode.PROVIDER_UNAVAILABLE,
        ),
    ],
    ids=["timeout", "unavailable", "base class", "other subclass"],
)
def test_an_embedder_failure_is_a_provider_error_and_nothing_is_queried(
    fault: ProviderError,
    code: ErrorCode,
    retrieval: Retrieval,
    caplog: pytest.LogCaptureFixture,
) -> None:
    engine = FakeEngine()

    with caplog.at_level(logging.DEBUG), pytest.raises(DomainError) as caught:
        search(FakeEmbedder(faults=[fault]), engine=engine)

    assert caught.value.code is code
    assert caught.value.__suppress_context__
    assert engine.connections == 0
    assert retrieval.calls == []
    assert "embedding the query" in caplog.text
    assert CANARY not in caplog.text


WRONG = "the embedder returned a query vector of {} values, expected 4"
UNUSABLE = "the embedder returned a query vector that cannot be compared ({})"


@pytest.mark.parametrize(
    ("vector", "message"),
    [
        ([0.1, 0.2, 0.3], WRONG.format(3)),
        ([0.1, 0.2, 0.3, 0.4, 0.5], WRONG.format(5)),
        ([], WRONG.format(0)),
        ([0.0, 0.0, 0.0, 0.0], UNUSABLE.format("list")),
        ([0.1, float("nan"), 0.3, 0.4], UNUSABLE.format("list")),
        ([0.1, float("inf"), 0.3, 0.4], UNUSABLE.format("list")),
        ([0.1, "0.2", 0.3, 0.4], UNUSABLE.format("list")),
        ([0.1, True, 0.3, 0.4], UNUSABLE.format("list")),
        (None, UNUSABLE.format("NoneType")),
        (5, UNUSABLE.format("int")),
    ],
    ids=[
        "too short",
        "too long",
        "empty",
        "all zero",
        "nan",
        "inf",
        "string value",
        "bool value",
        "none",
        "not a list",
    ],
)
def test_a_query_vector_that_cannot_be_compared_is_a_503_and_nothing_is_queried(
    vector: Any, message: str, retrieval: Retrieval, caplog: pytest.LogCaptureFixture
) -> None:
    # Searched anyway, a vector of the wrong size would match nothing: a 200 with no results,
    # and the broken embedder would go unnoticed.
    engine = FakeEngine()

    with caplog.at_level(logging.DEBUG), pytest.raises(DomainError) as caught:
        search(ReshapingEmbedder(vector), engine=engine)

    assert caught.value.code is ErrorCode.PROVIDER_UNAVAILABLE
    assert engine.connections == 0
    assert retrieval.calls == []
    # The sizes, or the type, say what went wrong; neither can hold the query.
    logged = [
        (r.levelno, r.getMessage()) for r in caplog.records if r.name == service_module.logger.name
    ]
    assert logged == [(logging.ERROR, message)]
    assert CANARY not in caplog.text
