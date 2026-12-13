"""The upload's order of steps, with the data layer replaced: what is checked twice, and why.

Between the read-only check and the write transaction the embedder runs, outside any transaction.
Another upload can store the same bytes, or the caller can leave a group, in that time: the write
transaction must see that and store nothing.
"""

import asyncio
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID, uuid4

import pytest

from knowledge_api.domain.documents import NewDocument, StoredDocument
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services import documents as service_module
from knowledge_api.services.documents import DocumentService

GROUP = uuid4()
EXISTING = uuid4()
PRINCIPAL = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({GROUP}))
DOCUMENT = NewDocument(
    title="Runbook",
    media_type="text/markdown",
    group_slugs=frozenset({"staff"}),
    content="# Runbook\n\nRestart the worker.\n\n## More\n\nText.\n",
    checksum_sha256="a" * 64,
    byte_size=45,
)


class Script:
    """What the stubbed queries answer, call by call, and what was written."""

    def __init__(self, groups: Sequence[list[UUID]], duplicates: Sequence[UUID | None]) -> None:
        self.groups = list(groups)
        self.duplicates = list(duplicates)
        # Entering and leaving each connection block, and each embedder call, in order.
        self.events: list[str] = []
        self.written: list[str] = []


class FakeEngine:
    def __init__(self, script: Script) -> None:
        self.script = script

    @asynccontextmanager
    async def connect(self) -> AsyncIterator[str]:
        self.script.events.append("read")
        yield "read"
        self.script.events.append("/read")

    @asynccontextmanager
    async def begin(self) -> AsyncIterator[str]:
        self.script.events.append("write")
        yield "write"
        self.script.events.append("/write")


class RecordingEmbedder(FakeEmbedder):
    def __init__(self, script: Script) -> None:
        super().__init__()
        self.script = script

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.script.events.append("embed")
        return await super().embed_documents(texts)


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Script:
    current = Script(groups=[], duplicates=[])

    async def own_groups(connection: str, principal: Principal, slugs: Any) -> list[UUID]:
        return current.groups.pop(0)

    async def duplicate(connection: str, *args: Any) -> UUID | None:
        return current.duplicates.pop(0)

    async def insert_document(connection: str, *args: Any) -> tuple[UUID, int]:
        assert connection == "write"
        current.written.append("document")
        return uuid4(), 1

    async def insert_chunks(connection: str, **kwargs: Any) -> None:
        assert connection == "write"
        current.written.append(f"{len(kwargs['chunks'])} chunks")

    monkeypatch.setattr(service_module, "select_own_group_ids", own_groups)
    monkeypatch.setattr(service_module, "select_shared_duplicate", duplicate)
    monkeypatch.setattr(service_module, "insert_document", insert_document)
    monkeypatch.setattr(service_module, "insert_chunks", insert_chunks)
    return current


def create(script: Script, embedder: FakeEmbedder) -> StoredDocument:
    service = DocumentService(
        FakeEngine(script),  # type: ignore[arg-type]
        embedder,
        chunk_max_chars=1500,
        max_chunks_per_document=200,
    )
    return asyncio.run(service.create(PRINCIPAL, DOCUMENT))


def test_a_new_document_is_checked_embedded_then_checked_again_and_written(
    script: Script,
) -> None:
    script.groups, script.duplicates = [[GROUP], [GROUP]], [None, None]

    stored = create(script, RecordingEmbedder(script))

    assert stored.created is True
    # The embedder runs between the two blocks, inside neither: no connection is held meanwhile.
    assert script.events == ["read", "/read", "embed", "write", "/write"]
    assert script.written == ["document", "2 chunks"]


def test_a_copy_stored_while_embedding_is_returned_and_nothing_is_written(
    script: Script,
) -> None:
    script.groups, script.duplicates = [[GROUP], [GROUP]], [None, EXISTING]

    stored = create(script, FakeEmbedder())

    assert stored == StoredDocument(id=EXISTING, created=False)
    assert script.written == []


def test_a_group_left_while_embedding_is_an_unknown_group_and_nothing_is_written(
    script: Script,
) -> None:
    script.groups, script.duplicates = [[GROUP], []], [None]

    with pytest.raises(DomainError) as caught:
        create(script, FakeEmbedder())

    assert caught.value.code is ErrorCode.UNKNOWN_GROUP
    assert script.written == []


def test_a_copy_found_first_ends_the_upload_before_embedding(script: Script) -> None:
    script.groups, script.duplicates = [[GROUP]], [EXISTING]
    embedder = FakeEmbedder()

    stored = create(script, embedder)

    assert stored == StoredDocument(id=EXISTING, created=False)
    assert script.events == ["read", "/read"]
    assert embedder.calls == 0
