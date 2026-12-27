"""What the document service decides before it needs a database."""

import asyncio
from typing import cast
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.documents import select_shared_duplicate
from knowledge_api.data.engine import make_engine
from knowledge_api.domain.documents import (
    NewDocument,
    document_replacement,
    parse_replacement_headers,
)
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services.documents import DocumentService
from tests.api.helpers import NO_DATABASE


def test_a_duplicate_is_never_looked_up_among_no_groups() -> None:
    # No groups would match every document of the tenant. Refused before any statement, so
    # the connection is never used.
    principal = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset({uuid4()}))

    with pytest.raises(ValueError, match="at least one group"):
        asyncio.run(select_shared_duplicate(cast(AsyncConnection, None), principal, "a" * 64, []))


def make_service(engine: AsyncEngine) -> DocumentService:
    return DocumentService(
        engine, FakeEmbedder(), chunk_max_chars=1500, max_chunks_per_document=200
    )


def document(group_slugs: frozenset[str]) -> NewDocument:
    return NewDocument(
        title="Runbook",
        media_type="text/markdown",
        group_slugs=group_slugs,
        content="# Runbook\n",
        checksum_sha256="a" * 64,
        byte_size=10,
    )


@pytest.mark.parametrize(
    ("group_ids", "group_slugs"),
    [
        (frozenset(), frozenset({"staff"})),
        (frozenset({uuid4()}), frozenset()),
        (frozenset(), frozenset()),
    ],
    ids=["caller has no groups", "no group named", "neither"],
)
def test_no_groups_to_share_with_is_an_unknown_group_without_a_query(
    group_ids: frozenset[object], group_slugs: frozenset[str]
) -> None:
    # The database cannot be reached: an unknown_group here, not a connection error, shows
    # that none was attempted.
    principal = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=group_ids)  # type: ignore[arg-type]

    async def create() -> None:
        engine = make_engine(Settings(_env_file=None, database_url=NO_DATABASE))
        try:
            await make_service(engine).create(principal, document(group_slugs))
        finally:
            await engine.dispose()

    with pytest.raises(DomainError) as caught:
        asyncio.run(create())

    assert caught.value.code is ErrorCode.UNKNOWN_GROUP


def test_a_principal_in_no_group_reads_and_deletes_nothing_without_a_query() -> None:
    # The database cannot be reached: answers, not connection errors, show none was attempted.
    principal = Principal(id=uuid4(), tenant_id=uuid4(), group_ids=frozenset())

    replacement = document_replacement(
        parse_replacement_headers(content_type="text/markdown", title="Runbook"), b"# Runbook\n"
    )

    async def calls() -> tuple[object, ErrorCode, ErrorCode, ErrorCode]:
        engine = make_engine(Settings(_env_file=None, database_url=NO_DATABASE))
        service = make_service(engine)
        try:
            listed = await service.list_readable(principal, 50)
            with pytest.raises(DomainError) as read:
                await service.get(principal, uuid4())
            with pytest.raises(DomainError) as deleted:
                await service.delete(principal, uuid4())
            with pytest.raises(DomainError) as updated:
                await service.update(principal, uuid4(), replacement)
            return listed, read.value.code, deleted.value.code, updated.value.code
        finally:
            await engine.dispose()

    assert asyncio.run(calls()) == (
        [],
        ErrorCode.NOT_FOUND,
        ErrorCode.NOT_FOUND,
        ErrorCode.NOT_FOUND,
    )
