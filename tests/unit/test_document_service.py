"""What the document service decides before it needs a database."""

import asyncio
from uuid import uuid4

import pytest

from knowledge_api.config import Settings
from knowledge_api.data.engine import make_engine
from knowledge_api.domain.documents import NewDocument
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.services.documents import DocumentService
from tests.api.helpers import NO_DATABASE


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
            await DocumentService(engine).create(principal, document(group_slugs))
        finally:
            await engine.dispose()

    with pytest.raises(DomainError) as caught:
        asyncio.run(create())

    assert caught.value.code is ErrorCode.UNKNOWN_GROUP
