"""Loading the eval corpus: the committed corpus, the test database, a fake embedder (P5 S2)."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.inventory import select_document_inventory
from knowledge_api.domain.documents import (
    NewDocument,
    StoredDocument,
    new_document,
    parse_upload_headers,
)
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.eval.corpus import check_corpus
from knowledge_api.eval.loading import (
    LOADER_PRINCIPAL,
    LoadError,
    caller_principal_name,
    tenant_groups,
)
from knowledge_api.eval.schema import GoldenSet, parse_golden_set
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services.documents import DocumentService
from knowledge_api.services.eval_load import (
    LoadReport,
    load_eval_corpus,
    prepare_corpus,
    verify_eval_database,
)
from knowledge_api.services.provisioning import provision_principal
from tests.integration.conftest import run_with_engine
from tests.migration_helpers import migrate

CORPUS = Path(__file__).resolve().parents[2] / "eval" / "corpus"
TABLES = (
    "tenants",
    "groups",
    "principals",
    "principal_groups",
    "api_keys",
    "documents",
    "document_groups",
    "chunks",
    "chunk_embeddings",
)
CAP = 1000
MAX_CHUNKS = 200


def golden(*callers: tuple[str, list[str]]) -> GoldenSet:
    cases = [
        {
            "id": f"unans-{number}",
            "category": "unanswerable",
            "caller": {"tenant": tenant, "groups": groups},
            "question": "Q?",
        }
        for number, (tenant, groups) in enumerate(callers)
    ]
    return parse_golden_set(
        "".join(json.dumps(line) + "\n" for line in [{"dataset_version": 1}, *cases])
    )


CALLERS = golden(
    ("banking", ["all"]),
    ("banking", ["all", "security"]),
    ("platform", ["oncall"]),
)


async def fresh(engine: AsyncEngine) -> None:
    await migrate(engine, "down", "base")
    await migrate(engine, "up", "head")


async def counts(engine: AsyncEngine) -> dict[str, int]:
    async with engine.connect() as connection:
        return {
            table: int(
                (await connection.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one()
            )
            for table in TABLES
        }


async def load(
    engine: AsyncEngine,
    *,
    embedder: FakeEmbedder | None = None,
    golden_set: GoldenSet = CALLERS,
    cap: int = CAP,
    max_chunks: int = MAX_CHUNKS,
) -> LoadReport:
    return await load_eval_corpus(
        engine,
        embedder if embedder is not None else FakeEmbedder(),
        prepare_corpus(CORPUS, golden_set),
        chunk_max_chars=cap,
        max_chunks_per_document=max_chunks,
    )


@pytest.fixture
def settings(db_settings_for: Callable[..., Settings]) -> Settings:
    return db_settings_for()


def test_the_corpus_loads_once_and_a_second_load_adds_no_row(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        first = await load(engine)
        after_first = await counts(engine)
        second = await load(engine)

        manifest = check_corpus(CORPUS)
        documents = len(manifest.entries)
        assert (first.stored, first.present, first.callers) == (documents, 0, 3)
        assert (second.stored, second.present) == (0, documents)
        assert await counts(engine) == after_first
        # One loader per tenant and the three callers; no API key for any of them.
        assert after_first["principals"] == len(tenant_groups(manifest)) + 3
        assert after_first["documents"] == documents
        assert after_first["api_keys"] == 0

    run_with_engine(settings, body)


def test_each_document_is_stored_for_the_groups_the_manifest_names(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)
        async with engine.connect() as connection:
            inventory = await select_document_inventory(connection)

        expected = {e.path: (e.tenant, e.groups) for e in check_corpus(CORPUS).entries}
        assert {doc.title: (doc.tenant, doc.groups) for doc in inventory} == expected

    run_with_engine(settings, body)


def test_each_caller_is_in_exactly_its_groups(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT t.slug AS tenant, p.name, array_agg(g.slug ORDER BY g.slug) AS groups "
                    "FROM principals p JOIN tenants t ON t.id = p.tenant_id "
                    "JOIN principal_groups pg ON pg.principal_id = p.id "
                    "JOIN groups g ON g.id = pg.group_id GROUP BY t.slug, p.name"
                )
            )
            members = {(row.tenant, row.name): tuple(row.groups) for row in rows}

        assert members == {
            ("banking", LOADER_PRINCIPAL): ("all", "security"),
            ("platform", LOADER_PRINCIPAL): ("all", "oncall"),
            ("banking", caller_principal_name(["all"])): ("all",),
            ("banking", caller_principal_name(["all", "security"])): ("all", "security"),
            # Not in `all`: a caller is in exactly the groups its golden case names.
            ("platform", caller_principal_name(["oncall"])): ("oncall",),
        }

    run_with_engine(settings, body)


async def refused(engine: AsyncEngine, message: str, **kwargs: Any) -> None:
    """The load fails with `message` and the database is as it was."""
    before = await counts(engine)
    with pytest.raises(LoadError, match=message):
        await load(engine, **kwargs)
    assert await counts(engine) == before


def test_a_database_loaded_with_another_chunk_cap_is_refused(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine, cap=CAP)

        await refused(
            engine, r"stored chunk boundaries differ from chunking at CHUNK_MAX_CHARS=500", cap=500
        )

    run_with_engine(settings, body)


def test_a_database_embedded_by_another_model_is_refused(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)

        await refused(
            engine,
            r"stored without vectors from other-model",
            embedder=FakeEmbedder(model_id="other-model"),
        )

    run_with_engine(settings, body)


def test_a_database_holding_a_document_the_manifest_does_not_list_is_refused(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        loader = await provision_principal(
            engine, tenant="banking", principal=LOADER_PRINCIPAL, groups=["all"]
        )
        service = DocumentService(
            engine, FakeEmbedder(), chunk_max_chars=CAP, max_chunks_per_document=MAX_CHUNKS
        )
        headers = parse_upload_headers(content_type="text/markdown", title="old.md", groups="all")
        await service.create(loader, new_document(headers, b"# Old\n\nAn earlier version.\n"))

        await refused(engine, r"banking: a stored document is not in the manifest \(old\.md\)")

    run_with_engine(settings, body)


def test_a_database_not_migrated_is_refused(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await migrate(engine, "down", "base")
        try:
            with pytest.raises(LoadError, match=r"not at revision \d+: run `make eval-db`"):
                await load(engine)
        finally:
            await migrate(engine, "up", "head")

    run_with_engine(settings, body)


def test_a_caller_of_an_unknown_group_is_refused_before_anything_is_stored(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        await refused(
            engine,
            "a golden caller of banking names group oncall, unknown there",
            golden_set=golden(("banking", ["oncall"])),
        )
        assert set((await counts(engine)).values()) == {0}

    run_with_engine(settings, body)


def test_an_upload_the_service_refuses_stops_the_load_naming_the_path(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        with pytest.raises(LoadError, match=r"\.md: the upload failed \(too_many_chunks\)"):
            await load(engine, max_chunks=1)

    run_with_engine(settings, body)


def test_a_principal_is_provisioned_in_exactly_its_groups_and_again_unchanged(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        first = await provision_principal(engine, tenant="acme", principal="bob", groups=["board"])
        again = await provision_principal(engine, tenant="acme", principal="bob", groups=["board"])
        wider = await provision_principal(engine, tenant="acme", principal="bob", groups=["staff"])

        assert first == again
        assert len(first.group_ids) == 1
        # Earlier groups are kept and reported, so a caller can see the difference.
        assert first.group_ids < wider.group_ids
        assert len(wider.group_ids) == 2

    run_with_engine(settings, body)


def test_a_caller_principal_in_more_groups_than_its_name_says_is_refused(
    settings: Settings,
) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        # As if edited by hand: the `all` caller also joined `security`.
        await provision_principal(
            engine, tenant="banking", principal=caller_principal_name(["all"]), groups=["security"]
        )

        name = caller_principal_name(["all"])
        with pytest.raises(LoadError, match=f"banking: caller principal {name} is in other groups"):
            await load(engine)

    run_with_engine(settings, body)


def test_a_document_the_service_did_not_store_fails_the_final_check(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_create = DocumentService.create

    async def skip_one(
        self: DocumentService, principal: Principal, document: NewDocument
    ) -> StoredDocument:
        if document.title.endswith("card-dispute-faq.md"):
            return StoredDocument(id=uuid4(), created=False)
        return await real_create(self, principal, document)

    monkeypatch.setattr(DocumentService, "create", skip_one)

    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        with pytest.raises(
            LoadError, match=r"card-dispute-faq\.md: not stored \(1 documents missing"
        ):
            await load(engine)

    run_with_engine(settings, body)


def test_a_document_stored_with_other_chunking_during_the_load_fails_the_final_check(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_create = DocumentService.create
    odd_one = check_corpus(CORPUS).entries[-1].path

    async def other_cap_for_one(
        self: DocumentService, principal: Principal, document: NewDocument
    ) -> StoredDocument:
        if document.title == odd_one:
            other = DocumentService(
                self._engine, FakeEmbedder(), chunk_max_chars=300, max_chunks_per_document=200
            )
            return await real_create(other, principal, document)
        return await real_create(self, principal, document)

    monkeypatch.setattr(DocumentService, "create", other_cap_for_one)

    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)

        with pytest.raises(LoadError, match="stored chunk boundaries differ"):
            await load(engine)

    run_with_engine(settings, body)


def test_a_load_that_failed_part_way_is_not_verified_and_loading_again_completes_it(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_create = DocumentService.create
    entries = check_corpus(CORPUS).entries
    failing = entries[10].path

    async def fail_once(
        self: DocumentService, principal: Principal, document: NewDocument
    ) -> StoredDocument:
        if document.title == failing:
            raise DomainError(ErrorCode.PROVIDER_TIMEOUT)
        return await real_create(self, principal, document)

    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)
        clean = await counts(engine)

        await fresh(engine)
        with monkeypatch.context() as patch:
            patch.setattr(DocumentService, "create", fail_once)
            with pytest.raises(LoadError, match=r"the upload failed \(provider_timeout\)"):
                await load(engine)
        # What the harness calls before a run: a partial load is never measured.
        with pytest.raises(LoadError, match=r"not stored \(48 documents missing\)"):
            await verify_eval_database(
                engine,
                prepare_corpus(CORPUS, CALLERS),
                chunk_max_chars=CAP,
                model_id=FakeEmbedder().model_id,
            )

        resumed = await load(engine)

        assert (resumed.stored, resumed.present) == (len(entries) - 10, 10)
        assert await counts(engine) == clean

    run_with_engine(settings, body)


def test_a_verified_database_gives_each_callers_principal(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)

        principals = await verify_eval_database(
            engine,
            prepare_corpus(CORPUS, CALLERS),
            chunk_max_chars=CAP,
            model_id=FakeEmbedder().model_id,
        )

        assert set(principals) == {
            ("banking", ("all",)),
            ("banking", ("all", "security")),
            ("platform", ("oncall",)),
        }
        assert len(principals[("banking", ("all", "security"))].group_ids) == 2

    run_with_engine(settings, body)


def test_a_caller_the_load_did_not_provision_fails_verification(settings: Settings) -> None:
    async def body(engine: AsyncEngine) -> None:
        await fresh(engine)
        await load(engine)
        more_callers = golden(("banking", ["all"]), ("banking", ["security"]))

        name = caller_principal_name(["security"])
        with pytest.raises(LoadError, match=f"banking: caller principal {name} is missing"):
            await verify_eval_database(
                engine,
                prepare_corpus(CORPUS, more_callers),
                chunk_max_chars=CAP,
                model_id=FakeEmbedder().model_id,
            )

    run_with_engine(settings, body)
