"""Pruning a model's vectors against a real PostgreSQL: what goes, what stays, what is refused.

As in `test_reindex.py`: the app stores vectors of A on upload, the re-index adds those of B.
"""

import asyncio
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.data.reindex import delete_vectors_of_model
from knowledge_api.services import reindex as reindex_service
from knowledge_api.services.provisioning import issue_key
from knowledge_api.services.reindex import (
    PruneRefusedError,
    PruneReport,
    ReindexError,
    prune,
    reindex,
)
from scripts import reindex as reindex_script
from tests.integration.api_helpers import bearer, run_api
from tests.integration.test_reindex import (
    FIRST,
    SECOND,
    THIRD,
    A,
    B,
    count,
    model_b,
    store,
    vectors_per_model,
)
from tests.integration.test_update import WAIT_S

TOTAL = count(FIRST) + count(SECOND)


async def two_tenants_with_both_models(client: httpx.AsyncClient, engine: AsyncEngine) -> str:
    key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
    other = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
    await store(client, key, FIRST)
    await store(client, other, SECOND)
    await reindex(engine, model_b(), batch_size=10)
    return key


def test_a_prune_deletes_one_models_vectors_in_batches_and_the_other_still_finds(
    db_settings_for: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reindex_service, "PRUNE_BATCH_SIZE", 2)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, PruneReport, PruneReport, dict[str, Any]]:
        key = await two_tenants_with_both_models(client, engine)
        first = await prune(engine, model_id=A, in_use=B)
        second = await prune(engine, model_id=A, in_use=B)
        return key, first, second, await vectors_per_model(engine)

    key, first, second, vectors = run_api(db_settings_for(), scenario)

    assert first == PruneReport(A, deleted=TOTAL, left=0)
    assert second == PruneReport(A, deleted=0, left=0)
    assert vectors == {B: (TOTAL, {16})}

    async def search(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> int:
        found = await client.post("/search", json={"query": "restart"}, headers=bearer(key))
        return len(found.json()["results"])

    assert run_api(db_settings_for(), search, fresh=False, embedder=model_b()) == count(FIRST)
    assert run_api(db_settings_for(), search, fresh=False) == 0


def test_one_batch_never_deletes_more_than_its_limit(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[int, dict[str, Any]]:
        await two_tenants_with_both_models(client, engine)
        async with engine.begin() as connection:
            deleted = await delete_vectors_of_model(connection, model_id=A, limit=2)
        return deleted, await vectors_per_model(engine)

    deleted, vectors = run_api(db_settings_for(), scenario)

    assert deleted == 2
    assert vectors == {A: (TOTAL - 2, {8}), B: (TOTAL, {16})}


def test_a_failed_prune_reports_and_keeps_the_batches_it_deleted(
    db_settings_for: Callable[..., Settings], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(reindex_service, "PRUNE_BATCH_SIZE", 2)
    calls: list[int] = []

    async def fail_on_the_second(connection: AsyncConnection, *, model_id: str, limit: int) -> int:
        calls.append(limit)
        if len(calls) == 2:
            raise ConnectionRefusedError
        return await delete_vectors_of_model(connection, model_id=model_id, limit=limit)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexError, dict[str, Any], PruneReport]:
        await two_tenants_with_both_models(client, engine)
        with monkeypatch.context() as patched:
            patched.setattr(reindex_service, "delete_vectors_of_model", fail_on_the_second)
            with pytest.raises(ReindexError) as failed:
                await prune(engine, model_id=A, in_use=B)
        after_failure = await vectors_per_model(engine)
        return failed.value, after_failure, await prune(engine, model_id=A, in_use=B)

    error, after_failure, rest = run_api(db_settings_for(), scenario)

    assert calls == [2, 2]
    assert error.report == PruneReport(A, deleted=2)
    assert error.retryable
    assert after_failure == {A: (TOTAL - 2, {8}), B: (TOTAL, {16})}
    assert rest == PruneReport(A, deleted=TOTAL - 2, left=0)


def test_the_model_in_use_and_a_model_still_needed_are_refused(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, str, dict[str, Any]]:
        key = await two_tenants_with_both_models(client, engine)
        with pytest.raises(PruneRefusedError) as in_use:
            await prune(engine, model_id=B, in_use=B)
        # Uploaded after the re-index: only A has vectors for these chunks.
        await store(client, key, THIRD)
        with pytest.raises(PruneRefusedError) as needed:
            await prune(engine, model_id=A, in_use=B)
        return str(in_use.value), str(needed.value), await vectors_per_model(engine)

    in_use, needed, vectors = run_api(db_settings_for(), scenario)

    assert in_use == f"{B} is the model EMBEDDER names"
    assert needed.startswith(f"{count(THIRD)} chunk(s) have no vector for {B}")
    assert vectors == {A: (TOTAL + count(THIRD), {8}), B: (TOTAL, {16})}


@pytest.mark.parametrize("delete_commits", [True, False], ids=["commits", "rolls back"])
def test_a_delete_in_progress_is_not_waited_for(
    delete_commits: bool, db_settings_for: Callable[..., Settings]
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[PruneReport, PruneReport, dict[str, Any]]:
        await two_tenants_with_both_models(client, engine)
        async with engine.connect() as deleting:
            transaction = await deleting.begin()
            await deleting.execute(
                text("DELETE FROM documents WHERE content = :content"), {"content": SECOND}
            )
            during = await asyncio.wait_for(prune(engine, model_id=A, in_use=B), WAIT_S)
            await (transaction.commit() if delete_commits else transaction.rollback())
        after = await prune(engine, model_id=A, in_use=B)
        return during, after, await vectors_per_model(engine)

    during, after, vectors = run_api(db_settings_for(), scenario)

    assert during == PruneReport(A, deleted=count(FIRST), left=count(SECOND))
    assert after == PruneReport(A, deleted=0 if delete_commits else count(SECOND), left=0)
    assert vectors == {B: (count(FIRST) if delete_commits else TOTAL, {16})}


def test_the_script_prunes_and_exits_by_outcome(
    db_settings_for: Callable[..., Settings],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        await two_tenants_with_both_models(client, engine)

    async def delete_none(*args: object, **kwargs: object) -> int:
        return 0

    settings = db_settings_for()
    run_api(settings, scenario)

    with monkeypatch.context() as patched:
        patched.setattr(reindex_service, "delete_vectors_of_model", delete_none)
        incomplete = reindex_script.main(["--prune", A], settings, model_b())
    first = capsys.readouterr()
    complete = reindex_script.main(["--prune", A], settings, model_b())
    second = capsys.readouterr()

    assert incomplete == reindex_script.EXIT_INCOMPLETE
    assert first.out == f"model {A} | deleted 0 | left {TOTAL}\n"
    keeping = f"prune {A}: keeping the vectors of {B}, the model EMBEDDER names\n"
    assert first.err == f"{keeping}incomplete: {TOTAL} vector(s) still there; run it again\n"
    assert complete == reindex_script.EXIT_OK
    assert second.out == f"model {A} | deleted {TOTAL} | left 0\n"
    assert second.err == f"{keeping}prune {A}: {TOTAL} deleted so far\n"


def test_a_prune_that_finds_nothing_says_so(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        await two_tenants_with_both_models(client, engine)

    settings = db_settings_for()
    run_api(settings, scenario)

    # A mistyped id. Not an error: repeating a finished prune looks the same.
    exit_code = reindex_script.main(["--prune", "fake-embedder-1"], settings, model_b())
    printed = capsys.readouterr()

    assert exit_code == reindex_script.EXIT_OK
    assert printed.out == "model fake-embedder-1 | deleted 0 | left 0\n"
    assert "no vectors are stored for fake-embedder-1: check the id" in printed.err
