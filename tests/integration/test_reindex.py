"""The re-index against a real PostgreSQL: which chunks get a vector, and what a run survives.

The app stores vectors of the fake embedder A (`fake-embedder-v1`, 8 dimensions) on upload; the
re-index adds those of a second fake, B, with 16. No real embedder runs here.
"""

import asyncio
import json
from collections.abc import Callable, Sequence
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import SecretStr
from sqlalchemy import make_url, text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.providers.errors import ProviderTimeoutError, ProviderUnavailableError
from knowledge_api.providers.fakes import FakeEmbedder
from knowledge_api.services import reindex as reindex_service
from knowledge_api.services.provisioning import issue_key
from knowledge_api.services.reindex import ReindexError, ReindexReport, reindex
from scripts import reindex as reindex_script
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api
from tests.integration.test_documents_read import upload
from tests.integration.test_update import WAIT_S

A = "fake-embedder-v1"
B = "fake-embedder-b"
CANARY = "CANARY-reindex-doc-71d3"
FIRST = f"# Runbook\n\n## Restart\n\nStop the worker. {CANARY}\n\n## Rotate\n\nRotate keys.\n"
SECOND = "# Handbook\n\n## Holidays\n\nThe office closes on public holidays.\n"
THIRD = "# Notes\n\n## Later\n\nUploaded between two runs.\n"


def count(content: str) -> int:
    return len(chunk_document(content, "text/markdown"))


def model_b(**kwargs: Any) -> FakeEmbedder:
    return FakeEmbedder(model_id=B, dimension=16, **kwargs)


async def vectors_per_model(engine: AsyncEngine) -> dict[str, tuple[int, set[int]]]:
    """Per model: how many vectors, and their sizes."""
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT embedding_model_id, count(*), array_agg(DISTINCT vector_dims(embedding)) "
                "FROM chunk_embeddings GROUP BY embedding_model_id"
            )
        )
        return {str(row[0]): (int(row[1]), set(row[2])) for row in rows}


async def assert_every_vector_is_its_own_texts(engine: AsyncEngine) -> None:
    """A vector stored for another chunk would leave nothing missing, and search wrong."""
    async with engine.connect() as connection:
        rows = await connection.execute(
            text(
                "SELECT c.text, CAST(e.embedding AS text) FROM chunks c "
                "JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.embedding_model_id = :model"
            ),
            {"model": B},
        )
        stored = [(str(row[0]), json.loads(row[1])) for row in rows]
    assert stored
    expected = await model_b().embed_documents([chunk_text for chunk_text, _ in stored])
    for (_, vector), own in zip(stored, expected, strict=True):
        assert vector == pytest.approx(own, abs=1e-6)


async def store(client: httpx.AsyncClient, key: str, content: str) -> str:
    return await upload(client, key, body=content.encode(), title="Doc")


class FailingOnCall(FakeEmbedder):
    """Embeds as B, except that call number `fail_on` raises."""

    def __init__(self, fail_on: int) -> None:
        super().__init__(model_id=B, dimension=16)
        self.fail_on = fail_on

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if self.calls + 1 == self.fail_on:
            self.calls += 1
            raise ProviderUnavailableError()
        return await super().embed_documents(texts)


def test_a_run_embeds_exactly_the_missing_chunks_and_a_second_run_none(
    db_settings_for: Callable[..., Settings],
) -> None:
    embedder = model_b()

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexReport, ReindexReport, dict[str, Any], int]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        other = await issue_key(engine, tenant="other", principal="carol", groups=["staff"])
        await store(client, key, FIRST)
        await store(client, other, SECOND)
        first = await reindex(engine, embedder, batch_size=2)
        calls = embedder.calls
        second = await reindex(engine, embedder, batch_size=2)
        assert embedder.calls == calls  # nothing missing: no embedding call at all
        await assert_every_vector_is_its_own_texts(engine)
        return first, second, await vectors_per_model(engine), embedder.texts_embedded

    first, second, vectors, embedded = run_api(db_settings_for(), scenario)

    total = count(FIRST) + count(SECOND)
    # Every tenant's chunks, each once, beside the vectors they already had.
    assert first == ReindexReport(B, embedded=total, stored=total, left=0)
    assert second == ReindexReport(B, embedded=0, stored=0, left=0)
    assert embedded == total
    assert vectors == {A: (total, {8}), B: (total, {16})}


def test_a_chunk_uploaded_between_runs_is_embedded_by_the_next(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexReport, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)
        await reindex(engine, model_b(), batch_size=10)
        await store(client, key, THIRD)
        return await reindex(engine, model_b(), batch_size=10), await vectors_per_model(engine)

    report, vectors = run_api(db_settings_for(), scenario)

    assert report == ReindexReport(B, embedded=count(THIRD), stored=count(THIRD), left=0)
    total = count(FIRST) + count(THIRD)
    assert vectors == {A: (total, {8}), B: (total, {16})}


def test_a_failed_run_keeps_the_batches_it_stored_and_the_next_run_does_the_rest(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexError, dict[str, Any], ReindexReport]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)
        with pytest.raises(ReindexError) as failed:
            await reindex(engine, FailingOnCall(fail_on=2), batch_size=1)
        after_failure = await vectors_per_model(engine)
        return failed.value, after_failure, await reindex(engine, model_b(), batch_size=1)

    error, after_failure, report = run_api(db_settings_for(), scenario)

    assert str(error) == "embedding failed (ProviderUnavailableError)"
    assert error.retryable
    assert error.report == ReindexReport(B, embedded=1, stored=1)
    assert after_failure[B] == (1, {16})
    rest = count(FIRST) - 1
    assert report == ReindexReport(B, embedded=rest, stored=rest, left=0)


@pytest.mark.parametrize(
    ("returned", "reason"),
    [
        (lambda texts: [[1.0] * 16 for _ in texts][1:], "wrong number or size"),
        (lambda texts: [[1.0] * 8 for _ in texts], "wrong number or size"),
        (lambda texts: [[0.0] * 16 for _ in texts], "cannot be stored"),
    ],
    ids=["one vector too few", "the wrong size", "all zeros"],
)
def test_vectors_that_cannot_be_right_store_nothing(
    returned: Callable[[Sequence[str]], list[list[float]]],
    reason: str,
    db_settings_for: Callable[..., Settings],
) -> None:
    class Broken(FakeEmbedder):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            return returned(texts)

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexError, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)
        with pytest.raises(ReindexError) as failed:
            await reindex(engine, Broken(model_id=B, dimension=16), batch_size=10)
        return failed.value, await vectors_per_model(engine)

    error, vectors = run_api(db_settings_for(), scenario)

    assert reason in str(error)
    assert not error.retryable
    assert error.report == ReindexReport(B, embedded=0, stored=0)
    assert B not in vectors


def test_a_chunk_deleted_while_its_batch_is_embedded_gets_no_vector(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexReport, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await store(client, key, FIRST)

        class DeletingFirst(FakeEmbedder):
            async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
                deleted = await client.delete(f"/documents/{document_id}", headers=bearer(key))
                assert deleted.status_code == 204
                return await super().embed_documents(texts)

        report = await reindex(engine, DeletingFirst(model_id=B, dimension=16), batch_size=10)
        return report, await vectors_per_model(engine)

    report, vectors = run_api(db_settings_for(), scenario)

    assert report == ReindexReport(B, embedded=count(FIRST), stored=0, left=0)
    assert vectors == {}


def test_a_vector_another_run_stored_meanwhile_is_kept(
    db_settings_for: Callable[..., Settings],
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexReport, ReindexReport, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)
        other_runs: list[ReindexReport] = []

        class Overtaken(FakeEmbedder):
            async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
                other_runs.append(await reindex(engine, model_b(), batch_size=10))
                return await super().embed_documents(texts)

        report = await reindex(engine, Overtaken(model_id=B, dimension=16), batch_size=10)
        return report, other_runs[0], await vectors_per_model(engine)

    report, other, vectors = run_api(db_settings_for(), scenario)

    total = count(FIRST)
    assert other == ReindexReport(B, embedded=total, stored=total, left=0)
    assert report == ReindexReport(B, embedded=total, stored=0, left=0)
    assert vectors == {A: (total, {8}), B: (total, {16})}


@pytest.mark.parametrize("delete_commits", [True, False], ids=["commits", "rolls back"])
def test_a_delete_in_progress_is_not_waited_for_and_the_next_run_settles_it(
    delete_commits: bool, db_settings_for: Callable[..., Settings]
) -> None:
    # The delete is open, not committed, for the whole first run: its chunks are left out and
    # counted as left, the other document's are stored, and the run ends without waiting.
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[ReindexReport, ReindexReport, dict[str, Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        first = await store(client, key, FIRST)
        await store(client, key, SECOND)
        async with engine.connect() as deleting:
            transaction = await deleting.begin()
            await deleting.execute(
                text("DELETE FROM documents WHERE id = CAST(:id AS uuid)"), {"id": first}
            )
            during = await asyncio.wait_for(reindex(engine, model_b(), batch_size=10), WAIT_S)
            await (transaction.commit() if delete_commits else transaction.rollback())
        after = await reindex(engine, model_b(), batch_size=10)
        return during, after, await vectors_per_model(engine)

    during, after, vectors = run_api(db_settings_for(), scenario)

    deleted, other = count(FIRST), count(SECOND)
    assert during == ReindexReport(B, embedded=deleted + other, stored=other, left=deleted)
    back = 0 if delete_commits else deleted
    assert after == ReindexReport(B, embedded=back, stored=back, left=0)
    assert vectors == {A: (other + back, {8}), B: (other + back, {16})}


def test_a_search_reads_only_the_vectors_of_the_model_in_use(
    db_settings_for: Callable[..., Settings],
) -> None:
    question = chunk_document(THIRD, "text/markdown")[-1].text

    async def with_a(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, dict[str, str], list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        ids = {"first": await store(client, key, FIRST)}
        await reindex(engine, model_b(), batch_size=10)
        # Uploaded after the re-index: a vector for A, none for B.
        ids["third"] = await store(client, key, THIRD)
        found = await client.post("/search", json={"query": question}, headers=bearer(key))
        return key, ids, [r["document_id"] for r in found.json()["results"]]

    key, ids, found_with_a = run_api(db_settings_for(), with_a)

    async def with_b(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> Any:
        found = await client.post("/search", json={"query": question}, headers=bearer(key))
        return found.json()["results"]

    found_with_b = run_api(db_settings_for(), with_b, fresh=False, embedder=model_b())

    # With A, both documents, the new one first; with B, only the one B has vectors for.
    assert found_with_a[0] == ids["third"]
    assert set(found_with_a) == {ids["first"], ids["third"]}
    assert {r["document_id"] for r in found_with_b} == {ids["first"]}
    assert len(found_with_b) == count(FIRST)


def test_only_counts_are_logged(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> ReindexReport:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)
        return await reindex(engine, model_b(), batch_size=10)

    with capturing_all_logs(caplog) as rows:
        report = run_api(db_settings_for(), scenario)

    # The chunk text came back in a result row, so SQLAlchemy did try to log it.
    assert any(CANARY in row for row in rows)
    logged = captured_log_text(caplog)
    assert "FROM chunks c WHERE c.id >" in logged
    assert f"re-index {B}: {report.embedded} embedded, {report.stored} stored so far" in logged
    assert CANARY not in logged
    assert "Stop the worker" not in logged


def test_the_script_prints_counts_and_exits_by_outcome(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)

    settings = db_settings_for()
    run_api(settings, scenario)

    stopped = reindex_script.main(["--batch-size", "1"], settings, FailingOnCall(fail_on=2))
    first = capsys.readouterr()
    done = reindex_script.main([], settings, model_b())
    second = capsys.readouterr()

    assert stopped == reindex_script.EXIT_STOPPED
    assert first.out == ""
    assert first.err == (
        f"re-index {B}: started\n"
        f"re-index {B}: 1 embedded, 1 stored so far\n"
        "stopped: embedding failed (ProviderUnavailableError); "
        f"model {B} | embedded 1 | stored 1; run it again\n"
    )
    assert done == reindex_script.EXIT_OK
    left = count(FIRST) - 1
    assert second.out == f"model {B} | embedded {left} | stored {left} | left 0\n"
    assert CANARY not in first.err + second.out + second.err


def test_the_script_says_when_chunks_were_left_out(
    db_settings_for: Callable[..., Settings],
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)

    async def store_none(*args: object, **kwargs: object) -> int:
        return 0

    settings = db_settings_for()
    run_api(settings, scenario)
    monkeypatch.setattr(reindex_service, "insert_missing_vectors", store_none)

    exit_code = reindex_script.main([], settings, model_b())
    printed = capsys.readouterr()

    total = count(FIRST)
    assert exit_code == reindex_script.EXIT_INCOMPLETE
    assert printed.out == f"model {B} | embedded {total} | stored 0 | left {total}\n"
    assert printed.err.endswith(f"incomplete: {total} still without a vector; run it again\n")


def test_an_embedder_timeout_does_not_say_run_it_again(
    db_settings_for: Callable[..., Settings], capsys: pytest.CaptureFixture[str]
) -> None:
    # The next run would start with the same batch and meet the same limit.
    class TooSlow(FakeEmbedder):
        async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
            raise ProviderTimeoutError()

    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await store(client, key, FIRST)

    settings = db_settings_for()
    run_api(settings, scenario)

    exit_code = reindex_script.main([], settings, TooSlow(model_id=B, dimension=16))
    printed = capsys.readouterr()

    assert exit_code == reindex_script.EXIT_STOPPED
    assert "embedding failed (ProviderTimeoutError)" in printed.err
    assert "EMBED_TIMEOUT_S" in printed.err
    assert "; run it again" not in printed.err


def test_a_failure_a_rerun_cannot_fix_does_not_say_run_it_again(
    db_settings_for: Callable[..., Settings],
    test_database_url: SecretStr,
    capsys: pytest.CaptureFixture[str],
) -> None:
    absent = make_url(test_database_url.get_secret_value()).set(database="absent_reindex_test")
    settings = db_settings_for(database_url=SecretStr(absent.render_as_string(hide_password=False)))

    exit_code = reindex_script.main([], settings, model_b())
    printed = capsys.readouterr()

    assert exit_code == reindex_script.EXIT_STOPPED
    assert ":3D000)" in printed.err
    assert "fix the cause before running it again" in printed.err
    assert "; run it again" not in printed.err


@pytest.mark.parametrize("value", ["0", "-1", "1.5", "x", ""])
def test_the_script_refuses_a_batch_size_that_is_not_a_positive_whole_number(
    value: str, db_settings_for: Callable[..., Settings]
) -> None:
    with pytest.raises(SystemExit) as refused:
        reindex_script.main(["--batch-size", value], db_settings_for(), model_b())
    assert refused.value.code == 2
