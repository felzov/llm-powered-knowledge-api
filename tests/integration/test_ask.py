"""The ask service against a real PostgreSQL: what the model is shown, and the `query_log` row.

The embedder returns one fixed vector for any question and the model is the scripted fake, so
these tests prove the path (authorization, the row written, nothing private stored), not answer
quality. Every scenario starts from freshly migrated, empty tables.
"""

from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.answers import Answered
from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.cost import TokenPrices
from knowledge_api.domain.errors import DomainError, ErrorCode
from knowledge_api.domain.principal import Principal
from knowledge_api.domain.prompt import PROMPT_VERSION
from knowledge_api.providers.fakes import FakeAnswerModel
from knowledge_api.providers.protocols import ModelOutput, ModelReply, StopReason, Usage
from knowledge_api.services.ask import AskService
from knowledge_api.services.budget import BudgetedAnswerModel
from tests.integration.conftest import run_with_engine
from tests.integration.test_chunk_schema import MODEL, embed, make_chunk
from tests.integration.test_schema import Tenant, insert, make_document, make_tenant
from tests.migration_helpers import migrate

QUESTION_CANARY = "CANARY-ask-question-0b7d"
VISIBLE = "CANARY-visible: the nightly backup starts at two in the morning."
HIDDEN = "CANARY-hidden: the board decided to sell the company in spring."
QUOTE = "the nightly backup starts at two in the morning"
QUERY = [1.0, 0.0]


class FixedEmbedder:
    """Every question gets `QUERY`: the nearest chunks are the ones stored with that vector."""

    model_id = MODEL
    dimension = 2

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        raise AssertionError("not used here")

    async def embed_query(self, text: str) -> list[float]:
        return list(QUERY)


async def store(
    connection: AsyncConnection, tenant: Tenant, chunk_text: str, groups: Sequence[Any]
) -> Any:
    document_id = await make_document(connection, tenant)
    for group_id in groups:
        await insert(
            connection,
            "document_groups",
            tenant_id=tenant.id,
            document_id=document_id,
            group_id=group_id,
        )
    chunk_id = await make_chunk(
        connection, tenant, document_id, text=chunk_text, char_end=len(chunk_text)
    )
    await embed(connection, chunk_id, QUERY)
    return chunk_id


def reply() -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=500, output_tokens=40),
        output=ModelOutput(
            status="answered",
            answer="It starts at 02:00.",
            citations=(CitedQuote(chunk_id="S1", quote=QUOTE),),
        ),
    )


def test_an_abstention_before_the_model_is_stored_without_model_or_tokens(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The write is best effort: a row the table refused would only be a log line, so the shape
    # of each kind of row is checked against the real table here.
    model = FakeAnswerModel([])

    async def body(engine: AsyncEngine) -> list[Any]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.begin() as connection:
            acme = await make_tenant(connection, "acme")
        caller = Principal(
            id=acme.principal_id, tenant_id=acme.id, group_ids=frozenset({acme.group_id})
        )
        service = AskService(engine, FixedEmbedder(), lambda principal: model, min_score=0.5)
        await service.ask(caller, QUESTION_CANARY, 5)
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT outcome, retrieved_chunk_ids, cited_chunk_ids, prompt_version, "
                    "model_id, input_tokens, output_tokens FROM query_log"
                )
            )
            return [tuple(row) for row in rows]

    rows = run_with_engine(db_settings_for(), body)

    assert rows == [("insufficient_evidence", [], [], None, None, None, None)]
    assert model.calls == 0


def test_the_model_sees_only_readable_chunks_and_the_row_holds_no_text(
    db_settings_for: Callable[..., Settings],
) -> None:
    model = FakeAnswerModel([reply()])

    async def body(engine: AsyncEngine) -> tuple[Any, ...]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.begin() as connection:
            acme = await make_tenant(connection, "acme")
            other = await make_tenant(connection, "other")
            board = await insert(connection, "groups", tenant_id=acme.id, slug="board")
            visible = await store(connection, acme, VISIBLE, [acme.group_id])
            # Exact matches the caller may not read: another group's and another tenant's.
            await store(connection, acme, HIDDEN, [board])
            await store(connection, other, HIDDEN, [other.group_id])
        caller = Principal(
            id=acme.principal_id, tenant_id=acme.id, group_ids=frozenset({acme.group_id})
        )
        service = AskService(engine, FixedEmbedder(), lambda principal: model, min_score=0.5)
        result = await service.ask(caller, QUESTION_CANARY, 5)
        async with engine.connect() as connection:
            rows = await connection.execute(
                text(
                    "SELECT tenant_id, principal_id, outcome, retrieved_chunk_ids, "
                    "cited_chunk_ids, rejected_citations, prompt_version, model_id, "
                    "input_tokens, output_tokens, q::text FROM query_log q"
                )
            )
            return result, visible, caller, rows.all()

    result, visible, caller, rows = run_with_engine(db_settings_for(), body)

    assert isinstance(result, Answered)
    assert [c.chunk_id for c in result.citations] == [visible]
    (request,) = model.requests
    assert [source.text for source in request.sources] == [VISIBLE]
    (row,) = rows
    assert tuple(row[:10]) == (
        caller.tenant_id,
        caller.id,
        "answered",
        [visible],
        [visible],
        0,
        PROMPT_VERSION,
        "fake-answer-model-v1",
        500,
        40,
    )
    # The whole row as text: no question, document text, quote or answer in any column.
    for secret in [QUESTION_CANARY, "CANARY", QUOTE, "02:00"]:
        assert secret not in row[10]


def test_a_tenant_without_budget_gets_a_recorded_429_and_the_model_is_never_called(
    db_settings_for: Callable[..., Settings],
) -> None:
    # The budget wrapper in the ask path, built for the caller (P6 S4): no row this month.
    model = FakeAnswerModel([])

    async def body(engine: AsyncEngine) -> tuple[ErrorCode, list[Any], Any]:
        await migrate(engine, "down", "base")
        await migrate(engine, "up", "head")
        async with engine.begin() as connection:
            acme = await make_tenant(connection, "acme")
            visible = await store(connection, acme, VISIBLE, [acme.group_id])
        caller = Principal(
            id=acme.principal_id, tenant_id=acme.id, group_ids=frozenset({acme.group_id})
        )

        def model_for(principal: Principal) -> BudgetedAnswerModel:
            return BudgetedAnswerModel(
                model,
                engine,
                tenant_id=principal.tenant_id,
                principal_id=principal.id,
                prices=TokenPrices(input_micro_usd=4, output_micro_usd=20),
                max_tokens=2000,
                clock=lambda: datetime(2026, 12, 20, tzinfo=UTC),
            )

        service = AskService(engine, FixedEmbedder(), model_for, min_score=0.5)
        with pytest.raises(DomainError) as raised:
            await service.ask(caller, QUESTION_CANARY, 5)
        async with engine.connect() as connection:
            rows = await connection.execute(
                text("SELECT outcome, retrieved_chunk_ids, model_id, input_tokens FROM query_log")
            )
            return raised.value.code, [tuple(row) for row in rows], visible

    code, rows, visible = run_with_engine(db_settings_for(), body)

    assert code is ErrorCode.BUDGET_EXCEEDED
    assert model.calls == 0
    assert rows == [("budget_exceeded", [visible], "fake-answer-model-v1", None)]
