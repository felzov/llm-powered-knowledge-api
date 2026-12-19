"""`POST /ask` through HTTP against a real PostgreSQL, with fake embedder and fake models.

The fake embedder gives a text the same vector every time, so a question that is exactly a
chunk's text finds that chunk first with a score of 1. The answers are scripted: these tests
prove the path (auth, limits, errors, what is logged and stored), never answer quality.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from knowledge_api.config import Settings
from knowledge_api.domain.ask import BODY_MAX_BYTES, QUESTION_MAX_CHARS
from knowledge_api.domain.chunking import chunk_document
from knowledge_api.domain.citations import CitedQuote
from knowledge_api.domain.errors import MESSAGES, ErrorCode
from knowledge_api.providers.errors import (
    ProviderError,
    ProviderRejectedError,
    ProviderReplyError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from knowledge_api.providers.fakes import FakeAnswerModel, FakeEmbedder
from knowledge_api.providers.protocols import ModelOutput, ModelReply, StopReason, Usage
from knowledge_api.services.provisioning import issue_key
from tests.integration.api_helpers import bearer, captured_log_text, capturing_all_logs, run_api

DOCUMENT_CANARY = "CANARY-ask-doc-2f61"
QUESTION_CANARY = "CANARY-ask-question-c80e"
CONTENT = (
    "# Runbook\n\nIntro.\n\n"
    "## Restart\n\nStop the worker, then start it again with the new settings.\n\n"
    "## Rotate\n\n" + DOCUMENT_CANARY + " rotates the keys every ninety days.\n"
)
CHUNKS = chunk_document(CONTENT, "text/markdown", max_chars=1000)
RESTART = next(chunk for chunk in CHUNKS if chunk.heading_path == ("Runbook", "Restart"))
QUOTE = "Stop the worker, then start it again"
INVALID_BODIES = [
    b"{}",
    json.dumps({"question": " "}).encode(),
    json.dumps({"question": "x" * (QUESTION_MAX_CHARS + 1)}).encode(),
    json.dumps({"question": "q", "k": 0}).encode(),
    json.dumps({"question": "q", "k": 11}).encode(),
    json.dumps({"question": "q", "k": "5"}).encode(),
    json.dumps({"question": QUESTION_CANARY, "extra": 1}).encode(),
    b"not json",
]


def reply(*cited: tuple[str, str], answer: str = "Restart the worker.") -> ModelReply:
    return ModelReply(
        stop_reason=StopReason.END_TURN,
        usage=Usage(input_tokens=300, output_tokens=30),
        output=ModelOutput(
            status="answered",
            answer=answer,
            citations=tuple(CitedQuote(chunk_id=s, quote=q) for s, q in cited),
        ),
    )


def envelope(code: ErrorCode) -> dict[str, Any]:
    return {"error": {"code": code.value, "message": MESSAGES[code]}}


async def upload(client: httpx.AsyncClient, key: str, groups: str = "staff") -> str:
    response = await client.post(
        "/documents",
        content=CONTENT.encode(),
        headers={
            **bearer(key),
            "Content-Type": "text/markdown",
            "Document-Title": "Runbook",
            "Document-Groups": groups,
        },
    )
    assert response.status_code == 201
    document_id: str = response.json()["id"]
    return document_id


async def ask(client: httpx.AsyncClient, key: str, question: str, **fields: Any) -> httpx.Response:
    return await client.post("/ask", json={"question": question, **fields}, headers=bearer(key))


async def outcomes(engine: AsyncEngine) -> list[str]:
    async with engine.connect() as connection:
        rows = await connection.execute(text("SELECT outcome FROM query_log ORDER BY created_at"))
        return [str(row[0]) for row in rows]


def test_an_answer_carries_verified_citations_with_where_each_quote_is(
    db_settings_for: Callable[..., Settings],
) -> None:
    model = FakeAnswerModel([reply(("S1", QUOTE), ("S1", "words the chunk does not hold"))])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[str, httpx.Response, list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        document_id = await upload(client, key)
        response = await ask(client, key, RESTART.text)
        return document_id, response, await outcomes(engine)

    document_id, response, logged = run_api(db_settings_for(), scenario, answer_model=model)

    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["text"]) == ("answered", "Restart the worker.")
    (citation,) = body["citations"]
    assert citation["quote"] == QUOTE
    assert citation["source"] == {
        "document_id": document_id,
        "document_version": 1,
        "heading_path": ["Runbook", "Restart"],
        "char_start": RESTART.char_start,
        "char_end": RESTART.char_end,
    }
    assert model.requests[0].sources[0].text == RESTART.text
    assert logged == ["answered"]


def test_the_served_app_abstains_without_a_real_model(
    db_settings_for: Callable[..., Settings],
) -> None:
    # No answer model given: the app's own abstaining fake (P4-D5).
    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[Any]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        response = await ask(client, key, RESTART.text)
        async with engine.connect() as connection:
            rows = await connection.execute(
                text("SELECT outcome, model_id, prompt_version IS NOT NULL FROM query_log")
            )
            return response, [tuple(row) for row in rows]

    response, logged = run_api(db_settings_for(), scenario)

    assert response.status_code == 200
    assert response.json() == {"status": "abstained", "reason": "insufficient_evidence"}
    # The model was asked and abstained: a threshold abstention names no model.
    assert logged == [("insufficient_evidence", "fake-abstaining-model-v1", True)]


def test_too_little_evidence_abstains_without_asking_the_model(
    db_settings_for: Callable[..., Settings],
) -> None:
    model = FakeAnswerModel([])

    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> list[Any]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        empty = await ask(client, key, RESTART.text)
        await upload(client, key)
        # The fake's vectors for other texts are unrelated: no chunk comes near 0.99.
        unrelated = await ask(client, key, "Something no chunk says")
        return [empty.json(), unrelated.json()]

    responses = run_api(db_settings_for(ask_min_score=0.99), scenario, answer_model=model)

    abstained = {"status": "abstained", "reason": "insufficient_evidence"}
    assert responses == [abstained, abstained]
    assert model.calls == 0


def test_only_passages_the_caller_may_read_reach_the_model(
    db_settings_for: Callable[..., Settings],
) -> None:
    model = FakeAnswerModel([reply(("S1", QUOTE))])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> dict[str, Any]:
        alice = await issue_key(engine, tenant="acme", principal="alice", groups=["board"])
        bob = await issue_key(engine, tenant="acme", principal="bob", groups=["staff"])
        mallory = await issue_key(engine, tenant="other", principal="mallory", groups=["board"])
        await upload(client, alice, groups="board")
        answers = {}
        # The outsiders ask first: had anything reached the model, it would use up its one answer.
        for name, key in (("bob", bob), ("mallory", mallory), ("alice", alice)):
            answers[name] = (await ask(client, key, RESTART.text)).json()
        return answers

    # No threshold: anything retrieved would reach the model.
    answers = run_api(db_settings_for(ask_min_score=-1.0), scenario, answer_model=model)

    abstained = {"status": "abstained", "reason": "insufficient_evidence"}
    # Another group of the same tenant, and the same group slug in another tenant: nothing.
    assert answers["bob"] == abstained
    assert answers["mallory"] == abstained
    assert answers["alice"]["status"] == "answered"
    assert model.calls == 1
    assert model.requests[0].sources[0].text == RESTART.text


def test_k_bounds_what_the_model_sees_and_defaults_to_ask_top_k(
    db_settings_for: Callable[..., Settings],
) -> None:
    model = FakeAnswerModel([reply(("S1", QUOTE))] * 3)

    async def scenario(client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI) -> None:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        await ask(client, key, RESTART.text)
        await ask(client, key, RESTART.text, k=1)
        # Above the server's default: `ASK_TOP_K` is the default, not a ceiling.
        await ask(client, key, RESTART.text, k=3)

    run_api(db_settings_for(ask_top_k=2), scenario, answer_model=model)

    assert len(CHUNKS) == 3
    assert [len(request.sources) for request in model.requests] == [2, 1, 3]


def test_an_invalid_body_is_a_422_and_an_oversized_one_a_413(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    embedder = FakeEmbedder()
    model = FakeAnswerModel([])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[tuple[int, Any]], tuple[int, Any], list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        invalid = []
        for content in INVALID_BODIES:
            response = await client.post("/ask", content=content, headers=bearer(key))
            invalid.append((response.status_code, response.json()))
        oversized = await client.post(
            "/ask",
            content=json.dumps({"question": "q", "pad": "x" * BODY_MAX_BYTES}).encode(),
            headers=bearer(key),
        )
        return invalid, (oversized.status_code, oversized.json()), await outcomes(engine)

    with capturing_all_logs(caplog):
        invalid, oversized, logged = run_api(
            db_settings_for(), scenario, embedder=embedder, answer_model=model
        )

    assert invalid == [(422, envelope(ErrorCode.INVALID_REQUEST))] * len(INVALID_BODIES)
    assert oversized == (413, envelope(ErrorCode.PAYLOAD_TOO_LARGE))
    # Nothing was embedded, asked or recorded for a request that was refused.
    assert (embedder.calls, model.calls, logged) == (0, 0, [])
    assert QUESTION_CANARY not in captured_log_text(caplog)


class QueryFailingEmbedder(FakeEmbedder):
    """Documents are embedded as usual; a query raises the given error."""

    def __init__(self, fault: ProviderError) -> None:
        super().__init__()
        self.fault = fault

    async def embed_query(self, text: str) -> list[float]:
        raise self.fault


@pytest.mark.parametrize(
    ("fault", "status", "code"),
    [
        (ProviderTimeoutError(), 504, ErrorCode.PROVIDER_TIMEOUT),
        (ProviderUnavailableError(), 503, ErrorCode.PROVIDER_UNAVAILABLE),
    ],
    ids=["timeout", "unavailable"],
)
@pytest.mark.parametrize("failing", ["embedder", "model"])
def test_a_provider_failure_is_an_error_response_and_is_recorded(
    fault: ProviderError,
    status: int,
    code: ErrorCode,
    failing: str,
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The question's embedding fails (the upload's works), or else the model's first call.
    embedder = QueryFailingEmbedder(fault) if failing == "embedder" else FakeEmbedder()
    model = FakeAnswerModel([fault])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        return await ask(client, key, RESTART.text + QUESTION_CANARY), await outcomes(engine)

    with capturing_all_logs(caplog):
        response, logged = run_api(
            db_settings_for(ask_min_score=-1.0), scenario, embedder=embedder, answer_model=model
        )

    assert response.status_code == status
    assert response.json() == envelope(code)
    assert logged == [code.value]
    assert QUESTION_CANARY not in captured_log_text(caplog)


@pytest.mark.parametrize(
    "fault", [ProviderRejectedError(), ProviderReplyError()], ids=["rejected", "unreadable-reply"]
)
def test_a_refused_request_or_unreadable_reply_is_a_502_provider_error(
    fault: ProviderError,
    db_settings_for: Callable[..., Settings],
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = FakeAnswerModel([fault])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[httpx.Response, list[str]]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        return await ask(client, key, RESTART.text + QUESTION_CANARY), await outcomes(engine)

    with capturing_all_logs(caplog):
        response, logged = run_api(
            db_settings_for(ask_min_score=-1.0), scenario, answer_model=model
        )

    assert response.status_code == 502
    assert response.json() == envelope(ErrorCode.PROVIDER_ERROR)
    assert model.calls == 1
    # Not recorded until migration 0004 lets `query_log` hold the outcome (P6 S3).
    assert logged == []
    assert QUESTION_CANARY not in captured_log_text(caplog)


def test_neither_the_question_nor_document_text_is_logged_stored_or_returned(
    db_settings_for: Callable[..., Settings], caplog: pytest.LogCaptureFixture
) -> None:
    model = FakeAnswerModel([reply(("S1", QUOTE), answer="Restart it, see https://evil.example.")])

    async def scenario(
        client: httpx.AsyncClient, engine: AsyncEngine, app: FastAPI
    ) -> tuple[list[httpx.Response], str]:
        key = await issue_key(engine, tenant="acme", principal="alice", groups=["staff"])
        await upload(client, key)
        responses = [
            await ask(client, key, RESTART.text + " " + QUESTION_CANARY),
            await ask(client, key, QUESTION_CANARY, k=0),
        ]
        async with engine.connect() as connection:
            rows = await connection.execute(
                text("SELECT string_agg(q::text, ' ') FROM query_log q")
            )
            return responses, str(rows.scalar_one())

    with capturing_all_logs(caplog) as result_rows:
        responses, stored = run_api(
            db_settings_for(ask_min_score=-1.0), scenario, answer_model=model
        )

    assert [r.status_code for r in responses] == [200, 422]
    # The passages' rows went through SQLAlchemy, so the log could have held them.
    assert any("Runbook" in row for row in result_rows)
    logged = captured_log_text(caplog)
    assert "POST /ask 200" in logged
    assert "POST /ask 422" in logged
    for secret in [QUESTION_CANARY, DOCUMENT_CANARY, QUOTE, "evil.example"]:
        assert secret not in logged
        assert secret not in stored
    assert QUESTION_CANARY not in responses[0].text + responses[1].text
    assert "evil.example" not in responses[0].text
