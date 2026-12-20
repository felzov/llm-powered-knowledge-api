"""A query log entry: only ids, counts and names, and only combinations that can happen."""

import importlib.util
from dataclasses import replace
from pathlib import Path
from typing import Any
from uuid import uuid4

import pytest

from knowledge_api.domain.answers import ReasonCode
from knowledge_api.domain.cost import USAGE_KINDS
from knowledge_api.domain.query_log import ANSWERED, OUTCOMES, QueryLogEntry
from knowledge_api.domain.retrieval import RetrievedChunk, RetrievedPassage

MIGRATION = (
    Path(__file__).parents[2] / "migrations/versions/0004_create_budgets_and_usage_ledger.py"
)
FOUND = (uuid4(), uuid4(), uuid4())
CANARY = "CANARY-passage-1f9a"


def entry(**changes: Any) -> QueryLogEntry:
    answered = QueryLogEntry(
        tenant_id=uuid4(),
        principal_id=uuid4(),
        outcome=ANSWERED,
        retrieved_chunk_ids=FOUND,
        cited_chunk_ids=FOUND[:1],
        rejected_citations=1,
        prompt_version="answer-2026-12-13.2",
        model_id="fake-answer-model-v1",
        latency_ms=12,
        input_tokens=300,
        output_tokens=40,
    )
    return replace(answered, **changes)


def load_migration() -> Any:
    # The newest migration that sets the outcome list (0004 widened 0003's).
    spec = importlib.util.spec_from_file_location("migration_0004", MIGRATION)
    assert spec is not None and spec.loader is not None
    migration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(migration)
    return migration


def test_the_migration_checks_the_same_outcomes_as_the_code() -> None:
    migration = load_migration()

    assert set(migration.OUTCOMES) == OUTCOMES
    assert len(migration.OUTCOMES) == len(OUTCOMES)


def test_the_migration_checks_the_same_usage_kinds_as_the_code() -> None:
    # Migration 0004 also writes out the ledger's kinds (`domain/cost.py`).
    migration = load_migration()

    assert set(migration.USAGE_KINDS) == USAGE_KINDS
    assert len(migration.USAGE_KINDS) == len(USAGE_KINDS)


def test_every_reason_the_provider_errors_and_the_budget_are_outcomes() -> None:
    assert {reason.value for reason in ReasonCode} < OUTCOMES
    assert {
        "answered",
        "provider_unavailable",
        "provider_timeout",
        "provider_error",
        "budget_exceeded",
    } < OUTCOMES


@pytest.mark.parametrize(
    "changes",
    [
        {},
        # Abstained before the model was asked: no prompt, model or tokens.
        {
            "outcome": "insufficient_evidence",
            "cited_chunk_ids": (),
            "rejected_citations": 0,
            "prompt_version": None,
            "model_id": None,
            "input_tokens": None,
            "output_tokens": None,
        },
        # The model was asked and timed out: no reply, so no tokens.
        {
            "outcome": "provider_timeout",
            "cited_chunk_ids": (),
            "input_tokens": None,
            "output_tokens": None,
        },
        # Nothing found at all.
        {
            "outcome": "insufficient_evidence",
            "retrieved_chunk_ids": (),
            "cited_chunk_ids": (),
            "prompt_version": None,
            "model_id": None,
            "input_tokens": None,
            "output_tokens": None,
        },
    ],
    ids=["answered", "abstained-before-model", "timed-out", "nothing-found"],
)
def test_entries_that_can_happen_are_accepted(changes: dict[str, Any]) -> None:
    entry(**changes)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"outcome": "maybe"}, "unknown outcome"),
        ({"rejected_citations": -1}, "negative"),
        ({"latency_ms": -1}, "negative"),
        ({"cited_chunk_ids": ()}, "only an answer"),
        ({"outcome": "refused"}, "only an answer"),
        ({"cited_chunk_ids": (uuid4(),)}, "retrieved"),
        ({"prompt_version": None}, "go together"),
        ({"model_id": None}, "go together"),
        ({"output_tokens": None}, "go together"),
        (
            {"outcome": "refused", "cited_chunk_ids": (), "prompt_version": None, "model_id": None},
            "without a model call",
        ),
        ({"input_tokens": -1}, "negative"),
        ({"output_tokens": -1}, "negative"),
        ({"prompt_version": ""}, "cannot be empty"),
        ({"model_id": ""}, "cannot be empty"),
        (
            {"prompt_version": None, "model_id": None, "input_tokens": None, "output_tokens": None},
            "needs the model",
        ),
    ],
)
def test_entries_that_cannot_happen_are_refused(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        entry(**changes)


def test_a_passage_never_shows_its_text() -> None:
    chunk = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=uuid4(),
        document_version=1,
        title="Runbook",
        heading_path=("Runbook",),
        char_start=0,
        char_end=len(CANARY),
        score=0.9,
    )

    assert CANARY not in repr(RetrievedPassage(chunk=chunk, text=CANARY))
