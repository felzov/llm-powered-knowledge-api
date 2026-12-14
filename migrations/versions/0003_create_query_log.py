"""Create the query log

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-13

One row per `/ask`: who asked, what happened, which chunks were found and cited, with which
prompt version and model, how long it took and how many tokens it used. **No text**: not the
question, the prompt, the answer or a quote (ADR 0003, rule 9).

There are no foreign keys (PLAN D7): a row outlives the documents, chunks, principals and tenants
it names, so deleting a document never has to touch the log, and the ids in it may point at
nothing.

The outcome list is written out here rather than imported, so that this migration stays what it
was when it ran; `knowledge_api.domain.query_log.OUTCOMES` holds the same list, and a test
compares the two.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OUTCOMES = (
    "answered",
    "insufficient_evidence",
    "no_verified_citation",
    "refused",
    "invalid_model_output",
    "truncated",
    "provider_unavailable",
    "provider_timeout",
)


def upgrade() -> None:
    allowed = ", ".join(f"'{outcome}'" for outcome in OUTCOMES)
    op.create_table(
        "query_log",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()")),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("principal_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column("outcome", sa.Text, nullable=False),
        sa.Column("retrieved_chunk_ids", postgresql.ARRAY(postgresql.UUID), nullable=False),
        sa.Column("cited_chunk_ids", postgresql.ARRAY(postgresql.UUID), nullable=False),
        sa.Column("rejected_citations", sa.Integer, nullable=False),
        sa.Column("prompt_version", sa.Text, nullable=True),
        sa.Column("model_id", sa.Text, nullable=True),
        sa.Column("latency_ms", sa.Integer, nullable=False),
        sa.Column("input_tokens", sa.Integer, nullable=True),
        sa.Column("output_tokens", sa.Integer, nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_query_log"),
        sa.CheckConstraint(f"outcome IN ({allowed})", name="ck_query_log_outcome_known"),
        # Flat arrays without NULLs. `array_position` refuses a multidimensional array with an
        # error, so the dimensions are checked first: CASE, unlike AND, fixes the order (as in
        # migration 0002). `array_ndims` is NULL for an empty array.
        sa.CheckConstraint(
            "CASE WHEN coalesce(array_ndims(retrieved_chunk_ids), 1) <> 1 "
            "OR coalesce(array_ndims(cited_chunk_ids), 1) <> 1 THEN false "
            "ELSE array_position(retrieved_chunk_ids, NULL) IS NULL "
            "AND array_position(cited_chunk_ids, NULL) IS NULL END",
            name="ck_query_log_id_arrays_flat_no_nulls",
        ),
        # An answer cites at least one chunk; nothing else cites any, and only what was found.
        sa.CheckConstraint(
            "(outcome = 'answered') = (cardinality(cited_chunk_ids) > 0)",
            name="ck_query_log_citations_only_in_answers",
        ),
        sa.CheckConstraint(
            "cited_chunk_ids <@ retrieved_chunk_ids", name="ck_query_log_cited_were_retrieved"
        ),
        sa.CheckConstraint(
            "rejected_citations >= 0 AND latency_ms >= 0", name="ck_query_log_counts_not_negative"
        ),
        # The model was asked (prompt and model named) or it was not (neither).
        sa.CheckConstraint(
            "(prompt_version IS NULL) = (model_id IS NULL)",
            name="ck_query_log_prompt_and_model_together",
        ),
        sa.CheckConstraint(
            "prompt_version <> '' AND model_id <> ''", name="ck_query_log_names_not_empty"
        ),
        # Only the model writes an answer.
        sa.CheckConstraint(
            "outcome <> 'answered' OR model_id IS NOT NULL",
            name="ck_query_log_answer_has_a_model",
        ),
        # Tokens come from a reply: both or neither, never without a model, never negative.
        sa.CheckConstraint(
            "(input_tokens IS NULL) = (output_tokens IS NULL) "
            "AND (input_tokens IS NULL OR model_id IS NOT NULL) "
            "AND coalesce(input_tokens, 0) >= 0 AND coalesce(output_tokens, 0) >= 0",
            name="ck_query_log_tokens_from_a_reply",
        ),
    )


def downgrade() -> None:
    op.drop_table("query_log")
