"""Create tenant budgets and the usage ledger; widen the query log's outcomes

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-20

`tenant_budgets` holds one row per tenant and budget period (a calendar month in UTC, named by
its first day): the limit, what is reserved for calls in flight, and what was spent. Amounts are
whole micro-USD in `bigint` (`domain/cost.py`). A call reserves its worst case with one
conditional `UPDATE` that succeeds only while spent + reserved + the estimate stays within the
limit (ADR 0005, rule 3); no row means no budget. `spent` may end above the limit, because a
reply can cost more than its estimate, so there is no CHECK between the two.

`usage_ledger` holds one row per attempt of a paid call: who, which period it was charged to,
which model, the tokens reported (none when no usage came back) and the cost charged. Like
`query_log`, it has no foreign keys: a row outlives the principal and tenant it names.

`query_log` may now record the outcomes `provider_error` (502) and `budget_exceeded` (429). The
outcome lists are written out here rather than imported, so that this migration stays what it
was when it ran; `knowledge_api.domain.query_log.OUTCOMES` holds the new list, and a test
compares the two. The downgrade restores the old list as `NOT VALID` (decided 2026-12-20):
the check holds for every row written after it, but rows already there are not checked, so log
rows with a new outcome are kept and the downgrade never fails on them. A validated check would
refuse the downgrade (even one to `base`, which drops the table a step later) as soon as one
502 had been recorded. Upgrading again replaces it with a validated check.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

OUTCOMES_BEFORE = (
    "answered",
    "insufficient_evidence",
    "no_verified_citation",
    "refused",
    "invalid_model_output",
    "truncated",
    "provider_unavailable",
    "provider_timeout",
)
OUTCOMES = (*OUTCOMES_BEFORE, "provider_error", "budget_exceeded")
USAGE_KINDS = ("answer",)

_OUTCOME_CHECK = "ck_query_log_outcome_known"


def _listed(values: Sequence[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _replace_outcome_check(outcomes: Sequence[str], *, validate: bool) -> None:
    op.drop_constraint(_OUTCOME_CHECK, "query_log", type_="check")
    op.execute(
        f"ALTER TABLE query_log ADD CONSTRAINT {_OUTCOME_CHECK} "
        f"CHECK (outcome IN ({_listed(outcomes)})){'' if validate else ' NOT VALID'}"
    )


def upgrade() -> None:
    op.create_table(
        "tenant_budgets",
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("period_start", sa.Date, nullable=False),
        sa.Column("limit_micro_usd", sa.BigInteger, nullable=False),
        sa.Column("reserved_micro_usd", sa.BigInteger, server_default="0", nullable=False),
        sa.Column("spent_micro_usd", sa.BigInteger, server_default="0", nullable=False),
        sa.PrimaryKeyConstraint("tenant_id", "period_start", name="pk_tenant_budgets"),
        sa.ForeignKeyConstraint(
            ["tenant_id"], ["tenants.id"], name="fk_tenant_budgets_tenant", ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "limit_micro_usd >= 0 AND reserved_micro_usd >= 0 AND spent_micro_usd >= 0",
            name="ck_tenant_budgets_amounts_not_negative",
        ),
        sa.CheckConstraint(
            "EXTRACT(DAY FROM period_start) = 1", name="ck_tenant_budgets_period_is_a_month"
        ),
    )
    op.create_table(
        "usage_ledger",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()")),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("principal_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("period_start", sa.Date, nullable=False),
        sa.Column("kind", sa.Text, nullable=False),
        sa.Column("model_id", sa.Text, nullable=False),
        sa.Column("input_tokens", sa.Integer, nullable=True),
        sa.Column("output_tokens", sa.Integer, nullable=True),
        sa.Column("cost_micro_usd", sa.BigInteger, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.PrimaryKeyConstraint("id", name="pk_usage_ledger"),
        sa.CheckConstraint(f"kind IN ({_listed(USAGE_KINDS)})", name="ck_usage_ledger_kind_known"),
        sa.CheckConstraint("model_id <> ''", name="ck_usage_ledger_model_named"),
        sa.CheckConstraint(
            "EXTRACT(DAY FROM period_start) = 1", name="ck_usage_ledger_period_is_a_month"
        ),
        # Reported usage: both counts or neither, never negative.
        sa.CheckConstraint(
            "(input_tokens IS NULL) = (output_tokens IS NULL) "
            "AND coalesce(input_tokens, 0) >= 0 AND coalesce(output_tokens, 0) >= 0",
            name="ck_usage_ledger_tokens_from_a_reply",
        ),
        sa.CheckConstraint("cost_micro_usd >= 0", name="ck_usage_ledger_cost_not_negative"),
    )
    _replace_outcome_check(OUTCOMES, validate=True)


def downgrade() -> None:
    _replace_outcome_check(OUTCOMES_BEFORE, validate=False)
    op.drop_table("usage_ledger")
    op.drop_table("tenant_budgets")
