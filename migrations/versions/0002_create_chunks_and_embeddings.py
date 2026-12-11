"""Create chunks and their embeddings

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-10

A chunk is a span of one document's stored text: `text == documents.content[char_start:char_end]`
(offsets count characters, as Python and PostgreSQL's `substr` do). It carries its document's
tenant and points at the document with the composite key `(tenant_id, document_id)`, as the
document-group links do, so a chunk cannot sit in another tenant than its document.

An embedding is a vector for one chunk from one embedding model. The column is a `vector` without
a fixed dimension, and the model's id is stored next to it: a query compares only vectors of one
model, so a second model with another dimension needs no new table.

Deleting a document deletes its chunks, and deleting a chunk deletes its embeddings, in the same
statement: a deleted document is unretrievable when the delete commits.

Documents stored before this migration get no chunks here: they cannot be found by search until
they are indexed again.

The downgrade drops the `vector` extension too, so a database at 0001 looks as it did before.
Creating an extension needs a role allowed to (locally the database owner, a superuser).
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


class _Vector(sa.types.UserDefinedType[object]):
    """pgvector's `vector`, without a dimension. Only the migration needs to name the type."""

    cache_ok = True

    def get_col_spec(self, **kw: object) -> str:
        return "vector"


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.create_table(
        "chunks",
        sa.Column("id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()")),
        sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("document_version", sa.Integer, nullable=False),
        sa.Column("ordinal", sa.Integer, nullable=False),
        # Outermost heading first; empty for text before the first heading and for plain text.
        sa.Column("heading_path", postgresql.ARRAY(sa.Text), nullable=False),
        sa.Column("char_start", sa.Integer, nullable=False),
        sa.Column("char_end", sa.Integer, nullable=False),
        sa.Column("text", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_chunks"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "document_id"],
            ["documents.tenant_id", "documents.id"],
            name="fk_chunks_document",
            ondelete="CASCADE",
        ),
        sa.UniqueConstraint("document_id", "ordinal", name="uq_chunks_document_ordinal"),
        sa.CheckConstraint("document_version >= 1", name="ck_chunks_document_version_positive"),
        sa.CheckConstraint("ordinal >= 0", name="ck_chunks_ordinal_not_negative"),
        sa.CheckConstraint(
            "char_start >= 0 AND char_end > char_start", name="ck_chunks_offsets_ordered"
        ),
        # The offsets describe the text stored with them.
        sa.CheckConstraint(
            "char_end - char_start = char_length(text)", name="ck_chunks_text_matches_offsets"
        ),
        # One dimension and no NULL title. `array_position` refuses a multidimensional array with
        # an error, so the dimension is checked first: CASE, unlike AND, fixes the order.
        # `array_ndims` is NULL for an empty array.
        sa.CheckConstraint(
            "CASE WHEN coalesce(array_ndims(heading_path), 1) <> 1 THEN false "
            "ELSE array_position(heading_path, NULL) IS NULL END",
            name="ck_chunks_heading_path_flat_no_nulls",
        ),
    )
    op.create_table(
        "chunk_embeddings",
        sa.Column("chunk_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("embedding_model_id", sa.Text, nullable=False),
        sa.Column("embedding", _Vector(), nullable=False),
        sa.PrimaryKeyConstraint("chunk_id", "embedding_model_id", name="pk_chunk_embeddings"),
        sa.ForeignKeyConstraint(
            ["chunk_id"], ["chunks.id"], name="fk_chunk_embeddings_chunk", ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "embedding_model_id <> ''", name="ck_chunk_embeddings_model_id_not_empty"
        ),
    )


def downgrade() -> None:
    op.drop_table("chunk_embeddings")
    op.drop_table("chunks")
    op.execute("DROP EXTENSION IF EXISTS vector")
