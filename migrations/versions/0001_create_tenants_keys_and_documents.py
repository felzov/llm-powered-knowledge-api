"""Create tenants, groups, principals, API keys and documents

Revision ID: 0001
Revises: None
Create Date: 2026-12-08

A tenant owns groups and principals; a principal belongs to groups; a document belongs to one
tenant and is readable by the groups listed in `document_groups`.

Every table that links two of these carries `tenant_id` and points at both sides with a composite
foreign key `(tenant_id, id)`. The database therefore refuses a membership or a document-group
link that crosses tenants, whatever the application does. The `UNIQUE (tenant_id, id)` constraints
exist only as targets for those foreign keys.

`documents.checksum_sha256` is deliberately not unique: a duplicate is matched only among the
documents the caller can see, so two callers who cannot see each other's copy each get their own.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001"
down_revision: str | None = None
# Branches are not used: every revision has exactly one parent.
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_SHA256_HEX = "'^[0-9a-f]{64}$'"


def _id() -> sa.Column[object]:
    return sa.Column(
        "id", postgresql.UUID(as_uuid=True), server_default=sa.text("gen_random_uuid()")
    )


def _tenant_id() -> sa.Column[object]:
    return sa.Column("tenant_id", postgresql.UUID(as_uuid=True), nullable=False)


def _created_at() -> sa.Column[object]:
    return sa.Column(
        "created_at", sa.TIMESTAMP(timezone=True), nullable=False, server_default=sa.text("now()")
    )


def upgrade() -> None:
    op.create_table(
        "tenants",
        _id(),
        sa.Column("slug", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_tenants"),
        sa.UniqueConstraint("slug", name="uq_tenants_slug"),
    )
    op.create_table(
        "groups",
        _id(),
        _tenant_id(),
        sa.Column("slug", sa.Text, nullable=False),
        sa.PrimaryKeyConstraint("id", name="pk_groups"),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], name="fk_groups_tenant"),
        sa.UniqueConstraint("tenant_id", "slug", name="uq_groups_tenant_slug"),
        sa.UniqueConstraint("tenant_id", "id", name="uq_groups_tenant_id"),
    )
    op.create_table(
        "principals",
        _id(),
        _tenant_id(),
        sa.Column("name", sa.Text, nullable=False),
        _created_at(),
        sa.PrimaryKeyConstraint("id", name="pk_principals"),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], name="fk_principals_tenant"),
        sa.UniqueConstraint("tenant_id", "name", name="uq_principals_tenant_name"),
        sa.UniqueConstraint("tenant_id", "id", name="uq_principals_tenant_id"),
    )
    op.create_table(
        "principal_groups",
        _tenant_id(),
        sa.Column("principal_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("group_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.PrimaryKeyConstraint("principal_id", "group_id", name="pk_principal_groups"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "principal_id"],
            ["principals.tenant_id", "principals.id"],
            name="fk_principal_groups_principal",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "group_id"],
            ["groups.tenant_id", "groups.id"],
            name="fk_principal_groups_group",
        ),
    )
    op.create_table(
        "api_keys",
        _id(),
        sa.Column("principal_id", postgresql.UUID(as_uuid=True), nullable=False),
        # Not secret: selects the row. The secret itself is never stored.
        sa.Column("public_id", sa.Text, nullable=False),
        sa.Column("key_hash", sa.Text, nullable=False),
        _created_at(),
        # A revoked key stays in the table, so a revocation can be told from a key never issued.
        sa.Column("revoked_at", sa.TIMESTAMP(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id", name="pk_api_keys"),
        sa.ForeignKeyConstraint(["principal_id"], ["principals.id"], name="fk_api_keys_principal"),
        sa.UniqueConstraint("public_id", name="uq_api_keys_public_id"),
        # Only the shape of a SHA-256 digest fits, so a key cannot be stored as issued by mistake.
        sa.CheckConstraint(f"key_hash ~ {_SHA256_HEX}", name="ck_api_keys_key_hash_sha256_hex"),
    )
    op.create_table(
        "documents",
        _id(),
        _tenant_id(),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("source_name", sa.Text, nullable=True),
        sa.Column("media_type", sa.Text, nullable=False),
        # The text exactly as uploaded; `checksum_sha256` and `byte_size` describe those bytes.
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("checksum_sha256", sa.Text, nullable=False),
        sa.Column("version", sa.Integer, nullable=False, server_default=sa.text("1")),
        sa.Column("byte_size", sa.Integer, nullable=False),
        sa.Column("created_by", postgresql.UUID(as_uuid=True), nullable=False),
        _created_at(),
        sa.Column(
            "updated_at",
            sa.TIMESTAMP(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.PrimaryKeyConstraint("id", name="pk_documents"),
        sa.ForeignKeyConstraint(["tenant_id"], ["tenants.id"], name="fk_documents_tenant"),
        sa.ForeignKeyConstraint(
            ["tenant_id", "created_by"],
            ["principals.tenant_id", "principals.id"],
            name="fk_documents_created_by",
        ),
        sa.UniqueConstraint("tenant_id", "id", name="uq_documents_tenant_id"),
        # A CHECK, not a PostgreSQL ENUM: a new media type is one constraint swap.
        sa.CheckConstraint(
            "media_type IN ('text/markdown', 'text/plain')", name="ck_documents_media_type"
        ),
        sa.CheckConstraint(
            f"checksum_sha256 ~ {_SHA256_HEX}", name="ck_documents_checksum_sha256_hex"
        ),
        sa.CheckConstraint("version >= 1", name="ck_documents_version_positive"),
        sa.CheckConstraint("byte_size > 0", name="ck_documents_byte_size_positive"),
    )
    op.create_table(
        "document_groups",
        _tenant_id(),
        sa.Column("document_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("group_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.PrimaryKeyConstraint("document_id", "group_id", name="pk_document_groups"),
        # Deleting a document removes its group links in the same statement.
        sa.ForeignKeyConstraint(
            ["tenant_id", "document_id"],
            ["documents.tenant_id", "documents.id"],
            name="fk_document_groups_document",
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["tenant_id", "group_id"],
            ["groups.tenant_id", "groups.id"],
            name="fk_document_groups_group",
        ),
    )


def downgrade() -> None:
    # Reverse order of creation: each table goes before the ones it points at.
    op.drop_table("document_groups")
    op.drop_table("documents")
    op.drop_table("api_keys")
    op.drop_table("principal_groups")
    op.drop_table("principals")
    op.drop_table("groups")
    op.drop_table("tenants")
