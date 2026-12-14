"""tenant isolation, idempotent documents and ingestion jobs

Revision ID: 0002
Revises: 0001
Create Date: 2026-10-23
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
    )
    op.create_index("ix_users_tenant_id", "users", ["tenant_id"])

    op.add_column(
        "documents",
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
    )
    op.add_column("documents", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.add_column(
        "documents",
        sa.Column("content_hash", sa.String(length=64), server_default="", nullable=False),
    )
    op.add_column(
        "documents",
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
    )
    op.create_index("ix_documents_tenant_id", "documents", ["tenant_id"])
    op.create_index("ix_documents_owner_id", "documents", ["owner_id"])
    op.create_index("ix_documents_content_hash", "documents", ["content_hash"])
    op.create_foreign_key(
        "fk_documents_owner_id_users",
        "documents",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column(
        "chunks",
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
    )
    op.add_column("chunks", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.create_index("ix_chunks_tenant_id", "chunks", ["tenant_id"])
    op.create_index("ix_chunks_owner_id", "chunks", ["owner_id"])
    op.create_foreign_key(
        "fk_chunks_owner_id_users",
        "chunks",
        "users",
        ["owner_id"],
        ["id"],
        ondelete="SET NULL",
    )

    op.add_column(
        "query_logs",
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
    )
    op.add_column("query_logs", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.add_column(
        "query_logs",
        sa.Column("prompt_tokens", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "query_logs",
        sa.Column("completion_tokens", sa.Integer(), server_default="0", nullable=False),
    )
    op.add_column(
        "query_logs",
        sa.Column("estimated_cost_cny", sa.Float(), server_default="0", nullable=False),
    )
    op.create_index("ix_query_logs_tenant_id", "query_logs", ["tenant_id"])
    op.create_index("ix_query_logs_owner_id", "query_logs", ["owner_id"])

    op.add_column(
        "reports",
        sa.Column("tenant_id", sa.String(length=64), server_default="default", nullable=False),
    )
    op.add_column("reports", sa.Column("owner_id", sa.Integer(), nullable=True))
    op.create_index("ix_reports_tenant_id", "reports", ["tenant_id"])
    op.create_index("ix_reports_owner_id", "reports", ["owner_id"])

    op.create_table(
        "ingestion_jobs",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("document_id", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=20), server_default="queued", nullable=False),
        sa.Column("attempts", sa.Integer(), server_default="0", nullable=False),
        sa.Column("max_attempts", sa.Integer(), server_default="3", nullable=False),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.Column("updated_at", sa.DateTime(), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["document_id"], ["documents.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_ingestion_jobs_document_id", "ingestion_jobs", ["document_id"])
    op.create_index("ix_ingestion_jobs_status", "ingestion_jobs", ["status"])

    op.execute(
        "UPDATE chunks c SET tenant_id = d.tenant_id, owner_id = d.owner_id "
        "FROM documents d WHERE c.document_id = d.id"
    )


def downgrade() -> None:
    op.drop_index("ix_ingestion_jobs_status", table_name="ingestion_jobs")
    op.drop_index("ix_ingestion_jobs_document_id", table_name="ingestion_jobs")
    op.drop_table("ingestion_jobs")
    op.drop_index("ix_reports_owner_id", table_name="reports")
    op.drop_index("ix_reports_tenant_id", table_name="reports")
    op.drop_column("reports", "owner_id")
    op.drop_column("reports", "tenant_id")
    op.drop_index("ix_query_logs_owner_id", table_name="query_logs")
    op.drop_index("ix_query_logs_tenant_id", table_name="query_logs")
    op.drop_column("query_logs", "estimated_cost_cny")
    op.drop_column("query_logs", "completion_tokens")
    op.drop_column("query_logs", "prompt_tokens")
    op.drop_column("query_logs", "owner_id")
    op.drop_column("query_logs", "tenant_id")
    op.drop_constraint("fk_chunks_owner_id_users", "chunks", type_="foreignkey")
    op.drop_index("ix_chunks_owner_id", table_name="chunks")
    op.drop_index("ix_chunks_tenant_id", table_name="chunks")
    op.drop_column("chunks", "owner_id")
    op.drop_column("chunks", "tenant_id")
    op.drop_constraint("fk_documents_owner_id_users", "documents", type_="foreignkey")
    op.drop_index("ix_documents_content_hash", table_name="documents")
    op.drop_index("ix_documents_owner_id", table_name="documents")
    op.drop_index("ix_documents_tenant_id", table_name="documents")
    op.drop_column("documents", "version")
    op.drop_column("documents", "content_hash")
    op.drop_column("documents", "owner_id")
    op.drop_column("documents", "tenant_id")
    op.drop_index("ix_users_tenant_id", table_name="users")
    op.drop_column("users", "tenant_id")
