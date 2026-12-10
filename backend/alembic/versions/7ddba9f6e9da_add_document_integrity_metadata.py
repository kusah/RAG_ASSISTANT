"""add document integrity metadata

Revision ID: 7ddba9f6e9da
Revises: 10cd1dde87e5
Create Date: 2026-12-08 21:39:22.005044
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "7ddba9f6e9da"
down_revision: Union[str, Sequence[str], None] = "10cd1dde87e5"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add document integrity metadata and constraints."""

    # Prevent migration of legacy documents without real metadata.
    connection = op.get_bind()

    document_count = connection.execute(
        sa.text("SELECT COUNT(*) FROM documents")
    ).scalar_one()

    if document_count != 0:
        raise RuntimeError(
            "Existing documents require integrity metadata "
            "backfill before migration."
        )

    with op.batch_alter_table(
        "documents", schema=None
    ) as batch_op:

        batch_op.add_column(
            sa.Column(
                "sha256_hash",
                sa.String(length=64),
                nullable=False,
            )
        )

        batch_op.add_column(
            sa.Column(
                "file_size",
                sa.BigInteger(),
                nullable=False,
            )
        )

        batch_op.add_column(
            sa.Column(
                "mime_type",
                sa.String(length=100),
                nullable=False,
            )
        )

        batch_op.add_column(
            sa.Column(
                "processing_status",
                sa.String(length=20),
                server_default="pending",
                nullable=False,
            )
        )

        batch_op.add_column(
            sa.Column(
                "page_count",
                sa.Integer(),
                server_default="0",
                nullable=False,
            )
        )

        batch_op.add_column(
            sa.Column(
                "chunk_count",
                sa.Integer(),
                server_default="0",
                nullable=False,
            )
        )

        # User-specific duplicate prevention
        batch_op.create_unique_constraint(
            "uq_documents_user_sha256",
            ["user_id", "sha256_hash"],
        )

        # Integrity constraints
        batch_op.create_check_constraint(
            "ck_documents_file_size",
            "file_size > 0",
        )

        batch_op.create_check_constraint(
            "ck_documents_sha256_length",
            "length(sha256_hash) = 64",
        )

        batch_op.create_check_constraint(
            "ck_documents_page_count",
            "page_count >= 0",
        )

        batch_op.create_check_constraint(
            "ck_documents_chunk_count",
            "chunk_count >= 0",
        )

        batch_op.create_check_constraint(
            "ck_documents_processing_status",
            "processing_status IN "
            "('pending', 'processing', 'completed', 'failed')",
        )


def downgrade() -> None:
    """Remove document integrity metadata and constraints."""

    with op.batch_alter_table(
        "documents", schema=None
    ) as batch_op:

        batch_op.drop_constraint(
            "ck_documents_processing_status",
            type_="check",
        )

        batch_op.drop_constraint(
            "ck_documents_chunk_count",
            type_="check",
        )

        batch_op.drop_constraint(
            "ck_documents_page_count",
            type_="check",
        )

        batch_op.drop_constraint(
            "ck_documents_sha256_length",
            type_="check",
        )

        batch_op.drop_constraint(
            "ck_documents_file_size",
            type_="check",
        )

        batch_op.drop_constraint(
            "uq_documents_user_sha256",
            type_="unique",
        )

        batch_op.drop_column("chunk_count")
        batch_op.drop_column("page_count")
        batch_op.drop_column("processing_status")
        batch_op.drop_column("mime_type")
        batch_op.drop_column("file_size")
        batch_op.drop_column("sha256_hash")