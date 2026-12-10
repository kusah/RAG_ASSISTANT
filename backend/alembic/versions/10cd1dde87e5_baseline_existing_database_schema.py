"""baseline existing database schema

Revision ID: 10cd1dde87e5
Revises:
Create Date: 2026-12-08 21:28:18.997506
"""

from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = "10cd1dde87e5"
down_revision: Union[str, Sequence[str], None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Create the original database schema."""

    # Create users table
    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("username", sa.String(), nullable=False),
        sa.Column("email", sa.String(), nullable=False),
        sa.Column("hashed_password", sa.String(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("username"),
        sa.UniqueConstraint("email"),
    )

    op.create_index(
        "ix_users_id",
        "users",
        ["id"],
        unique=False,
    )

    # Create documents table
    op.create_table(
        "documents",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("filename", sa.String(), nullable=False),
        sa.Column("filepath", sa.String(), nullable=False),
        sa.Column(
            "uploaded_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=True,
        ),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.PrimaryKeyConstraint("id"),
        sa.ForeignKeyConstraint(["user_id"], ["users.id"]),
    )

    op.create_index(
        "ix_documents_id",
        "documents",
        ["id"],
        unique=False,
    )


def downgrade() -> None:
    """Remove the original database schema."""

    op.drop_index(
        "ix_documents_id",
        table_name="documents",
    )

    op.drop_table("documents")

    op.drop_index(
        "ix_users_id",
        table_name="users",
    )

    op.drop_table("users")