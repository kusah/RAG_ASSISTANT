from sqlalchemy import (
    Column,
    Integer,
    String,
    DateTime,
    BigInteger,
    ForeignKey,
    UniqueConstraint,
    CheckConstraint,
)

from sqlalchemy.sql import func
from sqlalchemy.orm import relationship

from app.database.database import Base


class Document(Base):
    __tablename__ = "documents"

    __table_args__ = (
        UniqueConstraint(
            "user_id",
            "sha256_hash",
            name="uq_documents_user_sha256",
        ),
        CheckConstraint(
            "file_size > 0",
            name="ck_documents_file_size",
        ),
        CheckConstraint(
            "length(sha256_hash) = 64",
            name="ck_documents_sha256_length",
        ),
        CheckConstraint(
            "page_count >= 0",
            name="ck_documents_page_count",
        ),
        CheckConstraint(
            "chunk_count >= 0",
            name="ck_documents_chunk_count",
        ),
        CheckConstraint(
            "processing_status IN "
            "('pending', 'processing', 'completed', 'failed')",
            name="ck_documents_processing_status",
        ),
    )

    id = Column(Integer, primary_key=True, index=True)

    filename = Column(String, nullable=False)
    filepath = Column(String, nullable=False)

    sha256_hash = Column(String(64), nullable=False)
    file_size = Column(BigInteger, nullable=False)
    mime_type = Column(String(100), nullable=False)

    processing_status = Column(
        String(20),
        nullable=False,
        server_default="pending",
    )

    page_count = Column(
        Integer,
        nullable=False,
        server_default="0",
    )

    chunk_count = Column(
        Integer,
        nullable=False,
        server_default="0",
    )

    uploaded_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
    )

    user_id = Column(
        Integer,
        ForeignKey("users.id"),
        nullable=False,
    )

    user = relationship(
        "User",
        back_populates="documents",
    )