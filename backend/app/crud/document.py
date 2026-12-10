import re

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document


def get_document_by_hash(
    db: Session,
    user_id: int,
    sha256_hash: str,
) -> Document | None:
    """Find an identical document belonging to the user."""

    statement = select(Document).where(
        Document.user_id == user_id,
        Document.sha256_hash == sha256_hash.lower(),
    )

    return db.execute(statement).scalar_one_or_none()


def get_document_by_id(
    db: Session,
    document_id: int,
    user_id: int,
) -> Document | None:
    """Retrieve a document belonging to the authenticated user."""

    statement = select(Document).where(
        Document.id == document_id,
        Document.user_id == user_id,
    )

    return db.execute(statement).scalar_one_or_none()


def create_document(
    db: Session,
    filename: str,
    filepath: str,
    user_id: int,
    sha256_hash: str,
    file_size: int,
    mime_type: str,
    page_count: int,
) -> Document:
    """Create a document without committing the transaction."""

    if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256_hash):
        raise ValueError("Invalid SHA-256 hash.")

    if file_size <= 0:
        raise ValueError("File size must be positive.")

    if page_count <= 0:
        raise ValueError("Page count must be positive.")

    if mime_type != "application/pdf":
        raise ValueError("Unsupported document MIME type.")

    document = Document(
        filename=filename,
        filepath=filepath,
        user_id=user_id,
        sha256_hash=sha256_hash.lower(),
        file_size=file_size,
        mime_type=mime_type,
        page_count=page_count,
        chunk_count=0,
        processing_status="pending",
    )

    db.add(document)

    db.flush()

    return document