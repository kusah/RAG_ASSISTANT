from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.document import Document

from app.services.vector_store import (
    validate_positive_integer,
    validate_ingestion_id,
)


class DocumentAccessError(PermissionError):
    """Raised when a document is unavailable to a user."""


def build_authorized_filters(
    db: Session,
    user_id: int,
    document_id: int | None = None,
) -> dict | None:
    """
    Build ChromaDB filters using authorized SQL documents.

    Returns:
        dict: Authorized vector metadata filters.
        None: No authorized documents available.

    Raises:
        DocumentAccessError: Requested document is unavailable.
    """

    validate_positive_integer(
        user_id,
        "User ID",
    )

    if document_id is not None:

        validate_positive_integer(
            document_id,
            "Document ID",
        )

    # Fetch only completed documents owned by the user.
    statement = select(Document).where(
        Document.user_id == user_id,
        Document.processing_status == "completed",
        Document.chunk_count > 0,
        Document.page_count > 0,
    )

    if document_id is not None:

        statement = statement.where(
            Document.id == document_id
        )

    documents = db.execute(
        statement
    ).scalars().all()

    if not documents:

        if document_id is not None:
            raise DocumentAccessError(
                "Document is unavailable."
            )

        return None

    authorized_filters = []

    # Bind vector retrieval to exact SQL document identities.
    for document in documents:

        ingestion_id = Path(
            document.filepath
        ).stem

        try:

            validate_ingestion_id(
                ingestion_id
            )

        except ValueError:

            # Fail closed for invalid ingestion identities.
            continue

        authorized_filters.append({
            "$and": [
                {
                    "document_id": document.id
                },
                {
                    "ingestion_id": ingestion_id
                },
                {
                    "sha256_hash": document.sha256_hash
                },
            ]
        })

    if not authorized_filters:

        if document_id is not None:
            raise DocumentAccessError(
                "Document is unavailable."
            )

        return None

    # Support single-document and multi-document retrieval.
    if len(authorized_filters) == 1:

        document_filter = authorized_filters[0]

    else:

        document_filter = {
            "$or": authorized_filters
        }

    return {
        "$and": [
            {"user_id": user_id},
            {"has_page_metadata": True},
            document_filter,
        ]
    }