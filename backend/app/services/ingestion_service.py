import logging

from pathlib import Path
from typing import BinaryIO

from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.models.document import Document

from app.crud.document import (
    create_document,
    get_document_by_hash,
)

from app.services.document_service import (
    save_uploaded_document,
)

from app.services.pdf_validation_service import (
    validate_pdf,
)

from app.services.rag_service import (
    process_document,
    DocumentProcessingError,
)

from app.services.vector_store import (
    delete_ingestion_chunks,
    validate_positive_integer,
)


logger = logging.getLogger(__name__)


class DocumentIngestionError(RuntimeError):
    """Raised when document ingestion fails."""


class DuplicateDocumentError(DocumentIngestionError):
    """Raised when a user uploads an existing document."""


def ingest_document(
    db: Session,
    file: BinaryIO,
    filename: str,
    user_id: int,
) -> Document:
    """Validate, register and index an uploaded PDF."""

    validate_positive_integer(user_id, "User ID")

    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("Filename cannot be empty.")

    # Remove client-supplied directory components.
    safe_filename = filename.replace("\\", "/").split("/")[-1]

    if not safe_filename.strip():
        raise ValueError("Invalid filename.")

    if len(safe_filename) > 255:
        raise ValueError("Filename is too long.")

    if any(ord(char) < 32 for char in safe_filename):
        raise ValueError("Invalid filename characters.")

    stored = None
    ingestion_id = None
    indexing_started = False
    committed = False

    try:

        # Step 1: Save file and calculate SHA-256.
        stored = save_uploaded_document(file)

        ingestion_id = stored.file_path.stem

        # Step 2: Validate actual PDF content.
        metadata = validate_pdf(stored.file_path)

        if metadata.file_size != stored.file_size:
            raise DocumentIngestionError(
                "Stored file size mismatch."
            )

        # Step 3: User-specific duplicate detection.
        existing_document = get_document_by_hash(
            db=db,
            user_id=user_id,
            sha256_hash=stored.sha256_hash,
        )

        if existing_document is not None:
            raise DuplicateDocumentError(
                "This document has already been uploaded."
            )

        # Step 4: Create an uncommitted SQL record.
        try:
            document = create_document(
                db=db,
                filename=safe_filename,
                filepath=str(stored.file_path),
                user_id=user_id,
                sha256_hash=stored.sha256_hash,
                file_size=stored.file_size,
                mime_type=metadata.mime_type,
                page_count=metadata.page_count,
            )

        except IntegrityError:
            db.rollback()

            existing_document = get_document_by_hash(
                db=db,
                user_id=user_id,
                sha256_hash=stored.sha256_hash,
            )

            if existing_document is not None:
                raise DuplicateDocumentError(
                    "This document has already been uploaded."
                )

            raise

        document.processing_status = "processing"

        db.flush()

        # Step 5: Process and index the document.
        indexing_started = True

        result = process_document(
            file_path=stored.file_path,
            document_id=document.id,
            user_id=user_id,
            sha256_hash=stored.sha256_hash,
            ingestion_id=ingestion_id,
        )

        # Step 6: Validate processing result.
        if result.document_id != document.id:
            raise DocumentProcessingError(
                "Document ID mismatch."
            )

        if result.user_id != user_id:
            raise DocumentProcessingError(
                "User ID mismatch."
            )

        if result.ingestion_id != ingestion_id:
            raise DocumentProcessingError(
                "Ingestion ID mismatch."
            )

        if result.page_count != metadata.page_count:
            raise DocumentProcessingError(
                "Document page count mismatch."
            )

        if result.chunk_count <= 0:
            raise DocumentProcessingError(
                "Invalid document chunk count."
            )

        if len(result.vector_ids) != result.chunk_count:
            raise DocumentProcessingError(
                "Vector count mismatch."
            )

        # Step 7: Mark completed and commit.
        document.chunk_count = result.chunk_count
        document.processing_status = "completed"

        db.flush()
        db.commit()

        committed = True

        return document

    except Exception:

        if not committed:

            # Roll back SQL changes.
            try:
                db.rollback()

            except Exception:
                logger.exception(
                    "SQL rollback failed during ingestion."
                )

            # Remove vectors belonging to this attempt only.
            if indexing_started and ingestion_id is not None:

                try:
                    delete_ingestion_chunks(
                        user_id=user_id,
                        ingestion_id=ingestion_id,
                    )

                except Exception:
                    logger.exception(
                        "Vector cleanup failed during ingestion."
                    )

            # Remove the newly uploaded file.
            if stored is not None:

                try:
                    Path(stored.file_path).unlink(
                        missing_ok=True
                    )

                except Exception:
                    logger.exception(
                        "File cleanup failed during ingestion."
                    )

        raise