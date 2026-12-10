from dataclasses import dataclass
from pathlib import Path

from app.services.integrity_service import (
    verify_file_integrity,
)

from app.services.pdf_service import (
    extract_pages_from_pdf,
)

from app.services.page_chunking_service import (
    chunk_document_pages,
)

from app.services.embedding_service import (
    generate_embeddings,
)

from app.services.vector_store import (
    add_chunks,
    validate_positive_integer,
    validate_ingestion_id,
)


class DocumentProcessingError(RuntimeError):
    """Raised when document processing fails."""


class DocumentIntegrityError(DocumentProcessingError):
    """Raised when document integrity verification fails."""


@dataclass(frozen=True)
class ProcessingResult:
    document_id: int
    user_id: int
    ingestion_id: str
    page_count: int
    chunk_count: int
    vector_ids: tuple[str, ...]


def process_document(
    file_path: str | Path,
    document_id: int,
    user_id: int,
    sha256_hash: str,
    ingestion_id: str,
) -> ProcessingResult:
    """Process and index a verified PDF document."""

    validate_positive_integer(
        document_id, "Document ID"
    )

    validate_positive_integer(
        user_id, "User ID"
    )

    validate_ingestion_id(ingestion_id)

    path = Path(file_path)

    if not path.is_file():
        raise DocumentProcessingError(
            "Document file does not exist."
        )

    # Step 1: Verify file integrity.
    if not verify_file_integrity(
        path,
        sha256_hash,
    ):
        raise DocumentIntegrityError(
            "Document integrity verification failed."
        )

    # Step 2: Extract text with page numbers.
    pages = extract_pages_from_pdf(path)

    # Step 3: Generate page-aware chunks.
    structured_chunks = chunk_document_pages(pages)

    if not structured_chunks:
        raise DocumentProcessingError(
            "No valid document chunks generated."
        )

    # Step 4: Extract text for embedding generation.
    chunk_texts = [
        chunk.text
        for chunk in structured_chunks
    ]

    # Step 5: Generate normalized embeddings.
    embeddings = generate_embeddings(chunk_texts)

    # Detect file changes during processing.
    if not verify_file_integrity(
        path,
        sha256_hash,
    ):
        raise DocumentIntegrityError(
            "Document changed during processing."
        )

    # Step 6: Store vectors with page provenance.
    vector_ids = add_chunks(
        chunks=chunk_texts,
        embeddings=embeddings,
        document_id=document_id,
        user_id=user_id,
        sha256_hash=sha256_hash,
        ingestion_id=ingestion_id,
        page_metadata=structured_chunks,
    )

    # Step 7: Validate indexing result.
    if len(vector_ids) != len(structured_chunks):
        raise DocumentProcessingError(
            "Vector count does not match chunk count."
        )

    return ProcessingResult(
        document_id=document_id,
        user_id=user_id,
        ingestion_id=ingestion_id,
        page_count=len(pages),
        chunk_count=len(structured_chunks),
        vector_ids=tuple(vector_ids),
    )