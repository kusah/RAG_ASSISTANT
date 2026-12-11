import re
import unicodedata

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.user import User
from app.models.document import Document

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


MAX_CONTEXT_LENGTH = 200
MAX_CANDIDATES = 100


def normalize_document_title(filename: str) -> str:

    if not isinstance(filename, str):
        raise TypeError("Filename must be a string.")

    filename = filename.replace("\\", "/")

    title = Path(filename).stem

    title = unicodedata.normalize("NFKC", title)

    title = "".join(
        " " if unicodedata.category(char).startswith("C")
        else char
        for char in title
    )

    title = re.sub(r"[_\-–—]+", " ", title)
    title = re.sub(r"\s+", " ", title).strip()

    return title[:MAX_CONTEXT_LENGTH].strip()


def build_document_contexts(
    db: Session,
    user_id: int,
    candidates: list[HybridRetrievalResult],
) -> dict[str, str]:

    if (
        isinstance(user_id, bool)
        or not isinstance(user_id, int)
        or user_id <= 0
    ):
        raise ValueError("Invalid user ID.")

    if not isinstance(candidates, list):
        raise TypeError("Candidates must be a list.")

    if len(candidates) > MAX_CANDIDATES:
        raise ValueError("Too many candidates.")

    if not candidates:
        return {}

    document_ids = set()
    chunk_ids = set()

    for candidate in candidates:

        if not isinstance(
            candidate,
            HybridRetrievalResult,
        ):
            raise TypeError("Invalid candidate type.")

        if (
            not isinstance(candidate.chunk_id, str)
            or not candidate.chunk_id.strip()
        ):
            raise ValueError("Invalid chunk ID.")

        if candidate.chunk_id in chunk_ids:
            raise ValueError("Duplicate chunk ID.")

        chunk_ids.add(candidate.chunk_id)

        metadata = candidate.metadata

        if not isinstance(metadata, dict):
            raise ValueError("Invalid metadata.")

        owner_id = metadata.get("user_id")

        if type(owner_id) is not int or owner_id != user_id:
            raise DocumentAccessError(
                "Document unavailable."
            )

        document_id = metadata.get("document_id")

        if (
            isinstance(document_id, bool)
            or not isinstance(document_id, int)
            or document_id <= 0
        ):
            raise ValueError("Invalid document ID.")

        document_ids.add(document_id)

    documents = db.execute(
        select(Document).where(
            Document.id.in_(document_ids),
            Document.user_id == user_id,
            Document.processing_status == "completed",
            Document.chunk_count > 0,
            Document.page_count > 0,
        )
    ).scalars().all()

    document_map = {
        document.id: document
        for document in documents
    }

    if set(document_map) != document_ids:
        raise DocumentAccessError(
            "Document unavailable."
        )

    contexts = {}

    for candidate in candidates:

        metadata = candidate.metadata

        document = document_map[
            metadata["document_id"]
        ]

        if metadata.get("sha256_hash") != document.sha256_hash:
            raise DocumentAccessError(
                "Document unavailable."
            )

        expected_ingestion_id = Path(
            document.filepath
        ).stem

        if (
            metadata.get("ingestion_id")
            != expected_ingestion_id
        ):
            raise DocumentAccessError(
                "Document unavailable."
            )

        title = normalize_document_title(
            document.filename
        )

        contexts[candidate.chunk_id] = title

    return contexts