import json

from dataclasses import dataclass, asdict
from math import isfinite
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.models.user import User
from app.models.document import Document

from app.services.reranking_service import (
    RerankedResult,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


MAX_CANDIDATES = 100


@dataclass(frozen=True)
class EvidenceItem:

    evidence_id: str
    chunk_id: str

    document_id: int
    document_name: str

    page_number: int
    chunk_index: int

    text: str

    reranker_score: float


@dataclass(frozen=True)
class EvidenceContext:

    items: tuple[EvidenceItem, ...]

    total_characters: int
    omitted_chunks: int

    @property
    def evidence_count(self) -> int:

        return len(self.items)

    def to_json(self) -> str:

        return json.dumps(
            [asdict(item) for item in self.items],
            ensure_ascii=False,
            allow_nan=False,
        )


def validate_integer(
    value,
    name: str,
    minimum: int = 1,
) -> None:

    if type(value) is not int or value < minimum:

        raise ValueError(f"Invalid {name}.")


def build_evidence_context(
    db: Session,
    user_id: int,
    candidates: list[RerankedResult],
    max_chunks: int | None = None,
    max_characters: int | None = None,
) -> EvidenceContext:

    validate_integer(user_id, "user ID")

    if max_chunks is None:

        max_chunks = settings.MAX_EVIDENCE_CHUNKS

    if max_characters is None:

        max_characters = (
            settings.MAX_EVIDENCE_CHARACTERS
        )

    validate_integer(max_chunks, "max_chunks")

    validate_integer(
        max_characters,
        "max_characters",
    )

    if max_chunks > 20:

        raise ValueError("Too many evidence chunks.")

    if max_characters > 50000:

        raise ValueError(
            "Evidence character budget too large."
        )

    if not isinstance(candidates, list):

        raise TypeError("Candidates must be a list.")

    if len(candidates) > MAX_CANDIDATES:

        raise ValueError("Too many candidates.")

    if not candidates:

        return EvidenceContext(
            items=(),
            total_characters=0,
            omitted_chunks=0,
        )

    document_ids = set()
    chunk_ids = set()
    evidence_keys = set()
    ranks = set()

    # Validate every candidate before selecting evidence.

    for candidate in candidates:

        if not isinstance(candidate, RerankedResult):

            raise TypeError("Invalid candidate type.")

        if (
            not isinstance(candidate.chunk_id, str)
            or not candidate.chunk_id.strip()
        ):

            raise ValueError("Invalid chunk ID.")

        if candidate.chunk_id in chunk_ids:

            raise ValueError("Duplicate chunk ID.")

        chunk_ids.add(candidate.chunk_id)

        if (
            not isinstance(candidate.text, str)
            or not candidate.text.strip()
        ):

            raise ValueError("Invalid evidence text.")

        validate_integer(
            candidate.rank,
            "reranker rank",
        )

        if candidate.rank in ranks:

            raise ValueError("Duplicate reranker rank.")

        ranks.add(candidate.rank)

        if (
            isinstance(candidate.reranker_score, bool)
            or not isinstance(
                candidate.reranker_score,
                (int, float),
            )
            or not isfinite(candidate.reranker_score)
        ):

            raise ValueError("Invalid reranker score.")

        metadata = candidate.metadata

        if not isinstance(metadata, dict):

            raise ValueError("Invalid metadata.")

        owner_id = metadata.get("user_id")

        if type(owner_id) is not int or owner_id != user_id:

            raise DocumentAccessError(
                "Document unavailable."
            )

        if metadata.get("has_page_metadata") is not True:

            raise ValueError("Missing page metadata.")

        document_id = metadata.get("document_id")

        page_number = metadata.get("page_number")

        chunk_index = metadata.get("chunk_index")

        validate_integer(document_id, "document ID")

        validate_integer(page_number, "page number")

        validate_integer(
            chunk_index,
            "chunk index",
            minimum=0,
        )

        evidence_key = (document_id, chunk_index)

        if evidence_key in evidence_keys:

            raise ValueError("Duplicate evidence key.")

        evidence_keys.add(evidence_key)

        document_ids.add(document_id)

    # Revalidate document authorization against SQL.

    documents = db.execute(
        select(Document)
        .where(
            Document.id.in_(document_ids),
            Document.user_id == user_id,
            Document.processing_status == "completed",
            Document.chunk_count > 0,
            Document.page_count > 0,
        )
        .execution_options(populate_existing=True)
    ).scalars().all()

    document_map = {
        document.id: document
        for document in documents
    }

    if set(document_map) != document_ids:

        raise DocumentAccessError(
            "Document unavailable."
        )

    # Validate evidence provenance and metadata bounds.

    for candidate in candidates:

        metadata = candidate.metadata

        document = document_map[
            metadata["document_id"]
        ]

        if (
            metadata.get("sha256_hash")
            != document.sha256_hash
        ):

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

        expected_chunk_id = (
            f"{expected_ingestion_id}_"
            f"{metadata['chunk_index']}"
        )

        if candidate.chunk_id != expected_chunk_id:

            raise DocumentAccessError(
                "Document unavailable."
            )

        if metadata["page_number"] > document.page_count:

            raise ValueError(
                "Page number exceeds document bounds."
            )

        if metadata["chunk_index"] >= document.chunk_count:

            raise ValueError(
                "Chunk index exceeds document bounds."
            )

    # Select evidence in reranker rank order.

    ordered_candidates = sorted(
        candidates,
        key=lambda candidate: candidate.rank,
    )

    items = []

    total_characters = 0

    for candidate in ordered_candidates:

        if len(items) >= max_chunks:

            break

        text_length = len(candidate.text)

        if (
            total_characters + text_length
            > max_characters
        ):

            continue

        metadata = candidate.metadata

        document = document_map[
            metadata["document_id"]
        ]

        item = EvidenceItem(
            evidence_id=f"E{len(items) + 1}",
            chunk_id=candidate.chunk_id,
            document_id=document.id,
            document_name=document.filename,
            page_number=metadata["page_number"],
            chunk_index=metadata["chunk_index"],
            text=candidate.text,
            reranker_score=float(
                candidate.reranker_score
            ),
        )

        items.append(item)

        total_characters += text_length

    return EvidenceContext(
        items=tuple(items),
        total_characters=total_characters,
        omitted_chunks=len(candidates) - len(items),
    )
