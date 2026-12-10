from dataclasses import dataclass

from sqlalchemy.orm import Session

from app.services.bm25_service import (
    search_bm25,
    MAX_TOP_K,
)

from app.services.vector_store import (
    collection,
    validate_positive_integer,
)

from app.services.retrieval_authorization_service import (
    build_authorized_filters,
)


@dataclass(frozen=True)
class AuthorizedBM25Result:

    chunk_id: str
    text: str
    metadata: dict
    score: float
    rank: int


def search_authorized_bm25(
    db: Session,
    query: str,
    user_id: int,
    top_k: int = 10,
    document_id: int | None = None,
) -> list[AuthorizedBM25Result]:
    """
    Perform lexical retrieval over authorized
    completed document chunks only.
    """

    # Step 1: Validate inputs.

    validate_positive_integer(
        user_id,
        "User ID",
    )

    validate_positive_integer(
        top_k,
        "Top K",
    )

    if top_k > MAX_TOP_K:

        raise ValueError(
            f"Top K cannot exceed {MAX_TOP_K}."
        )

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    query = query.strip()

    if not query:

        raise ValueError(
            "Query cannot be empty."
        )

    # Step 2: Apply shared SQL authorization.

    filters = build_authorized_filters(
        db=db,
        user_id=user_id,
        document_id=document_id,
    )

    # Fail closed.

    if filters is None:

        return []

    # Step 3: Fetch authorized chunks only.

    stored_chunks = collection.get(
        where=filters,
        include=[
            "documents",
            "metadatas",
        ],
    )

    chunk_ids = stored_chunks["ids"]

    if not chunk_ids:

        return []

    chunks = stored_chunks["documents"]
    metadatas = stored_chunks["metadatas"]

    # Step 4: Verify retrieved data consistency.

    if chunks is None or metadatas is None:

        raise RuntimeError(
            "Missing document chunk data."
        )

    if not (
        len(chunk_ids)
        == len(chunks)
        == len(metadatas)
    ):

        raise RuntimeError(
            "Retrieved chunk data is inconsistent."
        )

    if len(set(chunk_ids)) != len(chunk_ids):

        raise RuntimeError(
            "Duplicate retrieved chunk IDs."
        )

    metadata_by_id = {}

    for chunk_id, metadata in zip(
        chunk_ids,
        metadatas,
    ):

        if not isinstance(metadata, dict):

            raise RuntimeError(
                "Invalid chunk metadata."
            )

        if metadata.get("user_id") != user_id:

            raise RuntimeError(
                "Chunk ownership mismatch."
            )

        if (
            document_id is not None
            and metadata.get("document_id")
            != document_id
        ):

            raise RuntimeError(
                "Chunk document identity mismatch."
            )

        if metadata.get("has_page_metadata") is not True:

            raise RuntimeError(
                "Missing page metadata."
            )

        metadata_by_id[chunk_id] = metadata

    # Step 5: Execute BM25 lexical ranking.

    lexical_results = search_bm25(
        query=query,
        chunk_ids=chunk_ids,
        chunks=chunks,
        top_k=top_k,
    )

    # Step 6: Return ranked evidence with provenance.

    return [
        AuthorizedBM25Result(
            chunk_id=result.chunk_id,
            text=result.text,
            metadata=metadata_by_id[result.chunk_id],
            score=result.score,
            rank=result.rank,
        )
        for result in lexical_results
    ]