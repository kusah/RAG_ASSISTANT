from sqlalchemy.orm import Session

from app.services.embedding_service import (
    generate_embeddings,
)

from app.services.vector_store import (
    collection,
    validate_positive_integer,
)

from app.services.retrieval_service import (
    MAX_TOP_K,
)

from app.services.retrieval_authorization_service import (
    build_authorized_filters,
    DocumentAccessError,
)


def empty_search_result() -> dict:

    return {
        "ids": [[]],
        "documents": [[]],
        "metadatas": [[]],
        "distances": [[]],
    }


def search_authorized_chunks(
    db: Session,
    query: str,
    user_id: int,
    top_k: int = 3,
    document_id: int | None = None,
) -> dict:
    """
    Retrieve semantically relevant chunks from
    authorized completed documents.
    """

    # Step 1: Validate retrieval inputs.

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

    # Step 2: Obtain shared authorization filters.

    filters = build_authorized_filters(
        db=db,
        user_id=user_id,
        document_id=document_id,
    )

    # Fail closed: never perform unfiltered retrieval.

    if filters is None:

        return empty_search_result()

    # Step 3: Generate query embedding.

    query_embedding = generate_embeddings(
        [query]
    )

    # Step 4: Search only authorized vectors.

    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k,
        where=filters,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    return results