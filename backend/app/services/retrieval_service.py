from app.services.vector_store import (
    collection,
    validate_positive_integer,
)

from app.services.embedding_service import (
    generate_embeddings,
)


MAX_TOP_K = 100


def search_similar_chunks(
    query: str,
    user_id: int,
    top_k: int = 3,
    document_id: int | None = None,
):
    """Search chunks within the specified user's documents."""

    validate_positive_integer(user_id, "User ID")
    validate_positive_integer(top_k, "Top K")

    if top_k > MAX_TOP_K:
        raise ValueError(
            f"Top K cannot exceed {MAX_TOP_K}."
        )

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    filters = {"user_id": user_id}

    if document_id is not None:
        validate_positive_integer(
            document_id,
            "Document ID",
        )

        filters = {
            "$and": [
                {"user_id": user_id},
                {"document_id": document_id},
            ]
        }

    query_embedding = generate_embeddings([query])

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