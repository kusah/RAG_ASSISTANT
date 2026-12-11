from sqlalchemy.orm import Session

from app.services.hybrid_retrieval_service import (
    search_hybrid_chunks,
)

from app.services.document_context_service import (
    build_document_contexts,
)

from app.services.reranking_service import (
    rerank_chunks,
    RerankedResult,
)


MAX_TOP_K = 100

DEFAULT_CANDIDATE_K = 20
DEFAULT_RERANK_K = 10


def validate_positive_integer(
    value: int,
    name: str,
) -> None:

    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value <= 0
    ):
        raise ValueError(
            f"{name} must be a positive integer."
        )


def search_reranked_chunks(
    db: Session,
    query: str,
    user_id: int,
    top_k: int = 5,
    document_id: int | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rerank_k: int = DEFAULT_RERANK_K,
    context_aware: bool = False,
) -> list[RerankedResult]:

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    validate_positive_integer(user_id, "user_id")
    validate_positive_integer(top_k, "top_k")
    validate_positive_integer(candidate_k, "candidate_k")
    validate_positive_integer(rerank_k, "rerank_k")

    if document_id is not None:
        validate_positive_integer(
            document_id,
            "document_id",
        )

    if type(context_aware) is not bool:
        raise TypeError(
            "context_aware must be a boolean."
        )

    if not (
        1 <= top_k
        <= rerank_k
        <= candidate_k
        <= MAX_TOP_K
    ):
        raise ValueError(
            "Expected top_k <= rerank_k "
            "<= candidate_k <= 100."
        )

    candidates = search_hybrid_chunks(
        db=db,
        query=query,
        user_id=user_id,
        document_id=document_id,
        top_k=rerank_k,
        candidate_k=candidate_k,
    )

    if not candidates:
        return []

    if document_id is not None:

        for candidate in candidates:

            if (
                candidate.metadata.get("document_id")
                != document_id
            ):
                raise RuntimeError(
                    "Unexpected document in retrieval results."
                )

    # Recheck authorization in both modes.

    contexts = build_document_contexts(
        db=db,
        user_id=user_id,
        candidates=candidates,
    )

    return rerank_chunks(
        query=query,
        candidates=candidates,
        top_k=top_k,
        document_contexts=(
            contexts if context_aware else None
        ),
    )