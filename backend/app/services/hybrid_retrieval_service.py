from dataclasses import dataclass
from math import isfinite

from sqlalchemy.orm import Session

from app.services.authorized_retrieval_service import (
    search_authorized_chunks,
)

from app.services.authorized_bm25_service import (
    search_authorized_bm25,
)

from app.services.rrf_service import (
    reciprocal_rank_fusion,
    DEFAULT_RRF_K,
    MAX_TOP_K,
)

from app.services.vector_store import (
    validate_positive_integer,
)


DEFAULT_CANDIDATE_K = 20


@dataclass(frozen=True)
class HybridRetrievalResult:

    chunk_id: str
    text: str
    metadata: dict
    score: float
    rank: int
    source_ranks: dict[str, int]
    vector_distance: float | None
    bm25_score: float | None


def search_hybrid_chunks(
    db: Session,
    query: str,
    user_id: int,
    top_k: int = 5,
    document_id: int | None = None,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rrf_k: int = DEFAULT_RRF_K,
) -> list[HybridRetrievalResult]:
    """
    Combine authorized semantic and lexical retrieval
    using Reciprocal Rank Fusion.
    """

    # Step 1: Validate inputs.

    validate_positive_integer(user_id, "User ID")
    validate_positive_integer(top_k, "Top K")
    validate_positive_integer(candidate_k, "Candidate K")
    validate_positive_integer(rrf_k, "RRF constant")

    if document_id is not None:

        validate_positive_integer(
            document_id,
            "Document ID",
        )

    if top_k > MAX_TOP_K:

        raise ValueError(
            f"Top K cannot exceed {MAX_TOP_K}."
        )

    if candidate_k > MAX_TOP_K:

        raise ValueError(
            f"Candidate K cannot exceed {MAX_TOP_K}."
        )

    if candidate_k < top_k:

        raise ValueError(
            "Candidate K must be at least Top K."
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

    # Step 2: Authorized semantic retrieval.

    vector_results = search_authorized_chunks(
        db=db,
        query=query,
        user_id=user_id,
        top_k=candidate_k,
        document_id=document_id,
    )

    # Step 3: Authorized lexical retrieval.

    bm25_results = search_authorized_bm25(
        db=db,
        query=query,
        user_id=user_id,
        top_k=candidate_k,
        document_id=document_id,
    )

    # Step 4: Extract vector retrieval data.

    vector_ids = vector_results["ids"][0]
    vector_texts = vector_results["documents"][0]
    vector_metadatas = vector_results["metadatas"][0]
    vector_distances = vector_results["distances"][0]

    if not (
        len(vector_ids)
        == len(vector_texts)
        == len(vector_metadatas)
        == len(vector_distances)
    ):

        raise RuntimeError(
            "Inconsistent vector retrieval results."
        )

    evidence_by_id = {}

    def validate_evidence(text, metadata):

        if not isinstance(text, str) or not text.strip():

            raise RuntimeError(
                "Invalid evidence text."
            )

        if not isinstance(metadata, dict):

            raise RuntimeError(
                "Invalid evidence metadata."
            )

        if metadata.get("user_id") != user_id:

            raise RuntimeError(
                "Evidence ownership mismatch."
            )

        if (
            document_id is not None
            and metadata.get("document_id")
            != document_id
        ):

            raise RuntimeError(
                "Evidence document mismatch."
            )

        if metadata.get("has_page_metadata") is not True:

            raise RuntimeError(
                "Missing evidence page metadata."
            )

    # Step 5: Register semantic evidence.

    for chunk_id, text, metadata, distance in zip(
        vector_ids,
        vector_texts,
        vector_metadatas,
        vector_distances,
    ):

        validate_evidence(text, metadata)

        if not isfinite(distance):

            raise RuntimeError(
                "Non-finite vector distance."
            )

        if chunk_id in evidence_by_id:

            raise RuntimeError(
                "Duplicate vector chunk ID."
            )

        evidence_by_id[chunk_id] = {
            "text": text,
            "metadata": dict(metadata),
            "vector_distance": float(distance),
            "bm25_score": None,
        }

    # Step 6: Register lexical evidence.

    bm25_ids = []

    for result in bm25_results:

        validate_evidence(
            result.text,
            result.metadata,
        )

        if not isfinite(result.score):

            raise RuntimeError(
                "Non-finite BM25 score."
            )

        chunk_id = result.chunk_id

        bm25_ids.append(chunk_id)

        if chunk_id in evidence_by_id:

            existing = evidence_by_id[chunk_id]

            if (
                existing["text"] != result.text
                or existing["metadata"] != result.metadata
            ):

                raise RuntimeError(
                    "Conflicting evidence across "
                    "retrieval sources."
                )

            existing["bm25_score"] = float(
                result.score
            )

        else:

            evidence_by_id[chunk_id] = {
                "text": result.text,
                "metadata": dict(result.metadata),
                "vector_distance": None,
                "bm25_score": float(result.score),
            }

    # Step 7: Combine source rankings.

    fused_results = reciprocal_rank_fusion(
        rankings={
            "vector": vector_ids,
            "bm25": bm25_ids,
        },
        top_k=top_k,
        k=rrf_k,
    )

    # Step 8: Return unified evidence.

    return [
        HybridRetrievalResult(
            chunk_id=result.chunk_id,
            text=evidence_by_id[result.chunk_id]["text"],
            metadata=evidence_by_id[result.chunk_id]["metadata"],
            score=result.score,
            rank=result.rank,
            source_ranks=dict(result.source_ranks),
            vector_distance=evidence_by_id[
                result.chunk_id
            ]["vector_distance"],
            bm25_score=evidence_by_id[
                result.chunk_id
            ]["bm25_score"],
        )
        for result in fused_results
    ]