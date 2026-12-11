from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch

from sentence_transformers import CrossEncoder

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L2-v2"

MAX_SEQUENCE_LENGTH = 256
DEFAULT_BATCH_SIZE = 1
MAX_TOP_K = 100
MAX_CANDIDATES = 100
MAX_CONTEXT_LENGTH = 200

@dataclass(frozen=True)
class RerankedResult:

    chunk_id: str
    text: str
    metadata: dict

    rank: int
    reranker_score: float

    hybrid_rank: int
    hybrid_score: float

    source_ranks: dict[str, int]

    vector_distance: float | None
    bm25_score: float | None


@lru_cache(maxsize=1)
def get_reranker_model():

    return CrossEncoder(
        MODEL_NAME,
        device="cpu",
        max_length=MAX_SEQUENCE_LENGTH,
    )


def rerank_chunks(
    query: str,
    candidates: list[HybridRetrievalResult],
    top_k: int = 5,
    batch_size: int = DEFAULT_BATCH_SIZE,
    document_contexts: dict[str, str] | None = None,
) -> list[RerankedResult]:

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or not 1 <= top_k <= MAX_TOP_K
    ):
        raise ValueError("Invalid top_k.")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or not 1 <= batch_size <= 32
    ):
        raise ValueError("Invalid batch size.")

    if not isinstance(candidates, list):
        raise TypeError("Candidates must be a list.")

    if len(candidates) > MAX_CANDIDATES:
        raise ValueError("Too many candidates.")

    if (
        document_contexts is not None
        and not isinstance(document_contexts, dict)
    ):
        raise TypeError(
            "Document contexts must be a dictionary."
        )

    if not candidates:

        if document_contexts:
            raise ValueError(
                "Contexts supplied without candidates."
            )

        return []

    seen_ids = set()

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

        if candidate.chunk_id in seen_ids:
            raise ValueError("Duplicate chunk ID.")

        seen_ids.add(candidate.chunk_id)

        if (
            not isinstance(candidate.text, str)
            or not candidate.text.strip()
        ):
            raise ValueError("Invalid evidence text.")

        if not isinstance(candidate.metadata, dict):
            raise ValueError("Invalid evidence metadata.")

        if (
            candidate.metadata.get("has_page_metadata")
            is not True
        ):
            raise ValueError("Missing page provenance.")

        if (
            isinstance(candidate.rank, bool)
            or not isinstance(candidate.rank, int)
            or candidate.rank <= 0
        ):
            raise ValueError("Invalid hybrid rank.")

        if not np.isfinite(candidate.score):
            raise ValueError("Invalid hybrid score.")

    if document_contexts is not None:

        if set(document_contexts) != seen_ids:
            raise ValueError(
                "Document contexts must match candidate IDs."
            )

        for context in document_contexts.values():

            if not isinstance(context, str):
                raise TypeError(
                    "Document context must be a string."
                )

            if len(context) > MAX_CONTEXT_LENGTH:
                raise ValueError(
                    "Document context is too long."
                )

            if any(
                ord(char) < 32 or ord(char) == 127
                for char in context
            ):
                raise ValueError(
                    "Invalid context characters."
                )

    pairs = []

    for candidate in candidates:

        evidence_text = candidate.text

        if document_contexts is not None:

            context = document_contexts[
                candidate.chunk_id
            ].strip()

            if context:

                evidence_text = (
                    f"Document: {context}\n\n"
                    f"{candidate.text}"
                )

        pairs.append(
            (query, evidence_text)
        )

    model = get_reranker_model()

    with torch.inference_mode():

        scores = model.predict(
            pairs,
            batch_size=batch_size,
            show_progress_bar=False,
        )

    scores = np.asarray(
        scores,
        dtype=np.float64,
    )

    if scores.shape != (len(candidates),):
        raise RuntimeError(
            "Unexpected reranker output shape."
        )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "Reranker returned non-finite scores."
        )

    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda index: (
            -float(scores[index]),
            candidates[index].rank,
            candidates[index].chunk_id,
        ),
    )[:top_k]

    results = []

    for rank, index in enumerate(
        ranked_indices,
        start=1,
    ):

        candidate = candidates[index]

        results.append(
            RerankedResult(
                chunk_id=candidate.chunk_id,
                text=candidate.text,
                metadata=dict(candidate.metadata),
                rank=rank,
                reranker_score=float(scores[index]),
                hybrid_rank=candidate.rank,
                hybrid_score=candidate.score,
                source_ranks=dict(
                    candidate.source_ranks
                ),
                vector_distance=(
                    candidate.vector_distance
                ),
                bm25_score=candidate.bm25_score,
            )
        )

    return results