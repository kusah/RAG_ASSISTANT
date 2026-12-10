from dataclasses import dataclass
from math import fsum


DEFAULT_RRF_K = 60
MAX_TOP_K = 100


@dataclass(frozen=True)
class RRFResult:

    chunk_id: str
    score: float
    rank: int
    source_ranks: dict[str, int]


def reciprocal_rank_fusion(
    rankings: dict[str, list[str]],
    top_k: int = 10,
    k: int = DEFAULT_RRF_K,
) -> list[RRFResult]:
    """
    Combine independent ranked retrieval results
    using Reciprocal Rank Fusion.

    Rankings contain chunk IDs ordered from
    most relevant to least relevant.
    """

    # Step 1: Validate inputs.

    if not isinstance(rankings, dict):

        raise TypeError(
            "Rankings must be a dictionary."
        )

    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k <= 0
    ):

        raise ValueError(
            "RRF constant must be a positive integer."
        )

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):

        raise ValueError(
            "Top K must be a positive integer."
        )

    if top_k > MAX_TOP_K:

        raise ValueError(
            f"Top K cannot exceed {MAX_TOP_K}."
        )

    # Step 2: Collect source-specific rankings.

    chunk_source_ranks: dict[
        str, dict[str, int]
    ] = {}

    for source, chunk_ids in rankings.items():

        if (
            not isinstance(source, str)
            or not source.strip()
        ):

            raise ValueError(
                "Invalid ranking source."
            )

        if not isinstance(chunk_ids, list):

            raise TypeError(
                "Source rankings must be lists."
            )

        seen = set()

        for rank, chunk_id in enumerate(
            chunk_ids,
            start=1,
        ):

            if (
                not isinstance(chunk_id, str)
                or not chunk_id.strip()
            ):

                raise ValueError(
                    "Invalid chunk ID."
                )

            if chunk_id in seen:

                raise ValueError(
                    f"Duplicate chunk ID in source: {source}"
                )

            seen.add(chunk_id)

            if chunk_id not in chunk_source_ranks:

                chunk_source_ranks[chunk_id] = {}

            chunk_source_ranks[chunk_id][source] = rank

    # Step 3: Calculate RRF scores.

    fused_scores = {}

    for chunk_id, source_ranks in (
        chunk_source_ranks.items()
    ):

        fused_scores[chunk_id] = fsum(
            1.0 / (k + rank)
            for rank in source_ranks.values()
        )

    # Step 4: Deterministic ranking.

    ranked_chunk_ids = sorted(
        fused_scores,
        key=lambda chunk_id: (
            -fused_scores[chunk_id],
            chunk_id,
        ),
    )[:top_k]

    # Step 5: Return unified ranked results.

    return [
        RRFResult(
            chunk_id=chunk_id,
            score=fused_scores[chunk_id],
            rank=rank,
            source_ranks=dict(
                chunk_source_ranks[chunk_id]
            ),
        )
        for rank, chunk_id in enumerate(
            ranked_chunk_ids,
            start=1,
        )
    ]