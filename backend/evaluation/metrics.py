from dataclasses import dataclass
from statistics import mean
from math import isfinite


EvidenceKey = tuple[int, int]


@dataclass(frozen=True)
class RetrievalMetrics:

    k: int
    recall: float
    precision: float
    reciprocal_rank: float
    hit_rate: float


def validate_k(k: int) -> None:

    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError("K must be an integer.")

    if k <= 0:
        raise ValueError("K must be positive.")


def validate_evidence_key(key: EvidenceKey) -> None:

    if not isinstance(key, tuple) or len(key) != 2:
        raise ValueError(
            "Evidence key must contain document ID "
            "and chunk index."
        )

    document_id, chunk_index = key

    if type(document_id) is not int or document_id <= 0:
        raise ValueError("Invalid document ID.")

    if type(chunk_index) is not int or chunk_index < 0:
        raise ValueError("Invalid chunk index.")


def evaluate_retrieval(
    retrieved: list[EvidenceKey],
    relevant: set[EvidenceKey],
    k: int = 5,
) -> RetrievalMetrics:

    validate_k(k)

    if not isinstance(retrieved, list):
        raise TypeError("Retrieved evidence must be a list.")

    if not isinstance(relevant, set):
        raise TypeError("Relevant evidence must be a set.")

    if not relevant:
        raise ValueError(
            "Answerable questions require relevant evidence."
        )

    for key in retrieved:
        validate_evidence_key(key)

    for key in relevant:
        validate_evidence_key(key)

    if len(retrieved) != len(set(retrieved)):
        raise ValueError(
            "Retrieved evidence contains duplicate keys."
        )

    top_results = retrieved[:k]

    relevant_hits = set(top_results) & relevant

    recall = len(relevant_hits) / len(relevant)

    precision = len(relevant_hits) / k

    reciprocal_rank = 0.0

    for rank, key in enumerate(top_results, start=1):

        if key in relevant:

            reciprocal_rank = 1.0 / rank

            break

    hit_rate = float(bool(relevant_hits))

    return RetrievalMetrics(
        k=k,
        recall=recall,
        precision=precision,
        reciprocal_rank=reciprocal_rank,
        hit_rate=hit_rate,
    )


def aggregate_metrics(
    results: list[RetrievalMetrics],
) -> dict:

    if not results:
        raise ValueError("No evaluation results provided.")

    if not all(
        isinstance(result, RetrievalMetrics)
        for result in results
    ):
        raise TypeError("Invalid evaluation result.")

    k_values = {result.k for result in results}

    if len(k_values) != 1:
        raise ValueError(
            "Cannot aggregate different K values."
        )

    k = results[0].k

    return {
        "k": k,
        "questions": len(results),
        "recall": mean(r.recall for r in results),
        "precision": mean(r.precision for r in results),
        "mrr": mean(r.reciprocal_rank for r in results),
        "hit_rate": mean(r.hit_rate for r in results),
    }


def summarize_latency(
    durations: list[float],
) -> dict:

    if not durations:
        raise ValueError("No latency measurements provided.")

    for duration in durations:

        if (
            isinstance(duration, bool)
            or not isinstance(duration, (int, float))
            or not isfinite(duration)
            or duration < 0
        ):
            raise ValueError("Invalid latency measurement.")

    ordered = sorted(durations)

    def percentile(p: float) -> float:

        position = (len(ordered) - 1) * p

        lower = int(position)

        upper = min(lower + 1, len(ordered) - 1)

        fraction = position - lower

        return (
            ordered[lower]
            + fraction * (ordered[upper] - ordered[lower])
        )

    return {
        "samples": len(durations),
        "mean_ms": mean(durations) * 1000,
        "min_ms": min(durations) * 1000,
        "max_ms": max(durations) * 1000,
        "p50_ms": percentile(0.50) * 1000,
        "p95_ms": percentile(0.95) * 1000,
    }