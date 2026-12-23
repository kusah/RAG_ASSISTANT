
import re
import unicodedata

from collections import defaultdict
from time import perf_counter

import torch

from app.services.entity_relevance_service import (
    ENTITY_ALIASES,
)

from app.services.extractive_answer_service import (
    SentenceCandidate,
    score_sentences,
)

from evaluation.offline_qa.relevance_benchmark import (
    load_dataset,
    evaluate_configuration,
    print_metrics,
)


THRESHOLDS = (-3.0, -2.0, -1.0, 0.0, 1.0)


def build_replacement_patterns():

    aliases = []

    for entity, variations in ENTITY_ALIASES.items():

        for alias in variations:

            aliases.append((alias, entity))

    aliases.sort(
        key=lambda item: (-len(item[0]), item[0])
    )

    return [
        (
            re.compile(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                flags=re.IGNORECASE,
            ),
            entity,
        )
        for alias, entity in aliases
    ]


PATTERNS = build_replacement_patterns()


def canonicalize(text):

    text = unicodedata.normalize("NFKC", text)
    text = " ".join(text.split())

    for pattern, entity in PATTERNS:

        text = pattern.sub(entity, text)

    return text


def score_configuration(dataset, normalize=False):

    groups = defaultdict(list)

    for row in dataset:

        groups[row["query"]].append(row)

    results = []

    start = perf_counter()

    for query, rows in groups.items():

        model_query = (
            canonicalize(query)
            if normalize
            else query
        )

        candidates = [
            SentenceCandidate(
                text=(
                    canonicalize(row["sentence"])
                    if normalize
                    else row["sentence"]
                ),
                evidence_ids=(f"E{i}",),
            )
            for i, row in enumerate(rows, start=1)
        ]

        scores = score_sentences(
            query=model_query,
            candidates=candidates,
        )

        for row, score in zip(rows, scores):

            results.append({
                **row,
                "model_score": float(score),
            })

    elapsed = (perf_counter() - start) * 1000

    return results, elapsed


def evaluate_threshold(rows, threshold):

    # Shift scores because the existing benchmark
    # uses a fixed acceptance threshold of zero.

    adjusted = [
        {
            **row,
            "model_score": (
                row["model_score"] - threshold
            ),
        }
        for row in rows
    ]

    return evaluate_configuration(
        adjusted,
        mode="baseline",
    )


def main():

    torch.set_num_threads(2)

    dataset = load_dataset()

    tuning_data = [
        row for row in dataset
        if row["split"] != "test"
    ]

    # Warm up the model before measuring latency.

    score_sentences(
        query="Model warmup",
        candidates=[
            SentenceCandidate(
                text="Model initialization.",
                evidence_ids=("E1",),
            )
        ],
    )

    baseline, baseline_ms = score_configuration(
        tuning_data,
        normalize=False,
    )

    normalized, normalized_ms = score_configuration(
        tuning_data,
        normalize=True,
    )

    for split in ("development", "validation"):

        print("\n" + "=" * 70)
        print("SPLIT:", split.upper())
        print("=" * 70)

        for name, results in [
            ("Original", baseline),
            ("Canonicalized", normalized),
        ]:

            rows = [
                row for row in results
                if row["split"] == split
            ]

            for threshold in THRESHOLDS:

                metrics = evaluate_threshold(
                    rows,
                    threshold,
                )

                print_metrics(
                    f"{name} | Threshold={threshold}",
                    metrics,
                )

    print("\n" + "=" * 70)
    print("VALIDATION SCORE CHANGES")
    print("=" * 70)

    original_by_id = {
        row["id"]: row
        for row in baseline
    }

    for row in normalized:

        if row["split"] != "validation":
            continue

        original = original_by_id[row["id"]]

        old_score = original["model_score"]
        new_score = row["model_score"]

        if (
            abs(new_score - old_score) < 0.0001
            and (old_score >= 0) == row["relevant"]
        ):
            continue

        print("\nID:", row["id"])
        print("Query:", row["query"])
        print("Original:", row["sentence"])
        print(
            "Canonicalized:",
            canonicalize(row["sentence"]),
        )
        print("Expected:", row["relevant"])
        print(f"Old score: {old_score:.6f}")
        print(f"New score: {new_score:.6f}")
        print(f"Change: {new_score-old_score:+.6f}")

    print("\n" + "=" * 70)
    print("PERFORMANCE")
    print("=" * 70)

    print(
        f"Original: "
        f"{baseline_ms / len(tuning_data):.4f} ms/pair"
    )

    print(
        f"Canonicalized: "
        f"{normalized_ms / len(tuning_data):.4f} ms/pair"
    )

    print("\nReserved test split: NOT EVALUATED")
    print("Canonicalization experiment: COMPLETED")


if __name__ == "__main__":
    main()
