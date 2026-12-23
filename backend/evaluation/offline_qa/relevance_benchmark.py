
import json
from collections import defaultdict
from pathlib import Path
from time import perf_counter

import torch

from app.services.extractive_answer_service import (
    SentenceCandidate,
    score_sentences,
)

from app.services.entity_relevance_service import (
    evaluate_entity_relevance,
)


DATASET_PATH = (
    Path(__file__).resolve().parent
    / "relevance_dataset.json"
)

THRESHOLD = 0.0

PENALTIES = (1.0, 3.0, 5.0, 7.0)


def load_dataset():

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    if len(dataset) != 50:
        raise ValueError("Unexpected dataset size.")

    ids = set()
    query_splits = {}

    for item in dataset:

        if item["id"] in ids:
            raise ValueError("Duplicate example ID.")

        ids.add(item["id"])

        if type(item["relevant"]) is not bool:
            raise ValueError("Invalid relevance label.")

        if item["split"] not in {
            "development",
            "validation",
            "test",
        }:
            raise ValueError("Invalid dataset split.")

        previous = query_splits.setdefault(
            item["query"],
            item["split"],
        )

        if previous != item["split"]:
            raise ValueError("Query split leakage.")

    return dataset


def score_dataset(dataset):

    groups = defaultdict(list)

    for item in dataset:
        groups[item["query"]].append(item)

    results = []

    for query, items in groups.items():

        candidates = [
            SentenceCandidate(
                text=item["sentence"],
                evidence_ids=(f"E{i}",),
            )
            for i, item in enumerate(items, start=1)
        ]

        start = perf_counter()

        scores = score_sentences(
            query=query,
            candidates=candidates,
        )

        inference_ms = (
            perf_counter() - start
        ) * 1000

        for item, score in zip(items, scores):

            start = perf_counter()

            entity_result = evaluate_entity_relevance(
                query=query,
                sentence=item["sentence"],
            )

            entity_ms = (
                perf_counter() - start
            ) * 1000

            results.append({
                **item,
                "model_score": float(score),
                "entity_match": entity_result.is_relevant,
                "missing_entities": len(
                    entity_result.missing_entities
                ),
                "inference_ms": inference_ms / len(items),
                "entity_ms": entity_ms,
            })

    return results


def calculate_metrics(labels, predictions):

    tp = sum(
        actual and predicted
        for actual, predicted
        in zip(labels, predictions)
    )

    tn = sum(
        not actual and not predicted
        for actual, predicted
        in zip(labels, predictions)
    )

    fp = sum(
        not actual and predicted
        for actual, predicted
        in zip(labels, predictions)
    )

    fn = sum(
        actual and not predicted
        for actual, predicted
        in zip(labels, predictions)
    )

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0
    )

    return {
        "accuracy": (tp + tn) / len(labels),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_configuration(
    rows,
    mode,
    penalty=0.0,
):

    labels = []
    predictions = []
    groups = defaultdict(list)

    for row in rows:

        score = row["model_score"]

        if mode == "hard" and not row["entity_match"]:
            score = float("-inf")

        elif mode == "soft":
            score -= (
                penalty * row["missing_entities"]
            )

        predicted = score >= THRESHOLD

        labels.append(row["relevant"])
        predictions.append(predicted)

        groups[row["query"]].append(
            (score, predicted, row["relevant"])
        )

    metrics = calculate_metrics(
        labels,
        predictions,
    )

    recall_at_3 = []
    reciprocal_ranks = []

    for candidates in groups.values():

        ranked = sorted(
            candidates,
            key=lambda item: -item[0],
        )

        selected = [
            item for item in ranked
            if item[1]
        ][:3]

        relevant_count = sum(
            item[2] for item in candidates
        )

        retrieved_relevant = sum(
            item[2] for item in selected
        )

        recall_at_3.append(
            retrieved_relevant / relevant_count
            if relevant_count
            else 0
        )

        rr = next(
            (
                1 / rank
                for rank, item in enumerate(
                    selected,
                    start=1,
                )
                if item[2]
            ),
            0.0,
        )

        reciprocal_ranks.append(rr)

    metrics["recall_at_3"] = (
        sum(recall_at_3) / len(recall_at_3)
    )

    metrics["mrr_at_3"] = (
        sum(reciprocal_ranks)
        / len(reciprocal_ranks)
    )

    return metrics


def print_metrics(name, metrics):

    print(f"\n{name}")

    for key in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "recall_at_3",
        "mrr_at_3",
    ):

        print(f"{key:15s}: {metrics[key]:.4f}")

    print(
        f"TP={metrics['tp']} "
        f"TN={metrics['tn']} "
        f"FP={metrics['fp']} "
        f"FN={metrics['fn']}"
    )


def main():

    torch.set_num_threads(2)

    dataset = load_dataset()

    print("Dataset validation: PASS")
    print("Total examples:", len(dataset))

    # Do not score the reserved test split yet.

    tuning_data = [
        item for item in dataset
        if item["split"] != "test"
    ]

    results = score_dataset(tuning_data)

    configurations = [
        ("A1 Baseline", "baseline", 0.0),
        ("A2 Hard filtering", "hard", 0.0),
    ]

    configurations.extend(
        (
            f"A3 Soft penalty={penalty}",
            "soft",
            penalty,
        )
        for penalty in PENALTIES
    )

    for split in ("development", "validation"):

        rows = [
            item for item in results
            if item["split"] == split
        ]

        print("\n" + "=" * 65)
        print(f"SPLIT: {split.upper()}")
        print("Examples:", len(rows))
        print("=" * 65)

        for name, mode, penalty in configurations:

            metrics = evaluate_configuration(
                rows,
                mode,
                penalty,
            )

            print_metrics(name, metrics)

    mean_inference = sum(
        row["inference_ms"] for row in results
    ) / len(results)

    mean_entity = sum(
        row["entity_ms"] for row in results
    ) / len(results)

    print("\n" + "=" * 65)
    print("PERFORMANCE")
    print("=" * 65)

    print(
        f"Mean amortized scoring time: "
        f"{mean_inference:.4f} ms/pair"
    )

    print(
        f"Mean entity matching time: "
        f"{mean_entity:.4f} ms/pair"
    )

    print("\nReserved test split: NOT EVALUATED")
    print("Relevance benchmark: COMPLETED")


if __name__ == "__main__":
    main()
