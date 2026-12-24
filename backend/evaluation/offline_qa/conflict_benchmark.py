
import json

from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from app.services.nli_provider import get_nli_provider


DATASET_PATH = Path(__file__).with_name(
    "conflict_dataset.json"
)

THRESHOLD = 0.8

ACTIVE_SPLITS = {
    "development",
    "validation",
}

CONFIGURATIONS = (
    "B0_no_conflict",
    "B1_forward_argmax",
    "B2_forward_threshold",
    "B3_either_direction",
    "B4_both_directions",
)


def load_dataset():

    with DATASET_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        dataset = json.load(file)

    if not isinstance(dataset, list):
        raise ValueError("Invalid dataset structure.")

    if len(dataset) != 50:
        raise ValueError("Expected exactly 50 pairs.")

    ids = set()
    seen_pairs = set()
    statement_splits = {}

    for row in dataset:

        if row["id"] in ids:
            raise ValueError("Duplicate dataset ID.")

        ids.add(row["id"])

        if type(row["conflict"]) is not bool:
            raise ValueError("Invalid conflict label.")

        if row["split"] not in {
            "development",
            "validation",
            "test",
        }:
            raise ValueError("Invalid dataset split.")

        normalized = []

        for field in ("statement_a", "statement_b"):

            value = row[field]

            if not isinstance(value, str):
                raise ValueError("Invalid statement type.")

            if not value.strip():
                raise ValueError("Empty statement.")

            statement = " ".join(
                value.casefold().split()
            )

            normalized.append(statement)

            previous = statement_splits.get(
                statement
            )

            if (
                previous is not None
                and previous != row["split"]
            ):
                raise ValueError(
                    "Cross-split statement leakage."
                )

            statement_splits[statement] = row["split"]

        if normalized[0] == normalized[1]:
            raise ValueError("Identical statements.")

        pair = tuple(sorted(normalized))

        if pair in seen_pairs:
            raise ValueError("Duplicate statement pair.")

        seen_pairs.add(pair)

    expected_splits = {
        "development": 20,
        "validation": 15,
        "test": 15,
    }

    actual_splits = Counter(
        row["split"] for row in dataset
    )

    if actual_splits != expected_splits:
        raise ValueError("Invalid split distribution.")

    expected_conflicts = {
        "development": 6,
        "validation": 4,
        "test": 4,
    }

    actual_conflicts = Counter(
        row["split"]
        for row in dataset
        if row["conflict"]
    )

    if actual_conflicts != expected_conflicts:
        raise ValueError("Invalid label distribution.")

    return dataset


def score_dataset(dataset):

    if not dataset:
        raise ValueError("Empty evaluation dataset.")

    if any(
        row["split"] not in ACTIVE_SPLITS
        for row in dataset
    ):
        raise ValueError(
            "Reserved test inference is prohibited."
        )

    provider = get_nli_provider()

    print("\nInitializing and warming up NLI model...")

    warmup_start = perf_counter()

    provider.predict(
        premise="The system accepts documents.",
        hypothesis="Documents are accepted.",
    )

    warmup_ms = (
        perf_counter() - warmup_start
    ) * 1000

    print(f"Initialization + warmup: {warmup_ms:.2f} ms")

    results = []

    benchmark_start = perf_counter()

    for index, row in enumerate(dataset, start=1):

        statement_a = row["statement_a"]
        statement_b = row["statement_b"]

        start = perf_counter()

        forward = provider.predict(
            premise=statement_a,
            hypothesis=statement_b,
        )

        forward_ms = (
            perf_counter() - start
        ) * 1000

        start = perf_counter()

        reverse = provider.predict(
            premise=statement_b,
            hypothesis=statement_a,
        )

        reverse_ms = (
            perf_counter() - start
        ) * 1000

        results.append({
            **row,
            "forward": forward.model_dump(),
            "reverse": reverse.model_dump(),
            "forward_label": forward.predicted_label,
            "reverse_label": reverse.predicted_label,
            "forward_ms": forward_ms,
            "reverse_ms": reverse_ms,
        })

        print(
            f"[{index:02d}/{len(dataset)}] "
            f"{row['id']} | "
            f"forward={forward.contradiction:.6f} | "
            f"reverse={reverse.contradiction:.6f}"
        )

    elapsed_ms = (
        perf_counter() - benchmark_start
    ) * 1000

    return results, warmup_ms, elapsed_ms


def predict_conflict(
    row,
    configuration,
    threshold=THRESHOLD,
):

    forward = row["forward"]["contradiction"]
    reverse = row["reverse"]["contradiction"]

    if configuration == "B0_no_conflict":
        return False

    if configuration == "B1_forward_argmax":

        return (
            row["forward_label"] == "contradiction"
        )

    if configuration == "B2_forward_threshold":
        return forward >= threshold

    if configuration == "B3_either_direction":
        return max(forward, reverse) >= threshold

    if configuration == "B4_both_directions":
        return min(forward, reverse) >= threshold

    raise ValueError("Unknown benchmark configuration.")


def calculate_metrics(labels, predictions):

    if not labels:
        raise ValueError("Empty metric input.")

    if len(labels) != len(predictions):
        raise ValueError("Metric input length mismatch.")

    tp = tn = fp = fn = 0

    for actual, predicted in zip(
        labels,
        predictions,
    ):

        if actual and predicted:
            tp += 1

        elif not actual and not predicted:
            tn += 1

        elif not actual and predicted:
            fp += 1

        else:
            fn += 1

    accuracy = (tp + tn) / len(labels)

    precision = (
        tp / (tp + fp)
        if tp + fp else 0.0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0.0
    )

    specificity = (
        tn / (tn + fp)
        if tn + fp else 0.0
    )

    f1 = (
        2 * precision * recall
        / (precision + recall)
        if precision + recall else 0.0
    )

    balanced_accuracy = (
        recall + specificity
    ) / 2

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def evaluate_configuration(
    rows,
    configuration,
    threshold=THRESHOLD,
):

    labels = [
        row["conflict"] for row in rows
    ]

    predictions = [
        predict_conflict(
            row,
            configuration,
            threshold,
        )
        for row in rows
    ]

    return calculate_metrics(
        labels,
        predictions,
    )


def print_metrics(configuration, metrics):

    print(f"\n{configuration}")

    for name in (
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1",
        "balanced_accuracy",
    ):

        print(
            f"{name:20s}: {metrics[name]:.4f}"
        )

    print(
        f"TP={metrics['tp']} | "
        f"TN={metrics['tn']} | "
        f"FP={metrics['fp']} | "
        f"FN={metrics['fn']}"
    )


def print_errors(rows, configuration):

    print("\n" + "=" * 60)
    print("ERROR ANALYSIS:", configuration)
    print("=" * 60)

    error_count = 0

    for row in rows:

        prediction = predict_conflict(
            row,
            configuration,
        )

        actual = row["conflict"]

        if prediction == actual:
            continue

        error_count += 1

        error_type = (
            "FALSE POSITIVE"
            if prediction else "FALSE NEGATIVE"
        )

        print(f"\n{row['id']} | {error_type}")
        print("Split:", row["split"])
        print("Category:", row["category"])
        print("A:", row["statement_a"])
        print("B:", row["statement_b"])
        print("Expected conflict:", actual)
        print("Predicted conflict:", prediction)

        print(
            "Forward contradiction:",
            f"{row['forward']['contradiction']:.6f}",
        )

        print(
            "Reverse contradiction:",
            f"{row['reverse']['contradiction']:.6f}",
        )

        print("Label reason:", row["reason"])

    print("\nTotal errors:", error_count)


def print_category_errors(rows):

    print("\n" + "=" * 60)
    print("ERROR COUNTS BY CATEGORY")
    print("=" * 60)

    categories = sorted({
        row["category"] for row in rows
    })

    for configuration in CONFIGURATIONS:

        print(f"\n{configuration}")

        for category in categories:

            selected = [
                row for row in rows
                if row["category"] == category
            ]

            errors = sum(
                predict_conflict(
                    row,
                    configuration,
                ) != row["conflict"]
                for row in selected
            )

            print(
                f"{category:15s}: "
                f"{errors}/{len(selected)} errors"
            )


def main():

    previous_threads = torch.get_num_threads()

    torch.set_num_threads(2)

    try:

        dataset = load_dataset()

        active_dataset = [
            row for row in dataset
            if row["split"] in ACTIVE_SPLITS
        ]

        if len(active_dataset) != 35:
            raise ValueError(
                "Expected 35 active benchmark pairs."
            )

        print("=" * 60)
        print("VERITASRAG CONFLICT BENCHMARK")
        print("=" * 60)

        print("Dataset validation: PASS")
        print("Total pairs:", len(dataset))
        print("Active pairs:", len(active_dataset))
        print("Reserved test pairs: 15")
        print("Contradiction threshold:", THRESHOLD)
        print("CPU threads:", torch.get_num_threads())

        results, warmup_ms, elapsed_ms = score_dataset(
            active_dataset
        )

        for split in (
            "development",
            "validation",
        ):

            rows = [
                row for row in results
                if row["split"] == split
            ]

            print("\n" + "=" * 60)
            print(split.upper(), "RESULTS")
            print("=" * 60)

            for configuration in CONFIGURATIONS:

                metrics = evaluate_configuration(
                    rows,
                    configuration,
                )

                print_metrics(
                    configuration,
                    metrics,
                )

        validation_rows = [
            row for row in results
            if row["split"] == "validation"
        ]

        for configuration in CONFIGURATIONS[1:]:

            print_errors(
                validation_rows,
                configuration,
            )

        print_category_errors(validation_rows)

        mean_forward = sum(
            row["forward_ms"]
            for row in results
        ) / len(results)

        mean_reverse = sum(
            row["reverse_ms"]
            for row in results
        ) / len(results)

        print("\n" + "=" * 60)
        print("PERFORMANCE SUMMARY")
        print("=" * 60)

        print("Scored pairs:", len(results))

        print(
            "Benchmark NLI predictions:",
            len(results) * 2,
        )

        print("Additional warmup predictions: 1")

        print(
            f"Initialization + warmup: "
            f"{warmup_ms:.2f} ms"
        )

        print(
            f"Mean forward latency: "
            f"{mean_forward:.2f} ms"
        )

        print(
            f"Mean reverse latency: "
            f"{mean_reverse:.2f} ms"
        )

        print(
            f"Mean bidirectional latency: "
            f"{mean_forward + mean_reverse:.2f} ms"
        )

        print(
            f"Benchmark wall time: "
            f"{elapsed_ms / 1000:.3f} seconds"
        )

        print("\nReserved test inference: NOT EXECUTED")
        print("Baseline benchmark: COMPLETED")

    finally:

        torch.set_num_threads(previous_threads)


if __name__ == "__main__":
    main()
