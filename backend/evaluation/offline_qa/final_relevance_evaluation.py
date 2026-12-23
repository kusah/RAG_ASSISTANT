
import torch

from evaluation.offline_qa.relevance_benchmark import (
    load_dataset,
    print_metrics,
)

from evaluation.offline_qa.canonicalization_experiment import (
    score_configuration,
    evaluate_threshold,
)

from app.services.extractive_answer_service import (
    SentenceCandidate,
    score_sentences,
)


SELECTED_THRESHOLD = 0.0


def print_errors(rows, name):

    print(f"\n{name} ERROR ANALYSIS")

    errors = 0

    for row in rows:

        predicted = (
            row["model_score"] >= SELECTED_THRESHOLD
        )

        if predicted == row["relevant"]:
            continue

        errors += 1

        print("\nID:", row["id"])

        print(
            "Error:",
            "FALSE NEGATIVE"
            if row["relevant"]
            else "FALSE POSITIVE",
        )

        print("Query:", row["query"])
        print("Sentence:", row["sentence"])
        print("Expected:", row["relevant"])
        print("Predicted:", predicted)
        print(f"Score: {row['model_score']:.6f}")

    print("\nTotal errors:", errors)


def main():

    torch.set_num_threads(2)

    dataset = load_dataset()

    test_data = [
        row for row in dataset
        if row["split"] == "test"
    ]

    if len(test_data) != 15:
        raise ValueError("Unexpected test dataset size.")

    print("FINAL RESERVED TEST EVALUATION")
    print("Test examples:", len(test_data))
    print("Selected threshold:", SELECTED_THRESHOLD)
    print("Hard entity filtering: DISABLED")
    print("Soft entity penalty: DISABLED")

    # Warm up the cached model.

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
        test_data,
        normalize=False,
    )

    improved, improved_ms = score_configuration(
        test_data,
        normalize=True,
    )

    baseline_metrics = evaluate_threshold(
        baseline,
        SELECTED_THRESHOLD,
    )

    improved_metrics = evaluate_threshold(
        improved,
        SELECTED_THRESHOLD,
    )

    print("\n" + "=" * 65)

    print_metrics(
        "BASELINE - ORIGINAL TEXT",
        baseline_metrics,
    )

    print("\n" + "=" * 65)

    print_metrics(
        "EXPERIMENTAL - CANONICALIZED TEXT",
        improved_metrics,
    )

    print("\n" + "=" * 65)
    print("METRIC IMPROVEMENTS")
    print("=" * 65)

    for metric in (
        "accuracy",
        "precision",
        "recall",
        "f1",
        "recall_at_3",
        "mrr_at_3",
    ):

        difference = (
            improved_metrics[metric]
            - baseline_metrics[metric]
        ) * 100

        print(
            f"{metric:15s}: "
            f"{difference:+.2f} percentage points"
        )

    print_errors(baseline, "BASELINE")
    print_errors(improved, "CANONICALIZED")

    print("\n" + "=" * 65)
    print("PERFORMANCE")
    print("=" * 65)

    print(
        f"Original: "
        f"{baseline_ms / len(test_data):.4f} ms/pair"
    )

    print(
        f"Canonicalized: "
        f"{improved_ms / len(test_data):.4f} ms/pair"
    )

    print("\nFinal relevance evaluation: COMPLETED")


if __name__ == "__main__":
    main()
