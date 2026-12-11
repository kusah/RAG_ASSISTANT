import unittest

from evaluation.metrics import (
    evaluate_retrieval,
    aggregate_metrics,
    summarize_latency,
)


class TestEvaluationMetrics(unittest.TestCase):

    def setUp(self):
        self.relevant = {(1, 1), (2, 2)}

        self.retrieved = [
            (1, 0),
            (1, 1),
            (2, 0),
            (2, 2),
            (3, 0),
        ]

    def test_perfect_retrieval(self):
        result = evaluate_retrieval(
            [(1, 1), (2, 2)],
            self.relevant,
            k=2,
        )

        self.assertEqual(result.recall, 1.0)
        self.assertEqual(result.precision, 1.0)
        self.assertEqual(result.reciprocal_rank, 1.0)
        self.assertEqual(result.hit_rate, 1.0)

    def test_partial_recall(self):
        result = evaluate_retrieval(
            self.retrieved, self.relevant, k=3
        )

        self.assertEqual(result.recall, 0.5)

    def test_precision(self):
        result = evaluate_retrieval(
            self.retrieved, self.relevant, k=3
        )

        self.assertAlmostEqual(result.precision, 1 / 3)

    def test_reciprocal_rank(self):
        result = evaluate_retrieval(
            self.retrieved, self.relevant, k=5
        )

        self.assertEqual(result.reciprocal_rank, 0.5)

    def test_hit_rate(self):
        result = evaluate_retrieval(
            self.retrieved, self.relevant, k=5
        )

        self.assertEqual(result.hit_rate, 1.0)

    def test_no_relevant_results(self):
        result = evaluate_retrieval(
            [(3, 0)], self.relevant, k=5
        )

        self.assertEqual(result.recall, 0)
        self.assertEqual(result.precision, 0)
        self.assertEqual(result.reciprocal_rank, 0)
        self.assertEqual(result.hit_rate, 0)

    def test_empty_retrieval(self):
        result = evaluate_retrieval(
            [], self.relevant, k=5
        )

        self.assertEqual(result.recall, 0)
        self.assertEqual(result.precision, 0)
        self.assertEqual(result.reciprocal_rank, 0)
        self.assertEqual(result.hit_rate, 0)

    def test_cutoff_enforced(self):
        result = evaluate_retrieval(
            self.retrieved, self.relevant, k=1
        )

        self.assertEqual(result.recall, 0)
        self.assertEqual(result.hit_rate, 0)

    def test_fixed_precision_denominator(self):
        result = evaluate_retrieval(
            [(1, 1)], self.relevant, k=5
        )

        self.assertEqual(result.precision, 0.2)

    def test_document_identity_preserved(self):
        result = evaluate_retrieval(
            [(2, 1)], {(1, 1)}, k=1
        )

        self.assertEqual(result.recall, 0)

    def test_duplicate_results_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval(
                [(1, 1), (1, 1)],
                self.relevant,
            )

    def test_empty_ground_truth_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval(
                self.retrieved, set()
            )

    def test_invalid_k_values(self):
        for k in [0, -1, -10]:
            with self.subTest(k=k):
                with self.assertRaises(ValueError):
                    evaluate_retrieval(
                        self.retrieved,
                        self.relevant,
                        k=k,
                    )

    def test_invalid_k_types(self):
        for k in [True, None, "5", 2.5]:
            with self.subTest(k=k):
                with self.assertRaises(TypeError):
                    evaluate_retrieval(
                        self.retrieved,
                        self.relevant,
                        k=k,
                    )

    def test_invalid_evidence_keys(self):
        for key in [
            (0, 1),
            (-1, 0),
            (1, -1),
            (True, 0),
            (1, False),
            ("1", 0),
            (1,),
            (1, 2, 3),
        ]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    evaluate_retrieval(
                        [key], self.relevant
                    )

    def test_invalid_relevant_key(self):
        with self.assertRaises(ValueError):
            evaluate_retrieval(
                self.retrieved, {(0, 1)}
            )

    def test_invalid_retrieved_type(self):
        with self.assertRaises(TypeError):
            evaluate_retrieval(
                tuple(self.retrieved),
                self.relevant,
            )

    def test_invalid_relevant_type(self):
        with self.assertRaises(TypeError):
            evaluate_retrieval(
                self.retrieved,
                list(self.relevant),
            )

    def test_aggregate_metrics(self):
        first = evaluate_retrieval(
            self.retrieved, self.relevant, k=5
        )

        second = evaluate_retrieval(
            [], self.relevant, k=5
        )

        result = aggregate_metrics([first, second])

        self.assertEqual(result["questions"], 2)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["precision"], 0.2)
        self.assertEqual(result["mrr"], 0.25)
        self.assertEqual(result["hit_rate"], 0.5)

    def test_mixed_k_aggregation_rejected(self):
        first = evaluate_retrieval(
            self.retrieved, self.relevant, k=1
        )

        second = evaluate_retrieval(
            self.retrieved, self.relevant, k=5
        )

        with self.assertRaises(ValueError):
            aggregate_metrics([first, second])

    def test_empty_aggregation_rejected(self):
        with self.assertRaises(ValueError):
            aggregate_metrics([])

    def test_invalid_aggregation_type(self):
        with self.assertRaises(TypeError):
            aggregate_metrics([None])

    def test_latency_statistics(self):
        result = summarize_latency(
            [0.1, 0.2, 0.3, 0.4, 0.5]
        )

        self.assertEqual(result["samples"], 5)
        self.assertAlmostEqual(result["mean_ms"], 300)
        self.assertAlmostEqual(result["p50_ms"], 300)
        self.assertAlmostEqual(result["p95_ms"], 480)
        self.assertAlmostEqual(result["min_ms"], 100)
        self.assertAlmostEqual(result["max_ms"], 500)

    def test_single_latency_sample(self):
        result = summarize_latency([0.25])

        self.assertEqual(result["p50_ms"], 250)
        self.assertEqual(result["p95_ms"], 250)

    def test_zero_latency(self):
        result = summarize_latency([0.0])

        self.assertEqual(result["mean_ms"], 0)

    def test_empty_latency_rejected(self):
        with self.assertRaises(ValueError):
            summarize_latency([])

    def test_invalid_latency_rejected(self):
        for value in [
            -1,
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            None,
            "0.5",
        ]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    summarize_latency([value])


if __name__ == "__main__":
    unittest.main(verbosity=2)