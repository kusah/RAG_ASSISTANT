import unittest
import io

from contextlib import redirect_stdout
from unittest.mock import patch, Mock

from evaluation.offline_qa import conflict_benchmark as cb


def make_row(
    first,
    second,
    forward=0.95,
    reverse=0.95,
    conflict=True,
    split="development",
):
    return {
        "id": "REGRESSION-001",
        "category": "numerical",
        "statement_a": first,
        "statement_b": second,
        "forward": {"contradiction": forward},
        "reverse": {"contradiction": reverse},
        "forward_ms": 40.0,
        "reverse_ms": 40.0,
        "conflict": conflict,
        "split": split,
        "reason": "Synthetic regression case.",
    }


class TestConflictDecisionIntegration(unittest.TestCase):

    def test_b5_numeric_conflict(self):
        row = make_row(
            "The server has exactly 8 GB of RAM.",
            "The server has exactly 16 GB of RAM.",
        )

        self.assertIs(cb.predict_b5(row)["prediction"], True)

    def test_b5_different_entities(self):
        row = make_row(
            "The production server has 32 GB of RAM.",
            "The development server has 8 GB of RAM.",
            conflict=False,
        )

        self.assertIsNone(cb.predict_b5(row)["prediction"])

    def test_b6_recovers_expiration_conflict(self):
        row = make_row(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
        )

        self.assertIsNone(cb.predict_b5(row)["prediction"])
        self.assertIs(cb.predict_b6(row)["prediction"], True)

    def test_b6_recovers_retention_conflict(self):
        row = make_row(
            "Database backups are retained for 30 days.",
            "Database backups are retained for 90 days.",
        )

        self.assertIs(cb.predict_b6(row)["prediction"], True)

    def test_b6_scope_mismatches(self):
        cases = [
            (
                "JWT tokens expired after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens usually expire after 30 minutes.",
                "JWT tokens always expire after 60 minutes.",
            ),
            (
                "Some JWT tokens expire after 30 minutes.",
                "Other JWT tokens expire after 60 minutes.",
            ),
            (
                "Access tokens expire after 30 minutes.",
                "Refresh tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens expire after 30 seconds.",
                "JWT tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens expire after 30 minutes.",
                "JWT tokens expire after 30.0 minutes.",
            ),
            (
                "JWT tokens expire after 60 minutes.",
                "JWT tokens expire after 1 hour.",
            ),
            (
                "JWT tokens may expire after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                row = make_row(first, second)
                self.assertIsNone(
                    cb.predict_b6(row)["prediction"]
                )

    def test_b7_adversarial_qualification_cases(self):
        cases = [
            (
                "Some JWT tokens expire after 30 minutes.",
                "Some JWT tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens usually expire after 30 minutes.",
                "JWT tokens usually expire after 60 minutes.",
            ),
            (
                "JWT tokens sometimes expire after 30 minutes.",
                "JWT tokens sometimes expire after 60 minutes.",
            ),
            (
                "JWT tokens may expire after 30 minutes.",
                "JWT tokens may expire after 60 minutes.",
            ),
            (
                "JWT tokens do not expire after 30 minutes.",
                "JWT tokens do not expire after 60 minutes.",
            ),
            (
                "Some servers have 8 GB of RAM.",
                "Some servers have 16 GB of RAM.",
            ),
            (
                "Some users can upload documents.",
                "Some users cannot upload documents.",
            ),
            (
                "JWT tokens expire after approximately 30 minutes.",
                "JWT tokens expire after approximately 60 minutes.",
            ),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                row = make_row(first, second)
                self.assertIsNone(
                    cb.predict_b7(row)["prediction"]
                )

    def test_b7_preserves_valid_conflicts(self):
        cases = [
            (
                "JWT tokens expire after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
            (
                "Database backups are retained for 30 days.",
                "Database backups are retained for 90 days.",
            ),
            (
                "The server has exactly 8 GB of RAM.",
                "The server has exactly 16 GB of RAM.",
            ),
            (
                "The application supports offline mode.",
                "The application does not support offline mode.",
            ),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                row = make_row(first, second)
                self.assertIs(
                    cb.predict_b7(row)["prediction"], True
                )

    def test_low_nli_scores(self):
        row = make_row(
            "The application supports offline mode.",
            "The application supports online mode.",
            forward=0.30,
            reverse=0.40,
            conflict=False,
        )

        for predictor in [
            cb.predict_b5,
            cb.predict_b6,
            cb.predict_b7,
        ]:
            with self.subTest(predictor=predictor.__name__):
                self.assertIs(
                    predictor(row)["prediction"], False
                )

    def test_directional_disagreement(self):
        for forward, reverse in [(0.95, 0.70), (0.70, 0.95)]:
            with self.subTest(forward=forward, reverse=reverse):
                row = make_row(
                    "JWT tokens expire after 30 minutes.",
                    "JWT tokens expire after 60 minutes.",
                    forward=forward,
                    reverse=reverse,
                )

                self.assertIsNone(
                    cb.predict_b7(row)["prediction"]
                )

    def test_threshold_is_inclusive(self):
        row = make_row(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
            forward=0.80,
            reverse=0.80,
        )

        self.assertIs(cb.predict_b7(row)["prediction"], True)

    def test_statement_order_symmetry(self):
        first = "Some servers have 8 GB of RAM."
        second = "Some servers have 16 GB of RAM."

        forward = cb.predict_b7(make_row(first, second))
        reverse = cb.predict_b7(make_row(second, first))

        self.assertIsNone(forward["prediction"])
        self.assertEqual(forward, reverse)

    def test_b7_skips_detector_for_nonconflict(self):
        row = make_row(
            "The application supports offline mode.",
            "The application supports online mode.",
            forward=0.20,
            reverse=0.30,
        )

        with patch.object(
            cb, "detect_semantic_qualification"
        ) as detector:

            result = cb.predict_b7(row)

            self.assertIs(result["prediction"], False)
            detector.assert_not_called()

    def test_b7_skips_detector_for_uncertain(self):
        row = make_row(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
            forward=0.95,
            reverse=0.70,
        )

        with patch.object(
            cb, "detect_semantic_qualification"
        ) as detector:

            result = cb.predict_b7(row)

            self.assertIsNone(result["prediction"])
            detector.assert_not_called()

    def test_b7_fails_closed_on_validation_error(self):
        row = make_row(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
        )

        with patch.object(
            cb,
            "detect_semantic_qualification",
            side_effect=ValueError("Invalid claim"),
        ):
            self.assertIsNone(
                cb.predict_b7(row)["prediction"]
            )

    def test_b7_never_promotes_baseline_decisions(self):
        row = make_row(
            "Some servers have 8 GB of RAM.",
            "Some servers have 16 GB of RAM.",
        )

        for baseline, expected in [
            (True, None),
            (False, False),
            (None, None),
        ]:
            with self.subTest(baseline=baseline):
                with patch.object(
                    cb,
                    "predict_b6",
                    return_value={
                        "prediction": baseline,
                        "reason": "Simulated baseline",
                    },
                ):
                    result = cb.predict_b7(row)

                    self.assertIs(
                        result["prediction"], expected
                    )


class TestConflictMetrics(unittest.TestCase):

    def test_mixed_outcomes(self):
        metrics = cb.calculate_b5_metrics(
            [True, False, False, True, True, False],
            [True, False, True, False, None, None],
        )

        for key in [
            "tp", "tn", "fp", "fn",
            "uncertain_positive", "uncertain_negative",
        ]:
            self.assertEqual(metrics[key], 1)

        self.assertAlmostEqual(metrics["coverage"], 4 / 6)
        self.assertAlmostEqual(metrics["precision"], 0.5)
        self.assertAlmostEqual(metrics["recall"], 1 / 3)
        self.assertAlmostEqual(metrics["f1"], 0.4)

    def test_perfect_predictions(self):
        metrics = cb.calculate_b5_metrics(
            [True, False],
            [True, False],
        )

        for key in [
            "precision", "recall", "f1",
            "coverage", "selective_accuracy",
        ]:
            self.assertEqual(metrics[key], 1.0)

    def test_complete_abstention(self):
        metrics = cb.calculate_b5_metrics(
            [True, False],
            [None, None],
        )

        self.assertEqual(metrics["coverage"], 0.0)
        self.assertEqual(metrics["abstention_rate"], 1.0)
        self.assertIsNone(metrics["selective_accuracy"])
        self.assertEqual(metrics["recall"], 0.0)

    def test_invalid_metric_inputs(self):
        cases = [
            ([], []),
            ([True], [True, False]),
            ([True], ["conflict"]),
            ([1], [True]),
        ]

        for labels, predictions in cases:
            with self.subTest(
                labels=labels,
                predictions=predictions,
            ):
                with self.assertRaises(ValueError):
                    cb.calculate_b5_metrics(
                        labels, predictions
                    )


class TestBenchmarkRunner(unittest.TestCase):

    def setUp(self):
        self.row = make_row(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
        )

    def test_custom_predictor_execution(self):
        predictor = Mock(return_value={
            "prediction": True,
            "reason": "Test conflict",
        })

        output = io.StringIO()

        with redirect_stdout(output):
            metrics = cb.evaluate_b5(
                [self.row],
                predictor=predictor,
                configuration="B7",
            )

        predictor.assert_called_once()
        self.assertEqual(metrics["tp"], 1)
        self.assertIn("B7 METRICS", output.getvalue())
        self.assertIn("B7 PERFORMANCE", output.getvalue())

    def test_default_b5_predictor(self):
        with redirect_stdout(io.StringIO()):
            metrics = cb.evaluate_b5([self.row])

        self.assertEqual(metrics["uncertain_positive"], 1)

    def test_b7_runner(self):
        with redirect_stdout(io.StringIO()):
            metrics = cb.evaluate_b5(
                [self.row],
                predictor=cb.predict_b7,
                configuration="B7",
            )

        self.assertEqual(metrics["tp"], 1)
        self.assertEqual(metrics["recall"], 1.0)

    def test_empty_dataset_rejected(self):
        with self.assertRaises(ValueError):
            cb.evaluate_b5([])

    def test_reserved_dataset_rejected(self):
        reserved = dict(self.row, split="test")
        predictor = Mock()

        with self.assertRaises(ValueError):
            cb.evaluate_b5(
                [reserved],
                predictor=predictor,
                configuration="B7",
            )

        predictor.assert_not_called()

    def test_mixed_dataset_rejected(self):
        reserved = dict(self.row, split="test")
        predictor = Mock()

        with self.assertRaises(ValueError):
            cb.evaluate_b5(
                [self.row, reserved],
                predictor=predictor,
                configuration="B7",
            )

        predictor.assert_not_called()

    def test_reserved_scoring_rejected(self):
        reserved = dict(self.row, split="test")

        with self.assertRaises(ValueError):
            cb.score_dataset([reserved])


if __name__ == "__main__":
    unittest.main()
